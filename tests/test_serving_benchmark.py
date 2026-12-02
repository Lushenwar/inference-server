"""Correctness tests for SSE framing and token-latency observability."""
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from serving_benchmark import SSEParser, percentile, request_one, summarize


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def frame(ids, prompt=None, finish=None):
    choice = {'text': '', 'token_ids': ids, 'finish_reason': finish}
    if prompt is not None:
        choice['prompt_token_ids'] = prompt
    return ('data: ' + json.dumps({'choices': [choice]}) + '\n\n').encode()


def receive(chunks, expected=None):
    async def exercise():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=Chunks(chunks)))
        async with httpx.AsyncClient(transport=transport) as client:
            return await request_one(client, 'http://test', {'id': 'p', 'text': 'example', 'token_ids': [101, 102]},
                                     2, expected)
    return asyncio.run(exercise())


def test_partial_frames_and_crlf():
    parser = SSEParser()
    assert parser.feed(b'data: {"a":') == []
    assert parser.feed(b'1}\r') == []
    assert parser.feed(b'\n\r\ndata: [DONE]\n\n') == ['{"a":1}', '[DONE]']


def test_individual_token_events_have_observable_intervals():
    expected = {'token_ids': [11, 12], 'finish_reason': 'length'}
    record = receive([frame([11], prompt=[101, 102]), frame([12]), frame([], finish='length'), b'data: [DONE]\n\n'], expected)
    assert record['error'] is None and record['token_ids'] == [11, 12]
    assert record['grouped_token_events'] == 0 and all(t is not None for t in record['token_times_ns'])
    record['repetition'] = 0
    row = summarize('test', 1, 1, [record], [1.0], {'max_tokens': 2, 'hardware': 'test', 'command': 'test', 'server_command': 'test'})
    assert row['timing_valid'] and row['itl_samples'] == 1 and row['itl_p50_ms'] is not None


def test_grouped_token_arrivals_do_not_create_fabricated_intervals():
    expected = {'token_ids': [11, 12], 'finish_reason': 'length'}
    record = receive([frame([11], prompt=[101, 102]) + frame([12]), frame([], finish='length'), b'data: [DONE]\n\n'], expected)
    assert record['error'] is None and record['grouped_token_events'] == 1
    assert record['token_times_ns'] == [None, None]
    record['repetition'] = 0
    row = summarize('test', 1, 1, [record], [1.0], {'max_tokens': 2, 'hardware': 'test', 'command': 'test', 'server_command': 'test'})
    assert not row['timing_valid'] and row['itl_p50_ms'] is None and row['itl_p99_ms'] is None


def test_grouped_ids_and_incorrect_reference_are_detected():
    record = receive([frame([11, 12], prompt=[101, 102]), frame([], finish='length'), b'data: [DONE]\n\n'],
                     {'token_ids': [11, 13], 'finish_reason': 'length'})
    assert record['grouped_token_events'] == 1 and 'differ from the reference' in record['error']


def test_nearest_rank_percentiles():
    assert percentile([], .5) is None
    assert percentile([4.0, 1.0, 3.0, 2.0], .5) == 2.0
    assert percentile([4.0, 1.0, 3.0, 2.0], .99) == 4.0
