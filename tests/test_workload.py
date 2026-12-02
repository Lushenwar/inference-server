"""Verify the committed real-text workload against its source and server tokenizer."""
import importlib.util
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_workload", ROOT / "benchmarks/prepare_workload.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def test_workload_reproducible_and_valid():
    source = ROOT / "data/wikitext-2-raw-test.parquet"
    assert prepare.sha256(source) == prepare.EXPECTED_SHA256
    tokenizer_dir = ROOT / "models/Qwen2.5-0.5B"
    for name, expected in prepare.TOKENIZER_HASHES.items():
        assert prepare.sha256(tokenizer_dir / name) == expected
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True)
    text_rows = pq.read_table(source, columns=["text"]).column("text").to_pylist()
    rows = [json.loads(line) for line in (ROOT / "data/wikitext2-qwen-128.jsonl").read_text(encoding="utf-8").splitlines()]
    selected, _, _ = prepare.select_prompts(source, tokenizer)
    repeated, _, _ = prepare.select_prompts(source, tokenizer)
    assert rows == selected == repeated
    assert len(rows) == len({row["text"] for row in rows}) == 64
    assert len({row["source_row"] for row in rows}) == 64
    for row in rows:
        assert text_rows[row["source_row"]].startswith(row["text"])
        assert len(row["token_ids"]) == 128
        assert tokenizer.encode(row["text"], add_special_tokens=True) == row["token_ids"]
        assert tokenizer.encode(row["text"], add_special_tokens=False) == row["token_ids"]
        assert tokenizer.decode(row["token_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False) == row["text"]
