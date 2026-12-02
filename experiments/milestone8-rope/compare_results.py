"""Inspect the canonical comparison table and per-repetition trace rates."""
import asyncio
import json
from pathlib import Path
import qualia


async def main():
    table = qualia.table(table_id='C-8a37cfde315a')
    snapshot = await table.read()
    for row_id, row in zip(snapshot['row_ids'], snapshot['rows']):
        print('Table row:', row_id, json.dumps(row))
    for label, path in [('baseline', 'artifacts/milestone8-http-baseline.json'),
                        ('candidate', 'artifacts/milestone8-rope-http.json')]:
        trace = json.loads(Path(path).read_text())['traces']['8']
        rates = []
        for index, elapsed in enumerate(trace['elapsed_seconds']):
            records = [r for r in trace['requests'] if r['repetition'] == index]
            if any(r['error'] for r in records):
                raise AssertionError(f'{label} repetition {index} contains failures')
            rates.append(sum(len(r['token_ids']) for r in records) / elapsed)
        print(label, 'per-repetition tokens/s:', rates)
    print('Bound task outputs:', await qualia.get_outputs('T-63bffa21a558'))


if __name__ == '__main__':
    asyncio.run(main())
