"""Check reported pooled metrics against the captured comparison artifact."""
import json
from pathlib import Path


def value(number):
    return 'not observable' if number is None else f'{number:.6f}'


def main():
    artifact = json.loads(Path('artifacts/milestone7-comparison.json').read_text(encoding='utf-8'))
    metrics = Path('METRICS.md').read_text(encoding='utf-8')
    section = metrics.split('# Milestone 7 pooled attention serving comparison', 1)[1]
    for row in artifact['rows']:
        expected = (f"| {row['implementation']} | {row['concurrency']} | {row['succeeded']} / {row['attempted']} | "
                    f"{row['output_tokens']} | {value(row['throughput_tps'])} | {value(row['ttft_p50_ms'])} | "
                    f"{value(row['ttft_p99_ms'])} | {value(row['itl_p50_ms'])} | {value(row['itl_p99_ms'])} | "
                    f"{row['ttft_samples']} | {row['itl_samples']} | {row['grouped_token_events']} | "
                    f"{row['reserved_bytes']} | {row['live_blocks']} |")
        if section.count(expected) != 1:
            raise AssertionError(f"Missing or duplicated row: {row['implementation']} c{row['concurrency']}")
    print(f"Verified {len(artifact['rows'])} reported rows against artifacts/milestone7-comparison.json")


if __name__ == '__main__':
    main()
