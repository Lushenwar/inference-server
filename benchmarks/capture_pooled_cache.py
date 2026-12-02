"""Capture post-run allocator diagnostics from the loopback benchmark server."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000/benchmark/cache')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    response = httpx.get(args.url, timeout=30, trust_env=False)
    response.raise_for_status()
    snapshot = response.json()
    snapshot['captured_utc'] = datetime.now(timezone.utc).isoformat()
    snapshot['url'] = args.url
    if snapshot['live_requests'] != 0 or snapshot['live_blocks'] != 0:
        raise RuntimeError(f'Expected an idle server after the run: {snapshot}')
    Path(args.output).write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    print(snapshot)


if __name__ == '__main__':
    main()
