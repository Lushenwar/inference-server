"""Recover the candidate preemption observations from the validation run log."""
import ast
import asyncio
from pathlib import Path
import qualia


async def main():
    log = Path('../.bg-logs/bg-5fb19482-8a5c-557e-9ead-822e3389481c.log').read_text()
    line = next(line for line in log.splitlines() if 'Preemption results:' in line)
    rows = ast.literal_eval(line.split('Preemption results:', 1)[1].strip())
    for row in rows:
        row['source_log'] = '.bg-logs/bg-5fb19482-8a5c-557e-9ead-822e3389481c.log'
    table = qualia.table('milestone8-rope-preemption', title='Packed rotary preemption correctness')
    receipt = await table.write(rows, row_ids=[row['backend'] for row in rows])
    await table.flush()
    print('Evidence receipt:', receipt)


if __name__ == '__main__':
    asyncio.run(main())
