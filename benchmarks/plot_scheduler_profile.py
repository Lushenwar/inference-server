"""Draw synchronized scheduler stage totals from the captured profile table."""
import asyncio
from pathlib import Path

import matplotlib.pyplot as plt
import qualia
from qualia import colors


async def main():
    rows = (await qualia.table(table_id='C-a21fc3dfddc8').read())['rows']
    levels = sorted({r['concurrency'] for r in rows})
    lookup = {(r['concurrency'], r['phase']): r['wall_ms'] / 1000 for r in rows}
    palette = {'prefill': colors.theme_blue, 'decode': colors.theme_orange, 'mixed': colors.theme_gray}
    fig, ax = plt.subplots(figsize=(7, 3.9), constrained_layout=True)
    offsets = [0.0] * len(levels)
    for phase in ('prefill', 'decode', 'mixed'):
        widths = [lookup.get((c, phase), 0.0) for c in levels]
        ax.barh([str(c) for c in levels], widths, left=offsets, label=phase.capitalize(), color=palette[phase])
        offsets = [a + b for a, b in zip(offsets, widths)]
    ax.invert_yaxis()
    ax.set_xlabel('Synchronized scheduler step time (seconds)')
    ax.set_ylabel('Maximum active requests')
    ax.set_title('Scheduler phase totals for eight real prompts')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.24), frameon=False)
    qualia.style(fig)
    path = Path('figures/scheduler-phase-times.svg')
    path.parent.mkdir(parents=True, exist_ok=True)
    qualia.save_figure(fig, str(path))
    print(f'Wrote {path}')


if __name__ == '__main__':
    asyncio.run(main())
