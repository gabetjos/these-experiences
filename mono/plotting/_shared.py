from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


MARKERS = ("o", "s", "^", "D", "v", "P", "*", "X")


def save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=path.suffix.lstrip("."), bbox_inches="tight")
    plt.close(fig)
    return path
