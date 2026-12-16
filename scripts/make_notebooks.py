"""Convert ``examples/*.py`` (percent-format cells: ``# %%`` code, ``# %% [markdown]`` prose) to ``notebooks/*.ipynb``.

The scripts are the source of truth (they run in CI). Notebooks are generated without outputs, so
they contain no stale or fabricated results; run them to produce outputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def to_cells(src: str) -> list[dict]:
    cells: list[dict] = []
    blocks = re.split(r"^# %%(.*)$", src, flags=re.M)
    head = blocks[0].strip()
    if head:
        cells.append(("code", head))
    for marker, body in zip(blocks[1::2], blocks[2::2], strict=False):
        body = body.strip("\n")
        if "[markdown]" in marker:
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
            cells.append(("markdown", text.strip()))
        elif body.strip():
            cells.append(("code", body))
    out = []
    for kind, text in cells:
        lines = text.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return out


def main() -> None:
    nb_dir = ROOT / "notebooks"
    nb_dir.mkdir(exist_ok=True)
    n = 0
    for script in sorted((ROOT / "examples").glob("[0-9][0-9]_*.py")):
        nb = {"cells": to_cells(script.read_text()), "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (nb_dir / f"{script.stem}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
        n += 1
    print(f"wrote {n} notebooks to {nb_dir}")


if __name__ == "__main__":
    main()
