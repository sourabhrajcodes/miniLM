#!/usr/bin/env python3
"""Convert a Jupytext-style percent-format Python draft into an .ipynb file.

This is a development helper, not a runtime dependency of the notebook.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DELIM = re.compile(r"^#\s*%%(?:\s*\[markdown\])?(.*)$")
FENCE = re.compile(r"^\s*```")


def strip_fenced_block(text: str) -> str:
    """Return the contents of the longest fenced code block, if present."""
    lines = text.splitlines()
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if FENCE.match(line):
            if current is None:
                current = []
            else:
                blocks.append(current)
                current = None
            continue
        if current is not None:
            current.append(line)
    if blocks:
        return "\n".join(max(blocks, key=len))
    return text


def convert(text: str) -> dict:
    text = strip_fenced_block(text.replace("\r\n", "\n"))
    lines = text.split("\n")
    cells: list[dict] = []
    cell_type = "code"
    title = ""
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf, title
        while buf and buf[-1].strip() == "":
            buf.pop()
        if not buf:
            title = ""
            return
        if cell_type == "markdown":
            md_lines = []
            for raw in buf:
                if raw.startswith("# "):
                    md_lines.append(raw[2:])
                elif raw == "#":
                    md_lines.append("")
                elif raw.startswith("#"):
                    md_lines.append(raw[1:].lstrip())
                else:
                    md_lines.append(raw)
            source = "\n".join(md_lines).rstrip() + "\n"
            cells.append({
                "cell_type": "markdown",
                "id": f"cell-{len(cells):03d}",
                "metadata": {},
                "source": source.splitlines(keepends=True),
            })
        else:
            source = "\n".join(buf).rstrip() + "\n"
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "id": f"cell-{len(cells):03d}",
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            })
        buf = []
        title = ""

    for line in lines:
        m = DELIM.match(line)
        if m:
            flush()
            title = m.group(1).strip().lower()
            cell_type = "markdown" if "[markdown]" in line.lower() else "code"
        else:
            buf.append(line)
    flush()

    if not cells:
        raise ValueError("No cells found. Expected `# %%` cell delimiters in the draft.")

    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="percent-format .py/.txt draft")
    parser.add_argument("output", type=Path, help="destination .ipynb")
    args = parser.parse_args()
    raw = args.input.read_text(encoding="utf-8")
    nb = convert(raw)
    args.output.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"Wrote {args.output} with {len(nb['cells'])} cells ({n_code} code)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
