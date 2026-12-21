#!/usr/bin/env python3
"""Static quality checks for the text-jepa-mini notebook.

Checks notebook JSON, unique cell ids, required sections, config keys, and
that every code cell compiles as ordinary Python. This does not run code.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

MINI_CONFIG_KEYS = {
    "profile", "seed", "train_groups", "val_images", "test_images",
    "batch_size", "epochs", "max_length", "encoder_lr", "predictor_lr",
    "weight_decay", "warmup_fraction", "grad_clip", "ema_start", "ema_end",
    "std_coef", "eval_fractions", "model_name", "model_revision",
    "dataset_name", "dataset_revision",
}

FOLLOWUP_CONFIG_KEYS = {
    "profile", "seed", "train_groups", "val_images", "test_images",
    "batch_groups", "total_steps", "top_layers", "max_length", "encoder_lr",
    "predictor_lr", "weight_decay", "warmup_fraction", "grad_clip", "tau",
    "jepa_weight", "ema_start", "ema_end", "eval_steps", "model_name",
    "model_revision", "dataset_name", "dataset_revision",
}

ROADMAP_CONFIG_KEYS = {
    "profile", "train_groups", "batch_groups", "total_steps", "top_layers",
    "encoder_lr", "weight_decay", "warmup_fraction", "grad_clip", "tau",
    "max_length", "seeds", "eval_steps", "val_images", "test_images",
    "model_name", "model_revision", "dataset_name", "dataset_revision",
    "qwen_name", "bge_name", "qwen_batch_size", "bge_batch_size",
    "benchmark_qwen", "benchmark_bge", "fresh_val_seed", "fresh_test_seed",
}

REQUIRED_SECTION_PATTERNS = {
    "title": r"text[- ]?jepa[- ]?mini",
    "research question": r"question|research",
    "setup/config": r"setup|install|config",
    "data": r"\bdata\b|caption group|split",
    "model": r"model|predictor|encoder",
    "evaluation": r"eval|retriev|metric",
    "training": r"train|smoke|main run",
    "results": r"result|comparison|artifacts|summary",
    "limitations": r"limitation|limit|scope|caveat",
}

COMMON_ARTIFACTS = [
    "config.json", "metrics.json", "training_log.csv",
    "retrieval_comparison.png", "validation_curves.png",
    "training_diagnostics.png", "summary.md",
]


def source_of(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    problems: list[str] = []
    try:
        nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: cannot parse notebook JSON: {exc}")
        return 1

    if nb.get("nbformat") != 4:
        problems.append(f"nbformat is {nb.get('nbformat')!r}, expected 4")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        print("FAIL: notebook has no cells")
        return 1

    ids = [c.get("id") for c in cells]
    if len(ids) != len(set(ids)):
        problems.append("cell ids are not unique")
    if any(not isinstance(i, str) or not i for i in ids):
        problems.append("one or more cells lack a string id")

    markdown = "\n".join(source_of(c) for c in cells if c.get("cell_type") == "markdown")
    code = "\n".join(source_of(c) for c in cells if c.get("cell_type") == "code")
    low_md = markdown.lower()
    is_roadmap = "roadmap checkpoint" in low_md or "roadmap-checkpoint1-results.zip" in code
    is_followup = (not is_roadmap) and ("follow-up" in low_md or "text-jepa-followup-results.zip" in code)
    if is_roadmap:
        required_config_keys = ROADMAP_CONFIG_KEYS
        required_artifacts = [a for a in COMMON_ARTIFACTS if a not in ("retrieval_comparison.png", "training_diagnostics.png")]
        required_artifacts += ["model_comparison.png", "roadmap-checkpoint1-results.zip"]
    elif is_followup:
        required_config_keys = FOLLOWUP_CONFIG_KEYS
        required_artifacts = COMMON_ARTIFACTS + ["text-jepa-followup-results.zip"]
    else:
        required_config_keys = MINI_CONFIG_KEYS
        required_artifacts = COMMON_ARTIFACTS + ["text-jepa-mini-results.zip"]

    for name, pattern in REQUIRED_SECTION_PATTERNS.items():
        import re
        if not re.search(pattern, low_md, flags=re.I):
            problems.append(f"missing markdown section for {name!r}")

    for key in sorted(required_config_keys):
        if f'"{key}"' not in code and f"'{key}'" not in code:
            problems.append(f"config key not found in code: {key}")

    for artifact in required_artifacts:
        if artifact not in code:
            problems.append(f"artifact filename not found in code: {artifact}")

    n_code = 0
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        n_code += 1
        src = source_of(cell)
        try:
            ast.parse(src, filename=f"cell_{idx}")
        except SyntaxError as exc:
            problems.append(f"code cell {idx} syntax error: {exc}")

    # Colab forbids cell magics in some contexts; we request plain Python.
    if "!pip" in code or "%pip" in code:
        problems.append("shell/pip magic found; use a subprocess call so cells compile as Python")

    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f" - {p}")
        return 1

    if not args.quiet:
        print(f"OK: {len(cells)} cells, {n_code} code cells; static checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
