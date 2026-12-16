"""Benchmark dataset loaders (offline smoke suite + Hugging Face HumanEvalFix)."""

from __future__ import annotations

import json
import os
import random
from typing import List

from src.agent import DebugTask

DEFAULT_SMOKE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "smoke_tasks.jsonl",
)


def load_smoke_tasks(path: str = DEFAULT_SMOKE_PATH, num_tasks: int | None = None) -> List[DebugTask]:
    """Load the built-in offline Python bug-fixing suite."""
    tasks: List[DebugTask] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tasks.append(DebugTask(**row))
    if num_tasks is not None:
        return tasks[:num_tasks]
    return tasks


def load_humanevalfix_tasks(num_tasks: int = 50, seed: int = 42) -> List[DebugTask]:
    """Load Python bug-fixing tasks from bigcode/humanevalpack (HumanEvalFix)."""
    from datasets import load_dataset

    ds = load_dataset("bigcode/humanevalpack", "python", split="test")
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    selected = sorted(indices[: min(num_tasks, len(ds))])

    tasks: List[DebugTask] = []
    for idx in selected:
        row = ds[idx]
        declaration = row.get("declaration", "")
        buggy_body = row.get("buggy_solution", "")
        buggy_code = f"{declaration}{buggy_body}" if declaration and not buggy_body.lstrip().startswith("def ") else buggy_body
        canonical_body = row.get("canonical_solution", "")
        canonical_code = f"{declaration}{canonical_body}" if declaration else canonical_body

        tasks.append(
            DebugTask(
                task_id=row["task_id"],
                entry_point=row["entry_point"],
                prompt=row.get("docstring", "") or row.get("prompt", ""),
                buggy_code=buggy_code,
                test_code=row["test"],
                canonical_solution=canonical_code,
            )
        )
    return tasks
