"""CLI evaluation runner for controlled single-shot, iterative, and reflexion runs."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List

from src.agent import AgentMode, DebugAgent, DebugTask
from src.backends import BaseBackend, HuggingFaceBackend, MockBackend, OpenAICompatBackend
from src.dataset import load_humanevalfix_tasks, load_smoke_tasks


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def _build_mock_solutions(tasks: List[DebugTask]) -> Dict[str, List[str]]:
    """Create deterministic mock trajectories showing single-shot vs multi-turn recovery."""
    solutions: Dict[str, List[str]] = {}
    for idx, task in enumerate(tasks):
        if idx % 3 == 0:
            # Solved immediately on turn 1
            solutions[task.task_id] = [
                f"DIAGNOSIS: Fixed logic bug.\n```python\n{task.canonical_solution}\n```"
            ]
        elif idx % 3 == 1:
            # Fails turn 1 (keeps buggy code), recovers on turn 2 after traceback
            solutions[task.task_id] = [
                f"DIAGNOSIS: Initial try.\n```python\n{task.buggy_code}\n```",
                f"DIAGNOSIS: Corrected edge case from AssertionError.\n```python\n{task.canonical_solution}\n```",
            ]
        else:
            # Fails turn 1, repeats turn 2 (caught by reflexion), recovers turn 3
            solutions[task.task_id] = [
                f"DIAGNOSIS: Initial try.\n```python\n{task.buggy_code}\n```",
                f"DIAGNOSIS: Second try.\n```python\n{task.buggy_code}\n```",
                f"DIAGNOSIS: Broke out of repeated loop and fixed condition.\n```python\n{task.canonical_solution}\n```",
            ]
    return solutions


def _create_backend(args: argparse.Namespace, tasks: List[DebugTask]) -> BaseBackend:
    if args.backend == "mock":
        return MockBackend(_build_mock_solutions(tasks))
    if args.backend == "hf":
        return HuggingFaceBackend(model_id=args.model)
    if args.backend == "openai":
        return OpenAICompatBackend(
            model_id=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SLM Self-Debugging Code Agent.")
    parser.add_argument("--backend", choices=["mock", "hf", "openai"], default="mock")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--dataset", choices=["smoke", "humanevalfix"], default="smoke")
    parser.add_argument("--num-tasks", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["single_shot", "iterative", "reflexion"],
        default=["single_shot", "iterative", "reflexion"],
    )
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--out-dir", default="results/runs")
    args = parser.parse_args()

    if args.dataset == "smoke":
        tasks = load_smoke_tasks(num_tasks=args.num_tasks)
    else:
        tasks = load_humanevalfix_tasks(num_tasks=args.num_tasks, seed=args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    backend = _create_backend(args, tasks)
    model_slug = _sanitize_name(backend.name)

    for mode in args.modes:
        agent_mode: AgentMode = mode  # type: ignore[assignment]
        agent = DebugAgent(
            backend,
            mode=agent_mode,
            max_turns=args.max_turns,
            timeout_s=args.timeout_s,
        )
        out_path = os.path.join(args.out_dir, f"{model_slug}__{args.dataset}__{mode}.jsonl")
        solved_count = 0

        with open(out_path, "w", encoding="utf-8") as fh:
            for i, task in enumerate(tasks, start=1):
                traj = agent.solve(task)
                if traj.solved:
                    solved_count += 1
                fh.write(json.dumps(traj.to_dict()) + "\n")
                fh.flush()
                status = "PASS" if traj.solved else traj.final_failure_category
                print(
                    f"[{mode} {i:02d}/{len(tasks):02d}] {task.task_id}: "
                    f"{status} (turns={traj.turns_used}, latency={traj.total_latency_ms:.0f}ms)"
                )

        pct = (100.0 * solved_count / len(tasks)) if tasks else 0.0
        print(f"==> Finished {mode}: {solved_count}/{len(tasks)} solved ({pct:.1f}%) -> {out_path}\n")


if __name__ == "__main__":
    main()
