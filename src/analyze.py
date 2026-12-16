"""Aggregate evaluation JSONL logs into CSV tables and publication plots."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter
from typing import Dict, List


def load_run_file(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_runs(runs_dir: str, out_dir: str) -> None:
    paths = sorted(glob.glob(os.path.join(runs_dir, "*.jsonl")))
    if not paths:
        raise FileNotFoundError(f"No JSONL run files found in {runs_dir}")

    summary_rows: List[Dict] = []
    taxonomy_rows: List[Dict] = []
    turn_curves: Dict[str, List[float]] = {}

    for path in paths:
        rows = load_run_file(path)
        if not rows:
            continue
        model = rows[0]["model"]
        mode = rows[0]["mode"]
        n = len(rows)
        solved_rows = [r for r in rows if r["solved"]]
        pass_rate = 100.0 * len(solved_rows) / n
        avg_turns_solved = (
            sum(r["turns_used"] for r in solved_rows) / len(solved_rows) if solved_rows else 0.0
        )
        dup_loops = sum(r["duplicate_patch_count"] for r in rows)
        avg_latency_s = sum(r["total_latency_ms"] for r in rows) / (1000.0 * n)
        avg_tokens = sum(r["total_prompt_tokens"] + r["total_completion_tokens"] for r in rows) / n

        summary_rows.append(
            {
                "model": model,
                "mode": mode,
                "num_tasks": n,
                "solved": len(solved_rows),
                "pass_rate_pct": round(pass_rate, 2),
                "avg_turns_to_solve": round(avg_turns_solved, 2),
                "duplicate_patch_events": dup_loops,
                "avg_latency_s": round(avg_latency_s, 3),
                "avg_total_tokens": round(avg_tokens, 1),
            }
        )

        # Final failure taxonomy counts across failed tasks
        cat_counts = Counter(r["final_failure_category"] for r in rows)
        tax_entry = {"model": model, "mode": mode}
        for cat in [
            "PASSED",
            "SYNTAX_ERROR",
            "FORMAT_EXTRACTION_ERROR",
            "LOGIC_ASSERTION_ERROR",
            "RUNTIME_EXCEPTION",
            "REPEATED_PATCH_LOOP",
            "TIMEOUT_OR_SANDBOX_VIOLATION",
        ]:
            tax_entry[cat] = cat_counts.get(cat, 0)
        taxonomy_rows.append(tax_entry)

        # Cumulative pass rate by turn (1..4)
        label = f"{model} ({mode})"
        turn_curves[label] = [
            100.0 * sum(1 for r in rows if r["solved"] and r["turns_used"] <= t) / n
            for t in range(1, 5)
        ]

    os.makedirs(out_dir, exist_ok=True)
    summary_csv = os.path.join(out_dir, "summary_table.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    taxonomy_csv = os.path.join(out_dir, "taxonomy_table.csv")
    with open(taxonomy_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(taxonomy_rows[0].keys()))
        writer.writeheader()
        writer.writerows(taxonomy_rows)

    print(f"Wrote {summary_csv} and {taxonomy_csv}")

    try:
        import matplotlib.pyplot as plt

        fig_dir = os.path.join(out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)

        plt.figure(figsize=(7, 4.2))
        turns_x = [1, 2, 3, 4]
        for label, curve in turn_curves.items():
            plt.plot(turns_x, curve, marker="o", linewidth=2, label=label)
        plt.xticks(turns_x)
        plt.ylim(0, 105)
        plt.xlabel("Debugging Turn (k)")
        plt.ylabel("Cumulative Pass Rate (%)")
        plt.title("SLM Code-Repair Convergence Across Debugging Turns")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "pass_rate_by_turn.png"), dpi=160)
        plt.close()
        print(f"Saved plot to {os.path.join(fig_dir, 'pass_rate_by_turn.png')}")
    except ImportError:
        print("matplotlib not installed; skipped plotting.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SLM Debug Agent benchmark logs.")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    summarize_runs(args.runs_dir, args.out_dir)


if __name__ == "__main__":
    main()
