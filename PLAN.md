# Detailed Engineering & Experimental Plan — SLM Self-Debugging Code Agent

## 1. Research Objective

Small Language Models (SLMs, 0.5B–3B parameters) offer low-latency, privacy-preserving local deployment for software engineering workflows, yet struggle on zero-shot bug fixing compared to frontier models. This project systematically investigates:

1. **RQ1 — Tool-Feedback Recovery:** How much repair accuracy (`Pass@k`) can a local SLM recover when given structured, iterative execution feedback (`pytest` stack traces + assertion diffs) across $k \le 4$ turns compared to single-shot repair?
2. **RQ2 — Episodic Reflexion & Loop Breaking:** Does explicit root-cause self-reflection combined with deterministic duplicate-patch detection reduce repeated-edit failure loops and improve multi-turn repair convergence?
3. **RQ3 — SLM Failure-Mode Taxonomy:** Where do 0.5B–3B coding agents still break down (syntax errors, logic bugs, malformed tool/code extraction, timeout/sandbox violations, or repetitive loops), and how do accuracy, turns, and latency scale across model families (`Qwen2.5-Coder` vs. `IBM Granite`)?

---

## 2. System Architecture

```mermaid
flowchart TD
    Task["Buggy Python Task (HumanEvalFix / Local Suite)"] --> Mode{"Agent Mode"}
    Mode -->|Mode A: Single-Shot| LLM1["SLM Backend (HF CUDA / Ollama / OpenAI-compat)"]
    Mode -->|Mode B: Iterative| Loop["ReAct Debug Loop (max_turns = 4)"]
    Mode -->|Mode C: Reflexion| RefLoop["Reflexion Loop + Episodic Memory + Dup-Patch Guard"]
    LLM1 --> Guard["AST Static Safety Guard + Syntax Check"]
    Loop --> Guard
    RefLoop --> Guard
    Guard -->|Blocked / SyntaxError| Feedback["Structured Error Feedback"]
    Guard -->|Safe & Valid| Sandbox["Timeout-Bounded Subprocess Pytest Sandbox (5s)"]
    Sandbox -->|PASS| Done["Record Solved + Metrics (turns, latency, tokens)"]
    Sandbox -->|FAIL / Timeout| Taxonomy["Failure Classifier + Traceback Extractor"]
    Taxonomy --> Feedback
    Feedback -->|turns < max_turns| Loop
    Feedback -->|turns < max_turns| RefLoop
    Feedback -->|budget exhausted| Failed["Record Failure Taxonomy & Full Trajectory JSONL"]
```

---

## 3. Core Components & Implementation Roadmap

### Phase 1 — Sandboxed Execution Middleware & Safety Guards (Completed in MVP)
- **`src/sandbox.py`**:
  - **AST Static Policy Guard (`check_code_safety`)**: Parses candidate patches via Python's `ast` module before execution; blocks dangerous imports (`os`, `subprocess`, `socket`, `shutil`, `sys`, `ctypes`, `importlib`, `pathlib`, `urllib`, `http`, `requests`) and dangerous calls (`eval`, `exec`, `compile`, `__import__`, `open`, `input`).
  - **Isolated Subprocess Runner (`run_in_sandbox`)**: Writes candidate code + unit tests into an isolated `tempfile.TemporaryDirectory`, runs `python -I` (isolated mode) with a strict wall-clock timeout (`5.0s`), strips ANSI noise, and returns structured `SandboxResult` (`passed`, `timed_out`, `safety_blocked`, `error_type`, `traceback`, `stdout`, `stderr`, `duration_ms`).
- **`tests/test_sandbox.py`**: Unit tests verifying valid patches pass, buggy patches produce structured `AssertionError` traces, syntax errors are caught pre-execution, infinite loops hit timeout cleanly, and unsafe imports (`os.system`, `eval`, `open`) are blocked before execution.

### Phase 2 — Agent Modes, Structured Code Extraction & Failure Classifier (Completed in MVP)
- **`src/backends.py`**: Pluggable inference interface supporting:
  - `MockBackend` (deterministic offline testing & CI verification)
  - `HuggingFaceBackend` (local CUDA/CPU inference via `transformers`, `float16` on 4GB RTX 3050 GPU — supports `Qwen/Qwen2.5-Coder-0.5B-Instruct`, `Qwen/Qwen2.5-Coder-1.5B-Instruct`, `ibm-granite/granite-3.1-2b-instruct`)
  - `OpenAICompatBackend` (supports local Ollama `http://localhost:11434/v1` or cloud OpenAI-compatible endpoints)
- **`src/agent.py`**:
  - **`single_shot`**: 1 generation, 1 sandbox run, no feedback.
  - **`iterative`**: Multi-turn loop (`max_turns=4`) feeding exact `SandboxResult` error type, traceback, and failing assertion back into the SLM.
  - **`reflexion`**: Adds two deterministic reliability upgrades:
    1. **Root-Cause Diagnosis Step**: Prompts the SLM to emit a concise `DIAGNOSIS:` before the patched ` ```python ` block, stored in episodic memory across turns.
    2. **Duplicate-Patch Guard**: Computes SHA-256 of normalized AST/code; if the model emits an identical patch to a previous failed turn, injects an explicit loop-break warning without wasting a sandbox execution.
- **`src/taxonomy.py`**: Automatic classification of failed attempts into 6 orthogonal categories:
  1. `SYNTAX_ERROR`
  2. `FORMAT_EXTRACTION_ERROR` (no valid Python function extracted)
  3. `LOGIC_ASSERTION_ERROR` (runs cleanly, fails unit test assertions)
  4. `RUNTIME_EXCEPTION` (`TypeError`, `IndexError`, `ValueError`, `RecursionError`, etc.)
  5. `REPEATED_PATCH_LOOP` (agent stuck emitting duplicate failed edits)
  6. `TIMEOUT_OR_SANDBOX_VIOLATION` (exceeded 5s budget or triggered AST safety block)

### Phase 3 — Controlled Benchmark Evaluation (`HumanEvalFix` Python)
- **`src/dataset.py`**: Loads `bigcode/humanevalpack` (`python` split — 164 real buggy functions with test suites) with deterministic seeded subsetting (`--num-tasks 50 --seed 42`) + built-in 10-task offline smoke benchmark (`data/smoke_tasks.jsonl`) so anyone can run end-to-end without Hugging Face downloads.
- **`src/eval.py`**: CLI runner executing all 3 agent modes (`single_shot`, `iterative`, `reflexion`) across chosen models, saving per-task trajectories to `results/runs/<model>_<mode>.jsonl`.
- **Experiment Matrix**:
  - Models: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (primary), `Qwen/Qwen2.5-Coder-0.5B-Instruct` (small-scale baseline), optionally `ibm-granite/granite-3.1-2b-instruct`
  - Modes: `single_shot` vs. `iterative` ($k=4$) vs. `reflexion` ($k=4$)
  - Tasks: 50 seeded tasks from `HumanEvalFix` (scale to full 164 tasks overnight)

### Phase 4 — Quantitative Analysis & Publication Figures
- **`src/analyze.py`**: Reads JSONL run logs and outputs:
  - `results/summary_table.csv`: `Pass@1`, `Pass@4`, Δ over single-shot, avg turns to solve, duplicate-patch loop rate, avg latency (s/task), avg tokens/task.
  - `results/taxonomy_table.csv`: Per-mode breakdown across the 6 failure categories.
  - `results/figures/pass_rate_by_turn.png`: Cumulative repair curve across turns 1–4.
  - `results/figures/failure_taxonomy.png`: Stacked bar chart comparing failure-mode shifts from Single-Shot → Iterative → Reflexion.

---

## 4. Interview Preparation Checklist (Key Design Decisions to Explain)

1. **Why AST Static Guard + Subprocess Isolation instead of bare `exec()`?**
   - LLM-generated code can accidentally or adversarially invoke infinite loops, mutate local files, or execute shell commands ("rogue agent" risk). Static AST validation catches unsafe imports/builtins before a single line executes, while `python -I` in an ephemeral temp directory with hard timeouts contains runtime faults.
2. **Why measure a Failure-Mode Taxonomy alongside `Pass@k`?**
   - Aggregate pass rate hides *why* small models fail. Separating `FORMAT_EXTRACTION_ERROR` and `REPEATED_PATCH_LOOP` from `LOGIC_ASSERTION_ERROR` tells you whether to improve prompt/tool middleware (engineering) versus model reasoning capability (fine-tuning/distillation).
3. **Why Duplicate-Patch Detection in Reflexion?**
   - Small models (0.5B–3B) frequently collapse into deterministic self-loops when fed the same traceback twice. Hashing the normalized candidate patch lets the middleware detect repetition deterministically and force exploration.
4. **Future Extensions:**
   - Process-level containerization (Docker/seccomp) for multi-file SWE-bench repositories.
   - LoRA fine-tuning of a 1.5B–3B model on successful repair trajectories (self-evolution / rejection-sampled SFT).
