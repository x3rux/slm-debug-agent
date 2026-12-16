# SLM Self-Debugging Code Repair Agent

A sandboxed, tool-using code repair agent and controlled evaluation benchmark investigating how **Small Language Models (0.5B–3B)** recover Python bug-fixing accuracy through iterative test execution, structured traceback feedback, and episodic self-reflection.

> **Project Status:** Active development — Core sandbox middleware (AST safety guards + timeout-bounded subprocess execution), 3-mode agent loop (`single_shot`, `iterative`, `reflexion`), failure-mode taxonomy, and evaluation/analysis pipeline implemented and unit-tested. Full `HumanEvalFix` multi-model benchmark runs in progress. See [`PLAN.md`](PLAN.md) for the complete experimental protocol.

---

## Architecture

```mermaid
flowchart TD
    Task["Buggy Python Task (HumanEvalFix / Smoke Suite)"] --> Agent["DebugAgent (single_shot | iterative | reflexion)"]
    Agent --> LLM["Pluggable SLM Backend (HF CUDA / Ollama / OpenAI-compat)"]
    LLM --> Extract["Code & Root-Cause Diagnosis Extractor"]
    Extract --> DupCheck{"Duplicate-Patch Guard (Reflexion)"}
    DupCheck -->|Repeated Patch| Feedback["Loop-Break Feedback"]
    DupCheck -->|New Patch| AST["AST Safety Guard (Blocked Imports & Builtins)"]
    AST -->|Unsafe / SyntaxError| Feedback
    AST -->|Safe| Sandbox["Isolated Subprocess Pytest Sandbox (5s Timeout)"]
    Sandbox -->|PASS| Pass["Solved + Trajectory Logged"]
    Sandbox -->|FAIL / Timeout| Tax["6-Class Failure Taxonomy & Traceback Parser"]
    Tax --> Feedback
    Feedback -->|turn < max_turns| Agent
```

---

## Key Features

- **Sandboxed Execution Middleware (`src/sandbox.py`):** Pre-execution AST static policy checker (blocks dangerous imports such as `os`, `subprocess`, `socket`, `shutil`, `ctypes` and builtins `eval`, `exec`, `open`, `__import__`) paired with isolated `python -I` subprocess execution and strict wall-clock timeouts.
- **Three Controlled Agent Modes (`src/agent.py`):**
  1. `single_shot`: Single-pass repair baseline with no execution feedback.
  2. `iterative`: Multi-turn repair loop (`max_turns=4`) conditioned on exact assertion failures and parsed tracebacks.
  3. `reflexion`: Iterative loop augmented with structured root-cause diagnosis memory and deterministic SHA-256 duplicate-patch loop detection.
- **Automated 6-Class Failure Taxonomy (`src/taxonomy.py`):** Classifies every failed attempt into `SYNTAX_ERROR`, `FORMAT_EXTRACTION_ERROR`, `LOGIC_ASSERTION_ERROR`, `RUNTIME_EXCEPTION`, `REPEATED_PATCH_LOOP`, or `TIMEOUT_OR_SANDBOX_VIOLATION`.
- **Pluggable Local & API Backends (`src/backends.py`):** Supports local Hugging Face GPU inference (`Qwen2.5-Coder-0.5B/1.5B-Instruct`, `Granite-3.1-2B-Instruct`), local Ollama, OpenAI-compatible APIs, and a deterministic `MockBackend` for offline testing.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run unit tests (AST safety guard, timeout sandbox, agent modes, taxonomy)
pytest -v

# Dry-run evaluation pipeline offline on the built-in 10-task smoke suite
python -m src.eval --backend mock --dataset smoke --modes single_shot iterative reflexion

# Run local GPU benchmark on HumanEvalFix (50 tasks, Qwen2.5-Coder-1.5B-Instruct)
python -m src.eval --backend hf --model Qwen/Qwen2.5-Coder-1.5B-Instruct --dataset humanevalfix --num-tasks 50 --modes single_shot iterative reflexion

# Generate summary tables and plots from results/runs/*.jsonl
python -m src.analyze --runs-dir results/runs --out-dir results
```

---

## Repository Structure

```text
slm-debug-agent/
├── PLAN.md                  # Detailed research & engineering plan
├── README.md                # Overview, architecture & CLI usage
├── requirements.txt         # Python dependencies
├── data/
│   └── smoke_tasks.jsonl    # Built-in 10-task offline Python bug-fixing suite
├── src/
│   ├── sandbox.py           # AST safety guard + timeout-bounded subprocess runner
│   ├── taxonomy.py          # 6-class automated failure taxonomy classifier
│   ├── backends.py          # Pluggable HF Transformers, OpenAI/Ollama & Mock backends
│   ├── agent.py             # Single-Shot, Iterative & Reflexion debugging loops
│   ├── dataset.py           # HumanEvalFix loader + offline smoke benchmark
│   ├── eval.py              # Controlled multi-mode evaluation CLI
│   └── analyze.py           # Metrics aggregation & matplotlib figure generator
└── tests/
    └── test_sandbox.py      # Unit tests for safety policy, timeouts & agent loops
```
