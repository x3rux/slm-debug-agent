"""Controlled single-shot, iterative, and reflexion code-debugging agent loops."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional, Set

from src.backends import BaseBackend
from src.sandbox import SandboxResult, run_in_sandbox
from src.taxonomy import FailureCategory, classify_failure

AgentMode = Literal["single_shot", "iterative", "reflexion"]

_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DIAGNOSIS_RE = re.compile(r"DIAGNOSIS:\s*(.+?)(?:\n```|\n\n|$)", re.DOTALL | re.IGNORECASE)


@dataclass
class DebugTask:
    task_id: str
    entry_point: str
    prompt: str
    buggy_code: str
    test_code: str
    canonical_solution: str = ""


@dataclass
class TurnRecord:
    turn: int
    diagnosis: str
    extracted_code: str
    patch_hash: str
    duplicate_patch: bool
    passed: bool
    failure_category: str
    error_type: Optional[str]
    traceback: str
    prompt_tokens: int
    completion_tokens: int
    llm_latency_ms: float
    sandbox_latency_ms: float


@dataclass
class TaskTrajectory:
    task_id: str
    model: str
    mode: str
    solved: bool
    turns_used: int
    final_failure_category: str
    duplicate_patch_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_latency_ms: float
    turns: List[TurnRecord] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def extract_python_code(response_text: str, entry_point: Optional[str] = None) -> Optional[str]:
    """Extract the most likely Python code block from an SLM response."""
    blocks = _FENCED_PY_RE.findall(response_text)
    if blocks:
        if entry_point:
            for block in reversed(blocks):
                if f"def {entry_point}" in block:
                    return block.strip()
        return blocks[-1].strip()

    # Fallback: accept raw Python if response contains a function definition
    if "def " in response_text:
        idx = response_text.find("def ")
        candidate = response_text[idx:].strip()
        return candidate
    return None


def extract_diagnosis(response_text: str) -> str:
    """Extract concise root-cause hypothesis emitted in reflexion mode."""
    match = _DIAGNOSIS_RE.search(response_text)
    if match:
        return " ".join(match.group(1).strip().split())
    return ""


def normalize_code_hash(code: str) -> str:
    """Hash AST-normalized Python code (falls back to whitespace normalization on SyntaxError)."""
    try:
        canonical = ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        canonical = re.sub(r"\s+", " ", code.strip())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class DebugAgent:
    """Runs single-shot, iterative feedback, or reflexion debugging trajectories."""

    def __init__(
        self,
        backend: BaseBackend,
        *,
        mode: AgentMode = "reflexion",
        max_turns: int = 4,
        timeout_s: float = 5.0,
        max_new_tokens: int = 512,
    ) -> None:
        self.backend = backend
        self.mode: AgentMode = mode
        self.max_turns = 1 if mode == "single_shot" else max_turns
        self.timeout_s = timeout_s
        self.max_new_tokens = max_new_tokens

    def _build_system_prompt(self) -> str:
        base = (
            "You are a precise Python debugging agent. Fix the buggy function so that it "
            "satisfies the specification and passes all unit tests. Do not use external "
            "libraries, file I/O, or OS calls. Always return the complete fixed Python "
            "function inside a single ```python ... ``` code block."
        )
        if self.mode == "reflexion":
            base += (
                "\nBefore writing code, write a 1-2 sentence root-cause analysis prefixed "
                "with 'DIAGNOSIS: ' explaining the exact bug and how your fix avoids prior mistakes."
            )
        return base

    def _build_initial_user_prompt(self, task: DebugTask) -> str:
        return (
            f"Function to fix (`{task.entry_point}`):\n\n"
            f"Specification / context:\n```python\n{task.prompt.strip()}\n```\n\n"
            f"Current buggy implementation:\n```python\n{task.buggy_code.strip()}\n```\n\n"
            "Provide the corrected complete implementation."
        )

    def _build_feedback_prompt(
        self,
        *,
        turn: int,
        sandbox_res: Optional[SandboxResult],
        extraction_failed: bool,
        duplicate_patch: bool,
        episodic_memory: List[str],
    ) -> str:
        if extraction_failed:
            feedback = (
                f"Turn {turn} failed: No valid Python function was found in your response. "
                "Return the complete function inside a ```python ... ``` block."
            )
        elif duplicate_patch:
            feedback = (
                f"Turn {turn} LOOP DETECTED: You emitted an identical patch to a previous failed "
                "attempt. Re-examine the root cause and propose a genuinely different fix."
            )
        else:
            assert sandbox_res is not None
            feedback = (
                f"Turn {turn} test execution FAILED.\n"
                f"Error type: {sandbox_res.error_type}\n"
                f"Traceback / details:\n```\n{sandbox_res.traceback}\n```"
            )

        if self.mode == "reflexion" and episodic_memory:
            mem_lines = "\n".join(f"- {entry}" for entry in episodic_memory[-3:])
            feedback += f"\n\nPrior attempt memory (do NOT repeat failed fixes):\n{mem_lines}"

        feedback += "\n\nProvide an updated complete fix."
        return feedback

    def solve(self, task: DebugTask) -> TaskTrajectory:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": self._build_initial_user_prompt(task)},
        ]

        seen_hashes: Set[str] = set()
        episodic_memory: List[str] = []
        turns: List[TurnRecord] = []

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_latency_ms = 0.0
        duplicate_count = 0
        solved = False
        final_category = FailureCategory.RUNTIME_EXCEPTION.value

        for turn in range(1, self.max_turns + 1):
            temperature = 0.0 if turn == 1 else (0.3 if self.mode == "reflexion" else 0.1)
            gen = self.backend.generate(
                messages,
                max_new_tokens=self.max_new_tokens,
                temperature=temperature,
                task_id=task.task_id,
                turn=turn,
            )
            total_prompt_tokens += gen.prompt_tokens
            total_completion_tokens += gen.completion_tokens
            total_latency_ms += gen.latency_ms

            diagnosis = extract_diagnosis(gen.text)
            code = extract_python_code(gen.text, entry_point=task.entry_point)

            if not code:
                cat = classify_failure(passed=False, extraction_failed=True)
                final_category = cat.value
                turns.append(
                    TurnRecord(
                        turn=turn,
                        diagnosis=diagnosis,
                        extracted_code="",
                        patch_hash="",
                        duplicate_patch=False,
                        passed=False,
                        failure_category=cat.value,
                        error_type="FormatExtractionError",
                        traceback="No valid Python code block found in model output.",
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                        llm_latency_ms=gen.latency_ms,
                        sandbox_latency_ms=0.0,
                    )
                )
                if turn < self.max_turns:
                    messages.append({"role": "assistant", "content": gen.text})
                    messages.append(
                        {
                            "role": "user",
                            "content": self._build_feedback_prompt(
                                turn=turn,
                                sandbox_res=None,
                                extraction_failed=True,
                                duplicate_patch=False,
                                episodic_memory=episodic_memory,
                            ),
                        }
                    )
                continue

            patch_hash = normalize_code_hash(code)
            is_duplicate = patch_hash in seen_hashes
            if is_duplicate:
                duplicate_count += 1

            if is_duplicate and self.mode == "reflexion":
                cat = classify_failure(passed=False, duplicate_patch=True)
                final_category = cat.value
                turns.append(
                    TurnRecord(
                        turn=turn,
                        diagnosis=diagnosis,
                        extracted_code=code,
                        patch_hash=patch_hash,
                        duplicate_patch=True,
                        passed=False,
                        failure_category=cat.value,
                        error_type="RepeatedPatchLoop",
                        traceback="Duplicate AST patch detected before execution.",
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                        llm_latency_ms=gen.latency_ms,
                        sandbox_latency_ms=0.0,
                    )
                )
                episodic_memory.append(
                    f"Turn {turn}: Repeated identical patch ({patch_hash}); must change logic."
                )
                if turn < self.max_turns:
                    messages.append({"role": "assistant", "content": gen.text})
                    messages.append(
                        {
                            "role": "user",
                            "content": self._build_feedback_prompt(
                                turn=turn,
                                sandbox_res=None,
                                extraction_failed=False,
                                duplicate_patch=True,
                                episodic_memory=episodic_memory,
                            ),
                        }
                    )
                continue

            seen_hashes.add(patch_hash)
            sandbox_res = run_in_sandbox(
                candidate_code=code,
                test_code=task.test_code,
                entry_point=task.entry_point,
                timeout_s=self.timeout_s,
            )
            total_latency_ms += sandbox_res.duration_ms

            cat = classify_failure(
                passed=sandbox_res.passed,
                duplicate_patch=is_duplicate,
                safety_blocked=sandbox_res.safety_blocked,
                timed_out=sandbox_res.timed_out,
                error_type=sandbox_res.error_type,
            )
            final_category = cat.value

            turns.append(
                TurnRecord(
                    turn=turn,
                    diagnosis=diagnosis,
                    extracted_code=code,
                    patch_hash=patch_hash,
                    duplicate_patch=is_duplicate,
                    passed=sandbox_res.passed,
                    failure_category=cat.value,
                    error_type=sandbox_res.error_type,
                    traceback=sandbox_res.traceback,
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                    llm_latency_ms=gen.latency_ms,
                    sandbox_latency_ms=sandbox_res.duration_ms,
                )
            )

            if sandbox_res.passed:
                solved = True
                break

            mem_note = diagnosis or f"Attempt failed with {sandbox_res.error_type}"
            episodic_memory.append(f"Turn {turn} ({sandbox_res.error_type}): {mem_note}")

            if turn < self.max_turns:
                messages.append({"role": "assistant", "content": gen.text})
                messages.append(
                    {
                        "role": "user",
                        "content": self._build_feedback_prompt(
                            turn=turn,
                            sandbox_res=sandbox_res,
                            extraction_failed=False,
                            duplicate_patch=False,
                            episodic_memory=episodic_memory,
                        ),
                    }
                )

        return TaskTrajectory(
            task_id=task.task_id,
            model=self.backend.name,
            mode=self.mode,
            solved=solved,
            turns_used=len(turns),
            final_failure_category=final_category,
            duplicate_patch_count=duplicate_count,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_latency_ms=total_latency_ms,
            turns=turns,
        )
