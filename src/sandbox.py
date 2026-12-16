"""AST static safety guard and timeout-bounded subprocess sandbox."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

BLOCKED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "ctypes",
        "importlib",
        "pathlib",
        "urllib",
        "http",
        "requests",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
        "pty",
        "fcntl",
        "resource",
        "webbrowser",
    }
)

BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

BLOCKED_ATTRS = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)


@dataclass
class SafetyCheckResult:
    safe: bool
    syntax_error: Optional[str] = None
    violations: List[str] | None = None


@dataclass
class SandboxResult:
    passed: bool
    timed_out: bool = False
    safety_blocked: bool = False
    error_type: Optional[str] = None
    error_message: str = ""
    traceback: str = ""
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0


def check_code_safety(code: str) -> SafetyCheckResult:
    """Parse Python code and verify syntax + static safety policies before execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}: {exc.msg}" if exc.lineno else str(exc)
        return SafetyCheckResult(safe=False, syntax_error=f"SyntaxError ({line_info})")

    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BLOCKED_MODULES:
                    violations.append(f"Blocked import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in BLOCKED_MODULES:
                    violations.append(f"Blocked import-from: '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                violations.append(f"Blocked builtin call: '{node.func.id}()'")
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS:
                violations.append(f"Blocked dunder attribute access: '{node.attr}'")

    if violations:
        return SafetyCheckResult(safe=False, violations=violations)
    return SafetyCheckResult(safe=True, violations=[])


def _parse_error_from_stderr(stderr: str) -> Tuple[Optional[str], str]:
    """Extract the terminal Python exception class and message from a traceback."""
    lines = [ln.strip() for ln in stderr.strip().splitlines() if ln.strip()]
    if not lines:
        return None, ""
    last_line = lines[-1]
    if ":" in last_line:
        err_type, err_msg = last_line.split(":", 1)
        return err_type.strip(), err_msg.strip()
    return last_line, ""


def run_in_sandbox(
    candidate_code: str,
    test_code: str,
    entry_point: Optional[str] = None,
    timeout_s: float = 5.0,
) -> SandboxResult:
    """Validate candidate code via AST policy and run unit tests in an isolated subprocess."""
    start = time.perf_counter()

    safety = check_code_safety(candidate_code)
    if safety.syntax_error:
        return SandboxResult(
            passed=False,
            error_type="SyntaxError",
            error_message=safety.syntax_error,
            traceback=safety.syntax_error,
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )
    if not safety.safe:
        msg = "; ".join(safety.violations or ["Unsafe code detected"])
        return SandboxResult(
            passed=False,
            safety_blocked=True,
            error_type="SafetyPolicyViolation",
            error_message=msg,
            traceback=f"SafetyPolicyViolation: {msg}",
            duration_ms=(time.perf_counter() - start) * 1000.0,
        )

    harness_parts = [candidate_code.rstrip(), "", test_code.rstrip()]
    if entry_point and f"check({entry_point})" not in test_code and "def check(" in test_code:
        harness_parts.append(f"\ncheck({entry_point})\n")
    full_script = "\n".join(harness_parts) + "\n"

    with tempfile.TemporaryDirectory(prefix="slm_sandbox_") as tmpdir:
        script_path = os.path.join(tmpdir, "run_eval_case.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(full_script)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                passed=False,
                timed_out=True,
                error_type="TimeoutError",
                error_message=f"Execution exceeded {timeout_s:.1f}s timeout limit.",
                traceback=f"TimeoutError: Execution exceeded {timeout_s:.1f}s timeout limit.",
                duration_ms=(time.perf_counter() - start) * 1000.0,
            )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if proc.returncode == 0:
        return SandboxResult(
            passed=True,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            duration_ms=elapsed_ms,
        )

    err_type, err_msg = _parse_error_from_stderr(proc.stderr)
    # Keep traceback compact for SLM context windows
    tb_lines = proc.stderr.strip().splitlines()
    compact_tb = "\n".join(tb_lines[-15:]) if len(tb_lines) > 15 else proc.stderr.strip()
    return SandboxResult(
        passed=False,
        error_type=err_type or "RuntimeError",
        error_message=err_msg,
        traceback=compact_tb,
        stdout=proc.stdout.strip(),
        stderr=proc.stderr.strip(),
        duration_ms=elapsed_ms,
    )
