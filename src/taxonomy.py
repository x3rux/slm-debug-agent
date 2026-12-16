"""Automated 6-class failure taxonomy for SLM code-repair trajectories."""

from __future__ import annotations

from enum import Enum
from typing import Optional


class FailureCategory(str, Enum):
    PASSED = "PASSED"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    FORMAT_EXTRACTION_ERROR = "FORMAT_EXTRACTION_ERROR"
    LOGIC_ASSERTION_ERROR = "LOGIC_ASSERTION_ERROR"
    RUNTIME_EXCEPTION = "RUNTIME_EXCEPTION"
    REPEATED_PATCH_LOOP = "REPEATED_PATCH_LOOP"
    TIMEOUT_OR_SANDBOX_VIOLATION = "TIMEOUT_OR_SANDBOX_VIOLATION"


def classify_failure(
    *,
    passed: bool,
    extraction_failed: bool = False,
    duplicate_patch: bool = False,
    safety_blocked: bool = False,
    timed_out: bool = False,
    error_type: Optional[str] = None,
) -> FailureCategory:
    """Map an individual turn's execution outcome to an orthogonal failure class."""
    if passed:
        return FailureCategory.PASSED
    if extraction_failed:
        return FailureCategory.FORMAT_EXTRACTION_ERROR
    if duplicate_patch:
        return FailureCategory.REPEATED_PATCH_LOOP
    if safety_blocked or timed_out:
        return FailureCategory.TIMEOUT_OR_SANDBOX_VIOLATION
    if error_type in {"SyntaxError", "IndentationError", "TabError"}:
        return FailureCategory.SYNTAX_ERROR
    if error_type == "AssertionError":
        return FailureCategory.LOGIC_ASSERTION_ERROR
    return FailureCategory.RUNTIME_EXCEPTION
