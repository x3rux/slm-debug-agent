"""Unit tests for sandbox safety policy, timeouts, smoke suite, and agent loops."""

from __future__ import annotations

import unittest

from src.agent import DebugAgent, DebugTask, extract_python_code, normalize_code_hash
from src.backends import MockBackend
from src.dataset import load_smoke_tasks
from src.sandbox import check_code_safety, run_in_sandbox
from src.taxonomy import FailureCategory


class TestSandboxAndAgent(unittest.TestCase):
    def test_ast_safety_blocks_dangerous_imports_and_calls(self) -> None:
        unsafe_snippets = [
            "import os\ndef f(): return os.getcwd()",
            "from subprocess import Popen\ndef f(): return Popen",
            "def f(): return eval('1+1')",
            "def f(): return open('/etc/passwd')",
            "def f(): return ().__class__.__base__.__subclasses__()",
        ]
        for snippet in unsafe_snippets:
            res = check_code_safety(snippet)
            self.assertFalse(res.safe, f"Expected unsafe for: {snippet}")
            self.assertTrue(res.violations)

    def test_sandbox_timeout_catches_infinite_loop(self) -> None:
        code = "def spin():\n    while True:\n        pass\n"
        tests = "def check(candidate):\n    candidate()\n"
        res = run_in_sandbox(code, tests, entry_point="spin", timeout_s=0.6)
        self.assertFalse(res.passed)
        self.assertTrue(res.timed_out)
        self.assertEqual(res.error_type, "TimeoutError")

    def test_sandbox_catches_syntax_error_before_execution(self) -> None:
        res = run_in_sandbox("def bad(x:\n    return x", "def check(c): pass", entry_point="bad")
        self.assertFalse(res.passed)
        self.assertEqual(res.error_type, "SyntaxError")

    def test_smoke_tasks_buggy_fails_and_canonical_passes(self) -> None:
        tasks = load_smoke_tasks()
        self.assertEqual(len(tasks), 10)
        for task in tasks:
            buggy_res = run_in_sandbox(task.buggy_code, task.test_code, entry_point=task.entry_point)
            self.assertFalse(buggy_res.passed, f"Buggy code unexpectedly passed for {task.task_id}")
            good_res = run_in_sandbox(
                task.canonical_solution, task.test_code, entry_point=task.entry_point
            )
            self.assertTrue(
                good_res.passed,
                f"Canonical solution failed for {task.task_id}: {good_res.traceback}",
            )

    def test_reflexion_detects_duplicate_patch_and_recovers(self) -> None:
        task = DebugTask(
            task_id="Unit/Dup",
            entry_point="add_one",
            prompt="Return x + 1.",
            buggy_code="def add_one(x):\n    return x - 1",
            test_code="def check(c):\n    assert c(2) == 3",
            canonical_solution="def add_one(x):\n    return x + 1",
        )
        backend = MockBackend(
            {
                "Unit/Dup": [
                    "DIAGNOSIS: try 1\n```python\ndef add_one(x):\n    return x - 1\n```",
                    "DIAGNOSIS: accidental repeat\n```python\ndef add_one(x):\n    return x - 1\n```",
                    "DIAGNOSIS: fixed sign\n```python\ndef add_one(x):\n    return x + 1\n```",
                ]
            }
        )
        agent = DebugAgent(backend, mode="reflexion", max_turns=4)
        traj = agent.solve(task)
        self.assertTrue(traj.solved)
        self.assertEqual(traj.turns_used, 3)
        self.assertEqual(traj.duplicate_patch_count, 1)
        self.assertEqual(traj.turns[1].failure_category, FailureCategory.REPEATED_PATCH_LOOP.value)

    def test_code_extraction_and_ast_hash_normalization(self) -> None:
        text = "DIAGNOSIS: off by one.\n```python\ndef foo(x):\n    return x + 1\n```"
        code = extract_python_code(text, entry_point="foo")
        self.assertIsNotNone(code)
        h1 = normalize_code_hash("def foo(x):\n    return x + 1")
        h2 = normalize_code_hash("def foo(x): # comment\n    return x+1\n")
        self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
