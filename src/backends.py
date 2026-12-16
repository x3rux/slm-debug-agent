"""Pluggable SLM inference backends (Hugging Face CUDA/CPU, OpenAI/Ollama, Mock)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class BaseBackend(ABC):
    name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        task_id: Optional[str] = None,
        turn: int = 1,
    ) -> GenerationResult:
        """Generate a completion from chat messages."""


class MockBackend(BaseBackend):
    """Deterministic backend for offline unit tests and pipeline verification."""

    def __init__(self, solutions_by_task: Optional[Dict[str, List[str]]] = None) -> None:
        self.name = "mock-slm"
        self._solutions = solutions_by_task or {}

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        task_id: Optional[str] = None,
        turn: int = 1,
    ) -> GenerationResult:
        start = time.perf_counter()
        if task_id and task_id in self._solutions:
            responses = self._solutions[task_id]
            idx = min(turn - 1, len(responses) - 1)
            text = responses[idx]
        else:
            text = "DIAGNOSIS: Unable to solve in mock mode.\n```python\npass\n```"
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        completion_tokens = len(text.split())
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
        )


class HuggingFaceBackend(BaseBackend):
    """Local PyTorch + Transformers inference backend optimized for 4GB+ consumer GPUs."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device == "cpu":
            self.model.to("cpu")
        self.model.eval()

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        task_id: Optional[str] = None,
        turn: int = 1,
    ) -> GenerationResult:
        import torch

        start = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=int(new_tokens.shape[0]),
            latency_ms=elapsed_ms,
        )


class OpenAICompatBackend(BaseBackend):
    """HTTP client for local Ollama (/v1) or OpenAI-compatible APIs (Groq, OpenRouter, etc.)."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.name = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        self.timeout_s = timeout_s

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        task_id: Optional[str] = None,
        turn: int = 1,
    ) -> GenerationResult:
        start = time.perf_counter()
        payload = {
            "model": self.name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GenerationResult(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=elapsed_ms,
        )
