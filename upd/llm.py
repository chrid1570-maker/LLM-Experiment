"""LLM clients.

Every model in the experiment (reasoner, decomposer, teacher, judge) is reached
through the small :class:`LLM` interface. ``OpenAICompatibleLLM`` talks to any
OpenAI-compatible ``/chat/completions`` endpoint, which covers hosted APIs and
local servers such as vLLM (``vllm serve <model>``). ``MockLLM`` makes the whole
pipeline testable offline.

``TrackedLLM`` adds the two things the experiment depends on:

* usage accounting (calls, prompt and completion tokens) for efficiency metrics;
* an optional hard limit on input tokens, which enforces the "bounded" property
  of unit prompts (no reasoner call may see more than L context tokens).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .tokens import count_tokens


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLM(Protocol):
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse: ...


class InputTooLongError(RuntimeError):
    """Raised when a call would exceed the configured input-token limit."""


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    max_prompt_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
        }


@dataclass
class UsageTracker:
    usage: Usage = field(default_factory=Usage)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, r: LLMResponse) -> None:
        with self._lock:
            u = self.usage
            u.calls += 1
            u.prompt_tokens += r.prompt_tokens
            u.completion_tokens += r.completion_tokens
            u.max_prompt_tokens = max(u.max_prompt_tokens, r.prompt_tokens)

    def reset(self) -> Usage:
        with self._lock:
            old, self.usage = self.usage, Usage()
            return old


class TrackedLLM:
    """Wraps an LLM with usage accounting and an optional input-size limit."""

    def __init__(self, inner: LLM, max_input_tokens: int | None = None, name: str = "llm"):
        self.inner = inner
        self.max_input_tokens = max_input_tokens
        self.name = name
        self.tracker = UsageTracker()

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        if self.max_input_tokens is not None:
            n = count_tokens(prompt) + count_tokens(system or "")
            if n > self.max_input_tokens:
                raise InputTooLongError(
                    f"{self.name}: prompt has {n} tokens, limit is {self.max_input_tokens}")
        r = self.inner.complete(prompt, system=system, max_tokens=max_tokens,
                                temperature=temperature, stop=stop)
        self.tracker.add(r)
        return r


class MockLLM:
    """Offline LLM driven by a Python function ``fn(prompt, system) -> str``."""

    def __init__(self, fn: Callable[[str, str | None], str]):
        self.fn = fn
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        with self._lock:
            self.prompts.append(prompt)
        text = self.fn(prompt, system)
        return LLMResponse(text, count_tokens(prompt) + count_tokens(system or ""),
                           count_tokens(text))


class OpenAICompatibleLLM:
    """Client for an OpenAI-compatible chat-completions endpoint (stdlib only)."""

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout: float = 600.0,
                 max_retries: int = 5, extra_body: dict | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "EMPTY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, **self.extra_body}
        if stop:
            body["stop"] = stop
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=data, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.loads(resp.read())
                text = out["choices"][0]["message"]["content"] or ""
                usage = out.get("usage") or {}
                return LLMResponse(
                    text,
                    usage.get("prompt_tokens") or count_tokens(prompt) + count_tokens(system or ""),
                    usage.get("completion_tokens") or count_tokens(text))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise RuntimeError(f"LLM request failed: {e.code} {e.read()[:500]!r}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"LLM request failed: {e}") from e
            time.sleep(delay)
            delay *= 2
        raise RuntimeError("unreachable")


class CachedLLM:
    """Caches deterministic (temperature 0) calls in a JSONL file."""

    def __init__(self, inner: LLM, path: str):
        self.inner = inner
        self.path = path
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        if temperature > 0:
            return self.inner.complete(prompt, system=system, max_tokens=max_tokens,
                                       temperature=temperature, stop=stop)
        key = hashlib.sha256(json.dumps([prompt, system, max_tokens, stop]).encode()).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
        if hit:
            return LLMResponse(hit["text"], hit["prompt_tokens"], hit["completion_tokens"])
        r = self.inner.complete(prompt, system=system, max_tokens=max_tokens,
                                temperature=temperature, stop=stop)
        rec = {"key": key, "text": r.text, "prompt_tokens": r.prompt_tokens,
               "completion_tokens": r.completion_tokens}
        with self._lock:
            self._cache[key] = rec
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return r


def build_llm(cfg: dict) -> LLM:
    """Build an LLM from a config dict (see configs/models.yaml)."""
    kind = cfg.get("type", "openai")
    if kind == "openai":
        llm: LLM = OpenAICompatibleLLM(
            model=cfg["model"], base_url=cfg.get("base_url", "http://localhost:8000/v1"),
            api_key_env=cfg.get("api_key_env", "OPENAI_API_KEY"),
            timeout=cfg.get("timeout", 600.0), extra_body=cfg.get("extra_body"))
    elif kind == "mock":
        from .mock import heuristic_mock_llm
        llm = heuristic_mock_llm()
    else:
        raise ValueError(f"unknown LLM type: {kind}")
    if cfg.get("cache"):
        llm = CachedLLM(llm, cfg["cache"])
    return llm
