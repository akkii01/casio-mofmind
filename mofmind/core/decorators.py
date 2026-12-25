"""Production Decorators & Context Managers: latency_budget_ms, privacy_schema_guard, inference_profile."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import re
import time
import tracemalloc
from typing import Any, Callable, Iterator, TypeVar

from pydantic import BaseModel
import torch
import yaml

from mofmind.config import get_settings

F = TypeVar("F", bound=Callable[..., Any])


class LatencyBudgetExceeded(RuntimeError):
    """Raised when a strict latency budget is violated."""


class PrivacyViolationError(ValueError):
    """Raised when @privacy_schema_guard detects forbidden speech/audio fields or patterns."""


def _load_privacy_rules() -> tuple[set[str], list[re.Pattern[str]]]:
    cfg_path = get_settings().configs_dir / "privacy_patterns.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    fields = {str(k).lower() for k in raw["forbidden_field_names"]}
    pats = [re.compile(p) for p in raw["speech_leakage_regex"]]
    return fields, pats


def inspect_payload_privacy(obj: Any) -> None:
    """Recursively verify that no forbidden field name or speech-leakage pattern exists."""
    forbidden_fields, speech_pats = _load_privacy_rules()

    def _walk(node: Any) -> None:
        if isinstance(node, BaseModel):
            _walk(node.model_dump())
        elif isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in forbidden_fields:
                    raise PrivacyViolationError(f"Forbidden privacy field detected: '{k}'")
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            for pat in speech_pats:
                if pat.search(node):
                    raise PrivacyViolationError(f"Speech-leakage pattern detected in value: '{node[:60]}'")

    _walk(obj)


def privacy_schema_guard(fn: F) -> F:
    """Decorator blocking any return value or dict/model containing speech/audio fields."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        res = fn(*args, **kwargs)
        inspect_payload_privacy(res)
        return res

    return wrapper  # type: ignore[return-value]


def latency_budget_ms(budget_ms: float = 15.0, strict: bool = False) -> Callable[[F], F]:
    """Measure execution time with perf_counter_ns; raise in strict mode if over budget."""

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter_ns()
            res = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            if strict and elapsed_ms > budget_ms:
                raise LatencyBudgetExceeded(
                    f"{fn.__name__} took {elapsed_ms:.2f} ms > {budget_ms:.2f} ms budget"
                )
            return res

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def inference_profile() -> Iterator[dict[str, float]]:
    """Context manager entering torch.inference_mode() and recording latency + peak RAM."""
    stats: dict[str, float] = {}
    tracemalloc.start()
    t0 = time.perf_counter_ns()
    with torch.inference_mode():
        yield stats
    stats["elapsed_ms"] = round((time.perf_counter_ns() - t0) / 1e6, 3)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats["peak_kb"] = round(peak / 1024.0, 2)