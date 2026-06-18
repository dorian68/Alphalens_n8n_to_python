"""Best-effort, request-scoped AI token-usage accounting.

Accumulates per-LLM-call token usage for a single /run request, keyed by
``job_id``. Keyed-by-job_id (a module-level dict + lock) rather than contextvars
so it is robust to LangGraph executing sync nodes in worker threads.

Design goals:
- **Never raise.** Every public function swallows its own errors; a usage
  accounting problem must never affect the request that is being served.
- **Purely additive.** Nothing here changes existing behaviour; callers only
  *read* token counts that the LLM responses already contain.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

_lock = threading.Lock()
# job_id -> list of (model, prompt_tokens, completion_tokens)
_calls: Dict[str, List[Tuple[Optional[str], int, int]]] = {}
_MAX_KEYS = 2000  # backstop against leaks if a request never calls finish()


def begin(job_id: Optional[str]) -> None:
    if not job_id:
        return
    try:
        with _lock:
            if len(_calls) > _MAX_KEYS:
                _calls.clear()
            _calls[job_id] = []
    except Exception:
        pass


def record(job_id: Optional[str], model: Optional[str],
           prompt_tokens: Optional[int], completion_tokens: Optional[int]) -> None:
    if not job_id:
        return
    try:
        with _lock:
            bucket = _calls.get(job_id)
            if bucket is not None:
                bucket.append((model, int(prompt_tokens or 0), int(completion_tokens or 0)))
    except Exception:
        pass


def finish(job_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """Pop and aggregate usage for a job. Returns None if nothing was recorded."""
    if not job_id:
        return None
    try:
        with _lock:
            calls = _calls.pop(job_id, None)
    except Exception:
        calls = None
    if not calls:
        return None
    models = [m for (m, _p, _c) in calls if m]
    prompt = sum(c[1] for c in calls)
    completion = sum(c[2] for c in calls)
    return {
        "model": models[0] if models else None,
        "models_used": sorted(set(models)),
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
        "call_count": len(calls),
    }


def discard(job_id: Optional[str]) -> None:
    """Drop any accumulated usage for a job without returning it (cleanup)."""
    if not job_id:
        return
    try:
        with _lock:
            _calls.pop(job_id, None)
    except Exception:
        pass


def record_langchain(job_id: Optional[str], resp: Any, default_model: Optional[str] = None) -> None:
    """Capture usage from a LangChain chat-model ``.invoke()`` return value."""
    try:
        model = default_model
        prompt = completion = None
        um = getattr(resp, "usage_metadata", None)
        if isinstance(um, dict):
            prompt = um.get("input_tokens")
            completion = um.get("output_tokens")
        rm = getattr(resp, "response_metadata", None) or {}
        if isinstance(rm, dict):
            model = rm.get("model_name") or model
            if prompt is None or completion is None:
                tu = rm.get("token_usage") or rm.get("usage") or {}
                if isinstance(tu, dict):
                    prompt = prompt if prompt is not None else tu.get("prompt_tokens")
                    completion = completion if completion is not None else tu.get("completion_tokens")
        record(job_id, model, prompt, completion)
    except Exception:
        pass


def record_usage_obj(job_id: Optional[str], usage_obj: Any, model: Optional[str] = None) -> None:
    """Capture usage from an OpenAI/Cerebras-style ``usage`` object."""
    try:
        if usage_obj is None:
            return
        prompt = getattr(usage_obj, "prompt_tokens", None)
        completion = getattr(usage_obj, "completion_tokens", None)
        if prompt is None and isinstance(usage_obj, dict):
            prompt = usage_obj.get("prompt_tokens")
            completion = usage_obj.get("completion_tokens")
        record(job_id, model, prompt, completion)
    except Exception:
        pass
