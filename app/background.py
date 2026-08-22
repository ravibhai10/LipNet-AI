"""Run heavy pipeline work off the Streamlit UI thread.

Streamlit reruns the whole script on every interaction, so a long synchronous
call (model.predict over a full video, MP4 frame extraction, dataset
conversion) freezes the app for its whole duration.  This helper runs such
work on a bounded thread pool and stashes the result in a module-level dict
keyed by ``session_id``, so a later rerun can pick it up.

Typical wiring in the UI::

    if st.button("Decode video", key="btn_decode"):
        background.start_async("decode", heavy_fn, *args)
        st.rerun()

    state = background.get_async("decode")
    if state["running"]:
        st.info("Processing in the background…")
    elif state["done"]:
        if state["error"]:
            st.error(state["error"])
        else:
            ...render state["result"]...
        background.clear_async("decode")
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

# Bounded worker pool — heavy work never runs on the UI thread.
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="bgworker")
_lock = threading.RLock()
_RESULTS: dict[str, dict[str, Any]] = {}


def _session_id() -> str:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        return ctx.session_id if ctx else "default"
    except Exception:
        return "default"


def _key(name: str) -> str:
    return f"{_session_id()}:{name}"


def start_async(
    name: str,
    fn: Callable[..., Any],
    *args: Any,
    _timeout: Optional[float] = None,
    **kwargs: Any,
) -> None:
    """Launch ``fn`` on the background pool.

    Callers should then poll :func:`get_async`.  Results (or the exception
    repr) land in the status dict when the work finishes.
    """
    full = _key(name)
    with _lock:
        _RESULTS[full] = {
            "running": True, "done": False, "result": None,
            "error": None, "started": time.time(),
        }

    def _run() -> None:
        try:
            result = fn(*args, **kwargs)
            with _lock:
                _RESULTS[full].update(running=False, done=True, result=result)
        except Exception as exc:  # noqa: BLE001 — surface any worker failure
            with _lock:
                _RESULTS[full].update(running=False, done=True, error=repr(exc))

    _executor.submit(_run)


def get_async(name: str) -> dict[str, Any]:
    """Current status dict for a background job (never raises)."""
    with _lock:
        return dict(_RESULTS.get(
            _key(name),
            {"running": False, "done": False, "result": None, "error": None},
        ))


def clear_async(name: str) -> None:
    """Drop a finished job's result so a later rerun starts fresh."""
    with _lock:
        _RESULTS.pop(_key(name), None)


def is_running(name: str) -> bool:
    with _lock:
        return bool(_RESULTS.get(_key(name), {}).get("running"))


__all__ = ["start_async", "get_async", "clear_async", "is_running"]
