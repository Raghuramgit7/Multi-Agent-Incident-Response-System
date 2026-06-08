"""Error handling & resilience helpers.

Two patterns every production agent needs:
  1. retry(): transient failures (LLM server blip, network) should be retried with
     backoff before giving up — not crash the run.
  2. AgentError + safe stage execution: a stage that fails should produce a
     STRUCTURED failure the orchestrator can route on, not an unhandled exception.

Keeping these tiny and explicit (rather than pulling a big library) makes the
behavior easy to read and to talk through in an interview.
"""

import time
import functools

from src.observability.logging_setup import get_logger

log = get_logger("resilience")


class AgentError(Exception):
    """Raised when an agent stage fails after exhausting retries."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        self.message = message
        super().__init__(f"[{stage}] {message}")


def retry(max_attempts: int = 3, base_delay: float = 1.0, exceptions=(Exception,)):
    """Retry a function with exponential backoff.

    Args:
        max_attempts: total tries before giving up.
        base_delay: seconds; doubles each attempt (1s, 2s, 4s, ...).
        exceptions: which exception types are considered retryable.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            attempt = 1
            while True:
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    if attempt >= max_attempts:
                        log.error("'%s' failed after %d attempts: %s",
                                  fn.__name__, attempt, exc)
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    log.warning("'%s' attempt %d/%d failed (%s); retrying in %.1fs",
                                fn.__name__, attempt, max_attempts, exc, delay)
                    time.sleep(delay)
                    attempt += 1
        return wrapper
    return decorator


def run_stage(stage_name: str, fn, *args, **kwargs):
    """Execute one pipeline stage, converting any failure into AgentError.

    This lets the orchestrator decide how to route on failure (e.g. abort safely,
    skip remediation) instead of the whole process crashing.
    """
    log.info("stage '%s' starting", stage_name)
    try:
        result = fn(*args, **kwargs)
        log.info("stage '%s' completed", stage_name)
        return result
    except Exception as exc:  # noqa: BLE001 - we intentionally catch broadly here
        log.exception("stage '%s' failed", stage_name)
        raise AgentError(stage_name, str(exc)) from exc
