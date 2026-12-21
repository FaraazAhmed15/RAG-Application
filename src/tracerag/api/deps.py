"""Dependency providers for the API. Tests override via app.dependency_overrides."""

import hashlib
import hmac
import logging
import threading
import time

from fastapi import Depends, HTTPException, Request

from tracerag.config import Settings

logger = logging.getLogger("tracerag.api")


class TokenBucketLimiter:
    """In-memory per-key token bucket.

    PER-PROCESS ONLY: counters live in this process's memory, so limits reset on
    restart and are NOT shared across uvicorn workers or replicas.
    """

    def __init__(self, rate_per_min: float, burst: int) -> None:
        if rate_per_min <= 0 or burst <= 0:
            raise ValueError("rate_per_min and burst must be positive")
        self._refill_per_s = rate_per_min / 60.0
        self._burst = float(burst)
        self._tokens: dict[str, float] = {}
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens = self._tokens.get(key, self._burst)
            last = self._last.get(key, now)
            tokens = min(self._burst, tokens + (now - last) * self._refill_per_s)
            self._last[key] = now
            if tokens >= 1.0:
                self._tokens[key] = tokens - 1.0
                return True
            self._tokens[key] = tokens
            return False


class AllowAllLimiter:
    """No-op limiter used ONLY when Settings.benchmark_mode is explicitly set.

    A loud WARNING is logged at startup when it is activated; auth (X-API-Key)
    still applies. Never enable benchmark_mode outside load tests.
    """

    def allow(self, key: str) -> bool:
        return True


def _key_ids(settings: Settings) -> dict[str, str]:
    """key -> short id (sha256[:8]); raw keys never leave this function."""
    return {
        k.strip(): hashlib.sha256(k.strip().encode()).hexdigest()[:8]
        for k in settings.api_keys.split(",")
        if k.strip()
    }


def require_api_key(request: Request) -> str:
    """X-API-Key auth (constant-time compare). Returns the short api_key_id."""
    settings: Settings = request.app.state.settings
    provided = request.headers.get("x-api-key")
    if not provided:
        raise HTTPException(
            status_code=401, detail={"code": "unauthorized", "message": "missing X-API-Key header"}
        )
    for key, key_id in _key_ids(settings).items():
        if hmac.compare_digest(provided, key):
            request.state.api_key_id = key_id
            return key_id
    raise HTTPException(
        status_code=401, detail={"code": "unauthorized", "message": "invalid API key"}
    )


def require_rate_limit(request: Request, key_id: str = Depends(require_api_key)) -> None:
    """Rate limit per api_key_id (chains after auth); raises 429 when empty."""
    limiter = request.app.state.limiter
    if not limiter.allow(key_id):
        raise HTTPException(
            status_code=429, detail={"code": "rate_limited", "message": "rate limit exceeded"}
        )


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_pipeline(request: Request) -> object:
    return request.app.state.pipeline


def get_store(request: Request) -> object:
    return request.app.state.store
