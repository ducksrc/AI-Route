import time
from collections import defaultdict
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from shared.config import get_settings

settings = get_settings()

# In-memory sliding window rate limiter (per IP).
# In production, use Redis with a Lua script for atomicity.
_windows: dict[str, list[float]] = defaultdict(list)


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = 60.0  # 1 minute

        hits = _windows[client_ip]
        # Remove timestamps outside the current window
        _windows[client_ip] = [t for t in hits if now - t < window]

        if len(_windows[client_ip]) >= settings.RATE_LIMIT_PER_MINUTE:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again in a minute."},
            )

        _windows[client_ip].append(now)
        return await call_next(request)
