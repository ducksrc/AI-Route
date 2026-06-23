from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from shared.config import get_settings
from shared.database import create_tables, mark_db_unavailable
from shared.exceptions import GatewayException
from apps.api_gateway.middleware.rate_limit import RateLimitMiddleware
from apps.api_gateway.routers import analyze, route, generate, feedback, analytics, models

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await create_tables()
    except Exception as e:
        mark_db_unavailable()
        print(f"[startup] DB not available ({e.__class__.__name__}): {e}")
        print("[startup] Running without database — analytics/feedback persisted to file/memory store")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Enterprise-grade intelligent LLM routing gateway. "
        "Analyzes every prompt, scores complexity and risk, routes to the optimal model, "
        "evaluates confidence, and escalates when needed."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.CORS_ORIGINS.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware)


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(GatewayException)
async def gateway_exception_handler(request: Request, exc: GatewayException):
    return JSONResponse(
        status_code=422,
        content={"error": exc.code, "detail": exc.message},
    )


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(analyze.router)
app.include_router(route.router)
app.include_router(generate.router)
app.include_router(feedback.router)
app.include_router(analytics.router)
app.include_router(models.router)


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "version": settings.APP_VERSION}


@app.get("/", tags=["Health"])
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
    }
