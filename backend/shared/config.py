from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Adaptive AI Gateway"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    SECRET_KEY: str  # Must be set via environment variable — no default allowed

    # Database
    DATABASE_URL: str  # Must be set via environment variable — no default allowed

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # CORS
    CORS_ORIGINS: str = "http://localhost:5173"

    # OpenAI / GitHub Models (free — billed against your GitHub PAT)
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: str = "https://models.inference.ai.azure.com"
    OPENAI_MODEL_LARGE: str = "gpt-4o"

    # ── Routing model catalog ─────────────────────────────────────────────────
    # The router picks among the ENABLED models below. Leave a value blank to
    # drop that slot. All GitHub Models go through the OpenAI-compatible endpoint.
    #
    # SMALL tier — cheap GitHub Models for simple, low-risk prompts.
    GH_SMALL_MODEL_A: str = "gpt-4o-mini"
    GH_SMALL_MODEL_B: str = "Mistral-Nemo"
    # MEDIUM tier — GitHub Models workhorse.
    GH_MEDIUM_MODEL: str = "gpt-4o"

    # Anthropic Claude (separate API — LARGE tier). Set the key/base URL to enable.
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_BASE_URL: Optional[str] = None
    # Set false for internal proxies that use a self-signed certificate.
    ANTHROPIC_VERIFY_SSL: bool = True
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"
    ANTHROPIC_MODEL_SONNET: str = "claude-sonnet-4-6"
    ANTHROPIC_MODEL_OPUS: str = "claude-opus-4-1"

    # Ollama (optional local LLM). Set OLLAMA_ENABLED=true to add it to the catalog.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_ENABLED: bool = False
    OLLAMA_MODEL: str = "llama3"

    # Routing thresholds
    ROUTING_SMALL_MAX: float = 3.0
    ROUTING_MEDIUM_MAX: float = 6.0
    CONFIDENCE_RETURN_THRESHOLD: float = 85.0
    CONFIDENCE_RETRY_THRESHOLD: float = 70.0
    CONFIDENCE_ESCALATE_THRESHOLD: float = 50.0

    # Rate limiting
    RATE_LIMIT_PER_MINUTE: int = 60

    # JWT
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()
