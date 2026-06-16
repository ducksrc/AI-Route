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

    # OpenAI / GitHub Models
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: str = "https://models.inference.ai.azure.com"
    OPENAI_MODEL_SMALL: str = "gpt-4o-mini"
    OPENAI_MODEL_MEDIUM: str = "gpt-4o-mini"
    OPENAI_MODEL_LARGE: str = "gpt-4o"

    # Anthropic
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"

    # Google Gemini
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL_SMALL: str = "gemini-1.5-flash"
    GEMINI_MODEL_LARGE: str = "gemini-1.5-pro"

    # Ollama (local LLMs)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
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
