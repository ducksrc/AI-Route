from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, Float, Integer, Boolean, Text, DateTime, JSON, Numeric
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from datetime import datetime
import uuid

from shared.config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    # pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Set to False whenever the database cannot be reached. When False, get_db()
# yields None and callers transparently fall back to the file/memory store.
DB_AVAILABLE = True


def mark_db_unavailable() -> None:
    global DB_AVAILABLE
    DB_AVAILABLE = False


def mark_db_available() -> None:
    global DB_AVAILABLE
    DB_AVAILABLE = True


class Base(DeclarativeBase):
    pass


# ── ORM Models ───────────────────────────────────────────────────────────────

class UserORM(Base):
    __tablename__ = "users"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False)
    organization_id = Column(PG_UUID(as_uuid=True), nullable=True)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), default="user")
    created_at = Column(DateTime, default=datetime.utcnow)


class RequestORM(Base):
    __tablename__ = "requests"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PG_UUID(as_uuid=True), nullable=True)
    prompt = Column(Text, nullable=False)
    complexity_score = Column(Float, nullable=True)
    risk_score = Column(Float, nullable=True)
    selected_model = Column(String(100), nullable=True)
    tokens = Column(Integer, nullable=True)
    cost = Column(Numeric(10, 6), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    confidence = Column(Float, nullable=True)
    escalated = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ResponseORM(Base):
    __tablename__ = "responses"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(PG_UUID(as_uuid=True), nullable=False)
    response_text = Column(Text, nullable=False)
    feedback_rating = Column(Integer, nullable=True)
    escalated = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class RoutingDecisionORM(Base):
    __tablename__ = "routing_decisions"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(PG_UUID(as_uuid=True), nullable=False)
    selected_model = Column(String(100), nullable=False)
    alternative_models = Column(JSON, default=list)
    routing_reason = Column(Text, nullable=True)
    routing_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class FeedbackORM(Base):
    __tablename__ = "feedback"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(PG_UUID(as_uuid=True), nullable=False)
    rating = Column(Integer, nullable=False)
    comments = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelORM(Base):
    __tablename__ = "models"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(100), unique=True, nullable=False)
    provider = Column(String(50), nullable=False)
    tier = Column(String(20), nullable=False)
    avg_cost_per_1k_tokens = Column(Numeric(10, 6), default=0)
    avg_latency_ms = Column(Integer, default=0)
    success_rate = Column(Float, default=1.0)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)


async def get_db():
    """Yield a DB session, or None when the database is unavailable.

    Callers must treat a None session as "no database" and write/read via the
    file/memory fallback store instead.
    """
    if not DB_AVAILABLE:
        yield None
        return
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def create_tables():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
