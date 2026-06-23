"""
File/memory fallback persistence.

When PostgreSQL is unavailable, every record that would have been written to the
database is instead appended to an in-memory store that is mirrored to a JSON
file on disk. The analytics and feedback endpoints transparently read from this
store, so the gateway stays fully functional without a database.
"""
import json
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

from services.analytics.domain.entities import AnalyticsEvent, RequestStats
from services.analytics.domain.interfaces import IAnalyticsRepository

logger = logging.getLogger(__name__)

# Persisted next to the backend package so it survives restarts.
_DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "fallback_store.json"


def _parse_dt(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return datetime.utcnow()


class FallbackStore:
    """Thread-safe in-memory store mirrored to a JSON file."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[dict] = []
        self.responses: list[dict] = []
        self.routing_decisions: list[dict] = []
        self.feedback: list[dict] = []
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────
    def _load(self) -> None:
        if not _DATA_FILE.exists():
            return
        try:
            data = json.loads(_DATA_FILE.read_text(encoding="utf-8"))
            self.requests = data.get("requests", [])
            self.responses = data.get("responses", [])
            self.routing_decisions = data.get("routing_decisions", [])
            self.feedback = data.get("feedback", [])
            logger.info("Loaded fallback store from %s (%d requests)", _DATA_FILE, len(self.requests))
        except Exception as e:  # corrupt / unreadable file — start fresh
            logger.warning("Could not load fallback store: %s", e)

    def _persist(self) -> None:
        try:
            _DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
            _DATA_FILE.write_text(
                json.dumps(
                    {
                        "requests": self.requests,
                        "responses": self.responses,
                        "routing_decisions": self.routing_decisions,
                        "feedback": self.feedback,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("Could not persist fallback store to disk: %s", e)

    # ── Writes ───────────────────────────────────────────────────────────────
    def add_generation(self, record: dict) -> None:
        with self._lock:
            self.requests.append({
                "id": record["request_id"],
                "user_id": record.get("user_id"),
                "prompt": record["prompt"],
                "complexity_score": record["complexity"],
                "risk_score": record["risk"],
                "selected_model": record["selected_model"],
                "tokens": record["tokens"],
                "cost": record["cost"],
                "latency_ms": record["latency_ms"],
                "confidence": record["confidence"],
                "escalated": record["escalated"],
                "created_at": record["created_at"],
            })
            self.responses.append({
                "request_id": record["request_id"],
                "response_text": record["response_text"],
                "escalated": record["escalated"],
                "created_at": record["created_at"],
            })
            self.routing_decisions.append({
                "request_id": record["request_id"],
                "selected_model": record["selected_model"],
                "alternative_models": record.get("alternatives", []),
                "routing_reason": record.get("routing_reason"),
                "routing_score": record.get("routing_score"),
                "created_at": record["created_at"],
            })
            self._persist()

    def request_exists(self, request_id: str) -> bool:
        with self._lock:
            return any(r["id"] == request_id for r in self.requests)

    def add_feedback(self, record: dict) -> None:
        with self._lock:
            self.feedback.append(record)
            self._persist()

    # ── Reads (used by the fallback analytics repository) ────────────────────
    def _recent_requests(self, days: int) -> list[dict]:
        since = datetime.utcnow() - timedelta(days=days)
        with self._lock:
            return [r for r in self.requests if _parse_dt(r["created_at"]) >= since]


fallback_store = FallbackStore()


class FallbackAnalyticsRepository(IAnalyticsRepository):
    """Computes the same aggregates as the Postgres repository, in pure Python."""

    def __init__(self, store: FallbackStore = fallback_store) -> None:
        self._store = store

    async def record_event(self, event: AnalyticsEvent) -> None:
        logger.debug("analytics event (fallback): type=%s request_id=%s", event.event_type, event.request_id)

    async def get_stats(self, days: int = 30) -> RequestStats:
        rows = self._store._recent_requests(days)
        total = len(rows)

        def avg(key: str) -> float:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return sum(vals) / len(vals) if vals else 0.0

        return RequestStats(
            total_requests=total,
            avg_complexity=avg("complexity_score"),
            avg_risk=avg("risk_score"),
            avg_confidence=avg("confidence"),
            avg_latency_ms=avg("latency_ms"),
            total_cost_usd=sum(float(r.get("cost") or 0) for r in rows),
            escalation_rate=(sum(1 for r in rows if r.get("escalated")) / total) if total else 0.0,
            model_distribution=await self.get_model_distribution(days),
        )

    async def get_model_distribution(self, days: int = 30) -> dict:
        rows = self._store._recent_requests(days)
        counts: dict[str, int] = {}
        for r in rows:
            model = r.get("selected_model")
            if model:
                counts[model] = counts.get(model, 0) + 1
        total = sum(counts.values()) or 1
        ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        return {
            model: {"count": count, "percentage": round(count / total * 100, 1)}
            for model, count in ordered
        }

    async def get_cost_summary(self, days: int = 30) -> dict:
        rows = self._store._recent_requests(days)
        agg: dict[str, dict] = {}
        for r in rows:
            model = r.get("selected_model")
            if not model:
                continue
            entry = agg.setdefault(model, {"total": 0.0, "count": 0})
            entry["total"] += float(r.get("cost") or 0)
            entry["count"] += 1
        ordered = sorted(agg.items(), key=lambda kv: kv[1]["total"], reverse=True)
        return {
            model: {
                "total_cost_usd": round(e["total"], 4),
                "request_count": e["count"],
                "avg_cost_usd": round(e["total"] / max(1, e["count"]), 6),
            }
            for model, e in ordered
        }

    async def get_requests_over_time(self, days: int = 30) -> list[dict]:
        rows = self._store._recent_requests(days)
        by_day: dict[str, dict] = {}
        for r in rows:
            day = _parse_dt(r["created_at"]).date().isoformat()
            entry = by_day.setdefault(day, {"requests": 0, "cost": 0.0})
            entry["requests"] += 1
            entry["cost"] += float(r.get("cost") or 0)
        return [
            {"day": day, "requests": e["requests"], "cost": round(e["cost"], 4)}
            for day, e in sorted(by_day.items())
        ]


async def persist_generation(db, record: dict) -> None:
    """
    Write a full generation bundle (request + response + routing decision).

    Tries the database first; on any failure (or when ``db`` is ``None`` because
    Postgres is unavailable) the record is written to the file/memory fallback.
    """
    if db is not None:
        # Imported lazily to avoid a hard dependency when the DB layer is unused.
        from shared.database import (
            RequestORM,
            ResponseORM,
            RoutingDecisionORM,
            mark_db_unavailable,
        )
        import uuid as _uuid

        try:
            db.add(RequestORM(
                id=_uuid.UUID(record["request_id"]),
                user_id=_uuid.UUID(record["user_id"]) if record.get("user_id") else None,
                prompt=record["prompt"],
                complexity_score=record["complexity"],
                risk_score=record["risk"],
                selected_model=record["selected_model"],
                tokens=record["tokens"],
                cost=record["cost"],
                latency_ms=record["latency_ms"],
                confidence=record["confidence"],
                escalated=record["escalated"],
                created_at=_parse_dt(record["created_at"]),
            ))
            db.add(ResponseORM(
                request_id=_uuid.UUID(record["request_id"]),
                response_text=record["response_text"],
                escalated=record["escalated"],
            ))
            db.add(RoutingDecisionORM(
                request_id=_uuid.UUID(record["request_id"]),
                selected_model=record["selected_model"],
                alternative_models=record.get("alternatives", []),
                routing_reason=record.get("routing_reason"),
                routing_score=record.get("routing_score"),
            ))
            await db.flush()
            await db.commit()
            return
        except Exception as e:
            logger.warning("DB write failed, falling back to file/memory store: %s", e)
            mark_db_unavailable()
            try:
                await db.rollback()
            except Exception:
                pass

    fallback_store.add_generation(record)
