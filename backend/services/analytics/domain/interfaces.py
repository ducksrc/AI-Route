from abc import ABC, abstractmethod
from typing import Optional
from .entities import AnalyticsEvent, RequestStats


class IAnalyticsRepository(ABC):
    @abstractmethod
    async def record_event(self, event: AnalyticsEvent) -> None:
        ...

    @abstractmethod
    async def get_stats(self, days: int = 30) -> RequestStats:
        ...

    @abstractmethod
    async def get_model_distribution(self, days: int = 30) -> dict:
        ...

    @abstractmethod
    async def get_cost_summary(self, days: int = 30) -> dict:
        ...

    @abstractmethod
    async def get_requests_over_time(self, days: int = 30) -> list[dict]:
        ...
