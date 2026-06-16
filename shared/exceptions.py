from fastapi import HTTPException, status


class GatewayException(Exception):
    def __init__(self, message: str, code: str = "GATEWAY_ERROR"):
        self.message = message
        self.code = code
        super().__init__(message)


class ProviderUnavailableError(GatewayException):
    def __init__(self, provider: str):
        super().__init__(f"Provider '{provider}' is unavailable", "PROVIDER_UNAVAILABLE")
        self.provider = provider


class AllProvidersFailedError(GatewayException):
    def __init__(self):
        super().__init__("All model providers failed to respond", "ALL_PROVIDERS_FAILED")


class ConfidenceBelowThresholdError(GatewayException):
    def __init__(self, score: float, threshold: float):
        super().__init__(
            f"Confidence {score:.1f} below threshold {threshold:.1f}",
            "LOW_CONFIDENCE",
        )
        self.score = score
        self.threshold = threshold


class PromptTooLongError(GatewayException):
    def __init__(self, tokens: int, limit: int):
        super().__init__(
            f"Prompt too long: {tokens} tokens exceeds limit of {limit}",
            "PROMPT_TOO_LONG",
        )


class InvalidModelError(GatewayException):
    def __init__(self, model: str):
        super().__init__(f"Model '{model}' is not registered", "INVALID_MODEL")


class RateLimitExceededError(GatewayException):
    def __init__(self):
        super().__init__("Rate limit exceeded", "RATE_LIMIT_EXCEEDED")


class AuthenticationError(GatewayException):
    def __init__(self, detail: str = "Invalid credentials"):
        super().__init__(detail, "AUTH_ERROR")


# ── HTTP exception helpers ───────────────────────────────────────────────────

def raise_not_found(resource: str, id: str):
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"{resource} '{id}' not found",
    )


def raise_bad_request(detail: str):
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=detail,
    )


def raise_unauthorized(detail: str = "Not authenticated"):
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )
