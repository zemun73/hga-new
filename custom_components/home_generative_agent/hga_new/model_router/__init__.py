"""Model Router: free cloud models with quotas, cooldowns and bounded fallback."""

from .adapters import PRESETS, ChatResult, ModelInfo, OpenAICompatibleAdapter
from .errors import (
    AuthError,
    BadRequestError,
    ModelGoneError,
    NoModelAvailableError,
    ProviderError,
    RateLimitedError,
    TransientError,
)
from .http import AiohttpTransport, HttpResponse, HttpTransport
from .quota import QuotaTracker
from .router import Attempt, ModelRouter, ModelSpec, RoutedResult, TaskProfile

__all__ = [
    "PRESETS",
    "AiohttpTransport",
    "Attempt",
    "AuthError",
    "BadRequestError",
    "ChatResult",
    "HttpResponse",
    "HttpTransport",
    "ModelGoneError",
    "ModelInfo",
    "ModelRouter",
    "ModelSpec",
    "NoModelAvailableError",
    "OpenAICompatibleAdapter",
    "ProviderError",
    "QuotaTracker",
    "RateLimitedError",
    "RoutedResult",
    "TaskProfile",
    "TransientError",
]
