"""
工具模块 — 通用工具函数和辅助类
"""

from .exceptions import (
    AppException,
    AuthenticationError,
    ConfigurationError,
    ExternalAPIError,
    NotFoundError,
    PermissionError,
    RateLimitError,
    ServiceError,
    ValidationError,
    app_exception_to_http,
    register_exception_handlers,
    retry_on_failure,
)
from .logging import (
    RequestContextFilter,
    configure_logging,
    get_logger,
    log_exception,
    log_metrics,
)

__all__ = [
    # Exceptions
    "AppException",
    "AuthenticationError",
    "ConfigurationError",
    "ExternalAPIError",
    "NotFoundError",
    "PermissionError",
    "RateLimitError",
    "ServiceError",
    "ValidationError",
    "app_exception_to_http",
    "register_exception_handlers",
    "retry_on_failure",
    # Logging
    "RequestContextFilter",
    "configure_logging",
    "get_logger",
    "log_exception",
    "log_metrics",
]
