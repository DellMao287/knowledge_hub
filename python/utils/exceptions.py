"""
统一异常处理系统 — 定义应用特定异常类和全局异常处理器

异常分类:
  1. ConfigurationError - 配置相关错误
  2. ServiceError - 服务层错误
  3. ValidationError - 数据验证错误
  4. ExternalAPIError - 外部 API 错误
  5. NotFoundError - 资源未找到
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from fastapi import HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


# ── Custom Exceptions ──────────────────────────────────────────

class AppException(Exception):
    """应用基础异常类"""
    code: int = 500
    message: str = "Internal server error"
    details: Optional[Dict[str, Any]] = None
    
    def __init__(self, message: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        super().__init__(message or self.message)
        self.message = message or self.message
        self.details = details


class ConfigurationError(AppException):
    """配置错误"""
    code = 500
    message = "Configuration error"


class ServiceError(AppException):
    """服务层错误"""
    code = 503
    message = "Service unavailable"


class ValidationError(AppException):
    """数据验证错误"""
    code = 422
    message = "Validation failed"


class ExternalAPIError(AppException):
    """外部 API 错误"""
    code = 502
    message = "External service error"
    
    def __init__(self, message: Optional[str] = None, provider: Optional[str] = None, status_code: Optional[int] = None):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class NotFoundError(AppException):
    """资源未找到"""
    code = 404
    message = "Resource not found"


class RateLimitError(AppException):
    """请求限流错误"""
    code = 429
    message = "Rate limit exceeded"


class AuthenticationError(AppException):
    """认证错误"""
    code = 401
    message = "Unauthorized"


class PermissionError(AppException):
    """权限错误"""
    code = 403
    message = "Forbidden"


# ── HTTP Exception Converters ──────────────────────────────────

def app_exception_to_http(exc: AppException) -> HTTPException:
    """将应用异常转换为 HTTP 异常"""
    return HTTPException(
        status_code=exc.code,
        detail={
            "error": exc.message,
            "details": exc.details
        }
    )


# ── FastAPI Exception Handlers ────────────────────────────────

async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """应用异常处理器"""
    return JSONResponse(
        status_code=exc.code,
        content={
            "error": exc.message,
            "details": exc.details,
            "path": str(request.url.path),
            "timestamp": request.state.timestamp if hasattr(request.state, "timestamp") else ""
        }
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """请求验证异常处理器"""
    errors = []
    for error in exc.errors():
        field = ".".join(str(p) for p in error["loc"])
        errors.append({
            "field": field,
            "message": error["msg"],
            "type": error["type"]
        })
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation failed",
            "details": errors,
            "path": str(request.url.path)
        }
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """HTTP 异常处理器"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail if isinstance(exc.detail, str) else exc.detail.get("msg", "Unknown error"),
            "path": str(request.url.path)
        }
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """通用异常处理器"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "path": str(request.url.path),
            "details": str(exc) if settings.debug else None
        }
    )


# ── Exception Registration ────────────────────────────────────

def register_exception_handlers(app) -> None:
    """注册异常处理器到 FastAPI 应用"""
    app.add_exception_handler(AppException, app_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)


# ── Retry Decorator ──────────────────────────────────────────

import functools
import time
from typing import Callable, Tuple

from config import settings


def retry_on_failure(
    max_attempts: Optional[int] = None,
    backoff_factor: Optional[float] = None,
    retry_exceptions: Tuple[Type[Exception], ...] = (Exception,),
):
    """
    重试装饰器 — 在失败时自动重试
    
    Args:
        max_attempts: 最大重试次数
        backoff_factor: 退避因子
        retry_exceptions: 需要重试的异常类型
    """
    max_attempts = max_attempts or settings.retry_max_attempts
    backoff_factor = backoff_factor or settings.retry_backoff_factor
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except retry_exceptions as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        sleep_time = backoff_factor * (2 ** attempt)
                        await asyncio.sleep(sleep_time)
                    continue
            raise last_exception
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except retry_exceptions as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        sleep_time = backoff_factor * (2 ** attempt)
                        time.sleep(sleep_time)
                    continue
            raise last_exception
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


# ── Lazy import for settings ──────────────────────────────────

from config import settings
