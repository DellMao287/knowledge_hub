"""
日志系统 — 统一日志配置、结构化日志输出

特性:
  1. 支持 JSON 和文本两种格式
  2. 根据环境自动调整日志级别
  3. 结构化日志包含请求上下文
  4. 支持日志轮转
"""

from __future__ import annotations

import json
import logging
import logging.config
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

from pythonjsonlogger import jsonlogger

from config import settings


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """自定义 JSON 日志格式化器"""
    
    def add_fields(self, log_record: Dict[str, Any], record: logging.LogRecord, message_dict: Dict[str, Any]) -> None:
        super().add_fields(log_record, record, message_dict)
        
        # 添加基本字段
        if not log_record.get("timestamp"):
            log_record["timestamp"] = datetime.utcnow().isoformat()
        
        if not log_record.get("level"):
            log_record["level"] = record.levelname
        
        if not log_record.get("logger"):
            log_record["logger"] = record.name
        
        # 添加请求上下文（如果存在）
        if hasattr(record, "request_id"):
            log_record["request_id"] = record.request_id
        
        if hasattr(record, "user_id"):
            log_record["user_id"] = record.user_id
        
        if hasattr(record, "endpoint"):
            log_record["endpoint"] = record.endpoint


class RequestContextFilter(logging.Filter):
    """请求上下文过滤器 - 自动注入请求ID等信息"""
    
    def __init__(self, request_id: Optional[str] = None, user_id: Optional[str] = None, endpoint: Optional[str] = None):
        self.request_id = request_id
        self.user_id = user_id
        self.endpoint = endpoint
    
    def filter(self, record: logging.LogRecord) -> bool:
        if self.request_id:
            record.request_id = self.request_id
        if self.user_id:
            record.user_id = self.user_id
        if self.endpoint:
            record.endpoint = self.endpoint
        return True


def configure_logging() -> None:
    """配置日志系统"""
    log_level = settings.log_level.upper()
    log_format = settings.log_format.lower()
    
    handlers: Dict[str, Dict[str, Any]] = {
        "console": {
            "class": "logging.StreamHandler",
            "level": log_level,
            "formatter": log_format,
            "stream": sys.stdout,
        },
    }
    
    # 如果配置了日志文件，添加文件处理器
    if settings.log_file:
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": log_level,
            "formatter": log_format,
            "filename": settings.log_file,
            "maxBytes": 1024 * 1024 * 50,  # 50MB
            "backupCount": 10,
            "encoding": "utf-8",
        }
    
    formatters: Dict[str, Dict[str, Any]] = {
        "text": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        },
        "json": {
            "()": CustomJsonFormatter,
            "format": "%(timestamp)s %(level)s %(logger)s %(message)s",
        },
    }
    
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": formatters,
        "handlers": handlers,
        "loggers": {
            "": {
                "handlers": list(handlers.keys()),
                "level": log_level,
                "propagate": True,
            },
            "uvicorn": {
                "handlers": list(handlers.keys()),
                "level": log_level,
                "propagate": False,
            },
            "fastapi": {
                "handlers": list(handlers.keys()),
                "level": log_level,
                "propagate": False,
            },
            "langchain": {
                "handlers": list(handlers.keys()),
                "level": "WARNING",  # LangChain 默认日志太多
                "propagate": False,
            },
        },
    })


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """获取日志记录器"""
    return logging.getLogger(name or __name__)


def log_exception(logger: logging.Logger, exc: Exception, context: Optional[Dict[str, Any]] = None) -> None:
    """
    统一的异常日志记录
    """
    logger.error(
        "Exception occurred",
        exc_info=True,
        extra=context or {}
    )


def log_metrics(logger: logging.Logger, metrics: Dict[str, Any]) -> None:
    """
    记录性能指标
    """
    logger.info(
        "Metrics",
        extra={"metrics": metrics}
    )
