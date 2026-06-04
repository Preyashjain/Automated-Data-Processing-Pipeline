"""
Structured logging setup for the pipeline.
"""
import logging
import json
from datetime import datetime
from typing import Any, Optional


class JSONFormatter(logging.Formatter):
    """Custom formatter that outputs JSON logs."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        if hasattr(record, 'job_id'):
            log_data['job_id'] = record.job_id
        if hasattr(record, 'stage'):
            log_data['stage'] = record.stage
        if hasattr(record, 'extra_data'):
            log_data['extra_data'] = record.extra_data
        
        return json.dumps(log_data)


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a structured logger.
    
    Args:
        name: Logger name (typically __name__).
        level: Logging level (default: INFO).
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
    
    return logger


class ContextualLogger:
    """Helper class for logging with context."""
    
    def __init__(self, logger: logging.Logger, job_id: Optional[str] = None):
        """
        Initialize contextual logger.
        
        Args:
            logger: Base logger instance.
            job_id: Optional job ID to include in all logs.
        """
        self.logger = logger
        self.job_id = job_id
    
    def log_stage(self, stage: str, message: str, level: int = logging.INFO, 
                  extra_data: Optional[dict] = None) -> None:
        """
        Log a pipeline stage event.
        
        Args:
            stage: Pipeline stage name.
            message: Log message.
            level: Log level.
            extra_data: Additional context data.
        """
        record = self.logger.makeRecord(
            self.logger.name,
            level,
            '(unknown file)',
            0,
            message,
            (),
            None,
        )
        record.job_id = self.job_id
        record.stage = stage
        record.extra_data = extra_data
        self.logger.handle(record)
    
    def info(self, message: str, extra_data: Optional[dict] = None) -> None:
        """Log info message with context."""
        self.log_stage('general', message, logging.INFO, extra_data)
    
    def error(self, message: str, extra_data: Optional[dict] = None) -> None:
        """Log error message with context."""
        self.log_stage('general', message, logging.ERROR, extra_data)
    
    def debug(self, message: str, extra_data: Optional[dict] = None) -> None:
        """Log debug message with context."""
        self.log_stage('general', message, logging.DEBUG, extra_data)
