"""
CX Pulse 2026 - Logging Configuration
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from config.settings import LOGS_DIR, PROJECT_ROOT


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    module_name: Optional[str] = None,
) -> logging.Logger:
    """
    Setup logging configuration for the pipeline.
    
    Args:
        level: Logging level.
        log_file: Optional log file name (defaults to timestamped file).
        module_name: Logger name (defaults to root).
    
    Returns:
        Configured logger.
    """
    if log_file is None:
        log_file = f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    log_path = LOGS_DIR / log_file
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    
    # File handler
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    
    # Configure logger
    logger = logging.getLogger(module_name or 'cx_pulse')
    logger.setLevel(logging.DEBUG)
    logger.handlers = []  # Clear existing handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get logger for a specific module."""
    return logging.getLogger(f'cx_pulse.{name}')


class PipelineLogger:
    """Context manager for pipeline step logging."""
    
    def __init__(self, step_name: str, logger: Optional[logging.Logger] = None):
        self.step_name = step_name
        self.logger = logger or get_logger('pipeline')
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"═══ START: {self.step_name} ═══")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if exc_type is None:
            self.logger.info(f"═══ END: {self.step_name} (completed in {elapsed:.2f}s) ═══")
        else:
            self.logger.error(f"═══ END: {self.step_name} (FAILED after {elapsed:.2f}s) ═══")
            self.logger.exception(f"Error in {self.step_name}")
        return False  # Don't suppress exceptions
    
    def log_metric(self, name: str, value: any):
        self.logger.info(f"  📊 {name}: {value}")
    
    def log_dataframe_info(self, name: str, df):
        if hasattr(df, 'shape'):
            self.logger.info(f"  📋 {name}: {df.shape[0]} rows × {df.shape[1]} cols")
            if hasattr(df, 'memory_usage'):
                mem_mb = df.memory_usage(deep=True).sum() / 1024**2
                self.logger.info(f"     Memory: {mem_mb:.1f} MB")


# Decorator for timing functions
def log_execution(logger: Optional[logging.Logger] = None):
    """Decorator to log function execution time."""
    import functools
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            log = logger or get_logger(func.__module__)
            start = datetime.now()
            log.debug(f"Executing {func.__name__}")
            try:
                result = func(*args, **kwargs)
                elapsed = (datetime.now() - start).total_seconds()
                log.debug(f"{func.__name__} completed in {elapsed:.2f}s")
                return result
            except Exception as e:
                elapsed = (datetime.now() - start).total_seconds()
                log.error(f"{func.__name__} failed after {elapsed:.2f}s: {e}")
                raise
        return wrapper
    return decorator