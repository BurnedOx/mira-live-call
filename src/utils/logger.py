import logging
import sys
from typing import Optional
import structlog
from datetime import datetime


def setup_logging(level: str = "INFO", json_format: bool = False):
    """
    Setup structured logging with structlog
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        json_format: Whether to use JSON format for logging
    """
    # Convert string level to logging constant
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # Configure standard logging
    logging.basicConfig(
        format="%(message)s",
        level=log_level,
        stream=sys.stdout
    )
    
    # Configure structlog
    processors = [
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    
    if json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())
    
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: Optional[str] = None) -> structlog.BoundLogger:
    """
    Get a structured logger instance
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Structured logger instance
    """
    if name is None:
        name = "live_call_support"
    
    return structlog.get_logger(name)


class RequestLogger:
    """Logger for tracking request/response cycles"""
    
    def __init__(self, logger: structlog.BoundLogger):
        self.logger = logger
        self.request_id = None
        
    def start_request(self, request_id: str, method: str, path: str, **kwargs):
        """Log the start of a request"""
        self.request_id = request_id
        self.logger.info(
            "request_started",
            request_id=request_id,
            method=method,
            path=path,
            **kwargs
        )
        
    def end_request(self, status_code: int, duration_ms: float, **kwargs):
        """Log the end of a request"""
        if self.request_id:
            self.logger.info(
                "request_completed",
                request_id=self.request_id,
                status_code=status_code,
                duration_ms=duration_ms,
                **kwargs
            )
            
    def log_error(self, error_type: str, error_message: str, **kwargs):
        """Log an error"""
        self.logger.error(
            "request_error",
            request_id=self.request_id,
            error_type=error_type,
            error_message=error_message,
            **kwargs
        )


class PerformanceLogger:
    """Logger for performance metrics"""
    
    def __init__(self, logger: structlog.BoundLogger):
        self.logger = logger
        
    def log_latency(self, operation: str, latency_ms: float, **kwargs):
        """Log operation latency"""
        self.logger.info(
            "operation_latency",
            operation=operation,
            latency_ms=latency_ms,
            **kwargs
        )
        
    def log_throughput(self, operation: str, count: int, duration_seconds: float, **kwargs):
        """Log operation throughput"""
        throughput = count / duration_seconds if duration_seconds > 0 else 0
        self.logger.info(
            "operation_throughput",
            operation=operation,
            count=count,
            duration_seconds=duration_seconds,
            throughput_per_second=throughput,
            **kwargs
        )
        
    def log_accuracy(self, operation: str, accuracy: float, total_samples: int, **kwargs):
        """Log operation accuracy"""
        self.logger.info(
            "operation_accuracy",
            operation=operation,
            accuracy=accuracy,
            total_samples=total_samples,
            **kwargs
        )


class AudioLogger:
    """Logger for audio processing events"""
    
    def __init__(self, logger: structlog.BoundLogger):
        self.logger = logger
        
    def log_audio_chunk(self, call_id: str, chunk_size: int, sample_rate: int, **kwargs):
        """Log audio chunk processing"""
        self.logger.debug(
            "audio_chunk_processed",
            call_id=call_id,
            chunk_size=chunk_size,
            sample_rate=sample_rate,
            **kwargs
        )
        
    def log_speech_detection(self, call_id: str, speech_detected: bool, confidence: float, **kwargs):
        """Log speech detection results"""
        self.logger.debug(
            "speech_detection",
            call_id=call_id,
            speech_detected=speech_detected,
            confidence=confidence,
            **kwargs
        )
        
    def log_transcription(self, call_id: str, text: str, language: str, confidence: float, **kwargs):
        """Log transcription results"""
        # Truncate long text for logging
        truncated_text = text[:100] + "..." if len(text) > 100 else text
        
        self.logger.info(
            "transcription_completed",
            call_id=call_id,
            text_length=len(text),
            truncated_text=truncated_text,
            language=language,
            confidence=confidence,
            **kwargs
        )
        
    def log_synthesis(self, call_id: str, text_length: int, audio_length: int, **kwargs):
        """Log speech synthesis results"""
        self.logger.info(
            "synthesis_completed",
            call_id=call_id,
            text_length=text_length,
            audio_length=audio_length,
            **kwargs
        )


# Default logger instance
setup_logging()
logger = get_logger()


def create_request_logger(request_id: str) -> RequestLogger:
    """Create a request logger for a specific request"""
    return RequestLogger(get_logger().bind(request_id=request_id))


def create_performance_logger() -> PerformanceLogger:
    """Create a performance logger"""
    return PerformanceLogger(get_logger())


def create_audio_logger() -> AudioLogger:
    """Create an audio logger"""
    return AudioLogger(get_logger())


# Context variables for request tracking
import contextvars
current_request_id = contextvars.ContextVar('request_id', default=None)


def set_request_id(request_id: str):
    """Set the current request ID for context-aware logging"""
    current_request_id.set(request_id)


def get_context_logger() -> structlog.BoundLogger:
    """Get a logger with current context (request ID)"""
    request_id = current_request_id.get()
    if request_id:
        return get_logger().bind(request_id=request_id)
    return get_logger()