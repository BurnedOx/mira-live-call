import os
from typing import Dict, Any, Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings configuration"""
    
    # Application settings
    app_name: str = "Live Call Support System"
    app_version: str = "1.0.0"
    debug: bool = Field(False, env="DEBUG")
    
    # Redis configuration
    redis_url: str = Field("redis://localhost:6379", env="REDIS_URL")
    redis_password: Optional[str] = Field(None, env="REDIS_PASSWORD")
    
    # Audio processing settings
    sample_rate: int = 16000
    frame_duration: int = 32  # ms (matches the 1024-byte frames being received)
    vad_aggressiveness: int = 3
    audio_buffer_size: int = 1024
    
    # Whisper STT settings
    whisper_model_size: str = Field("large-v3", env="WHISPER_MODEL_SIZE")
    whisper_language: Optional[str] = Field(None, env="WHISPER_LANGUAGE")
    
    # TTS settings
    tts_model_name: str = Field("sesame/csm-1b", env="TTS_MODEL_NAME")
    tts_sample_audio_path: Optional[str] = Field(None, env="TTS_SAMPLE_AUDIO_PATH")
    
    # WebSocket settings
    websocket_port: int = Field(8000, env="WEBSOCKET_PORT")
    cors_origins: list = Field(["*"], env="CORS_ORIGINS")
    
    # Agent settings
    default_agent_language: str = Field("en", env="DEFAULT_AGENT_LANGUAGE")
    max_concurrent_calls: int = Field(100, env="MAX_CONCURRENT_CALLS")
    
    # Performance settings
    max_latency_ms: int = 2000
    processing_timeout: int = 30  # seconds
    
    # Logging settings
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_json_format: bool = Field(False, env="LOG_JSON_FORMAT")
    
    # Model download settings
    models_dir: str = Field("./models", env="MODELS_DIR")
    whisper_model_dir: str = Field("./models/whisper", env="WHISPER_MODEL_DIR")
    tts_model_dir: str = Field("./models/tts", env="TTS_MODEL_DIR")
    
    # Security settings
    secret_key: str = Field("your-secret-key-here", env="SECRET_KEY")
    jwt_algorithm: str = Field("HS256", env="JWT_ALGORITHM")
    
    # Monitoring settings
    prometheus_enabled: bool = Field(True, env="PROMETHEUS_ENABLED")
    grafana_enabled: bool = Field(False, env="GRAFANA_ENABLED")
    
    # Database settings
    database_url: str = Field("postgresql://user:password@localhost:5432/live_call_support", env="DATABASE_URL")
    
    # Storage settings
    upload_dir: str = Field("./uploads", env="UPLOAD_DIR")
    max_upload_size: int = Field(10485760, env="MAX_UPLOAD_SIZE")  # 10MB
    
    # Rate limiting
    rate_limit_requests: int = Field(100, env="RATE_LIMIT_REQUESTS")
    rate_limit_period: int = Field(60, env="RATE_LIMIT_PERIOD")  # seconds
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get settings instance"""
    return settings


def update_settings(**kwargs) -> None:
    """Update settings dynamically"""
    global settings
    for key, value in kwargs.items():
        if hasattr(settings, key):
            setattr(settings, key, value)


class AudioConfig:
    """Audio-specific configuration"""
    
    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_size = sample_rate * settings.frame_duration // 1000
        self.dtype = "float32"
        
    def get_frame_bytes(self) -> int:
        """Get number of bytes per frame"""
        return self.frame_size * 4  # 4 bytes per float32


class PipelineConfig:
    """Pipeline-specific configuration"""
    
    def __init__(self):
        self.vad_threshold = 0.5
        self.stt_chunk_size = 2  # seconds
        self.stt_overlap = 0.5  # seconds
        self.tts_response_timeout = 10  # seconds
        self.max_conversation_history = 10  # messages