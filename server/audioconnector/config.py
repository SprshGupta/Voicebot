"""
Configuration module for Genesys-Pipecat bridge.

Provides centralized, type-safe configuration management with validation.
"""
import os
from typing import Optional
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)


class PipecatConfig(BaseModel):
    """Pipecat service configuration"""
    url: str = Field(default="ws://localhost:7860/ws", description="Pipecat bot WebSocket URL")
    sample_rate: int = Field(default=16000, description="Pipecat audio sample rate")
    # sample_rate: int = Field(default=8000, description="Pipecat audio sample rate")
    reconnect_attempts: int = Field(default=5, description="Maximum reconnection attempts")
    reconnect_delay_base: float = Field(default=1.0, description="Base delay for exponential backoff (seconds)")
    reconnect_delay_max: float = Field(default=30.0, description="Maximum reconnection delay (seconds)")
    connection_timeout: float = Field(default=10.0, description="Connection timeout (seconds)")
    
    @validator('sample_rate')
    def validate_sample_rate(cls, v):
        if v not in [8000, 16000, 24000, 48000]:
            raise ValueError(f"Invalid sample rate: {v}. Must be 8000, 16000, 24000, or 48000")
        return v


class GenesysConfig(BaseModel):
    """Genesys AudioHook configuration"""
    # sample_rate: int = Field(default=16000, description="Genesys audio sample rate")###
    sample_rate: int = Field(default=8000, description="Genesys audio sample rate")
    channels: int = Field(default=1, description="Audio channels")
    sample_width: int = Field(default=2, description="Sample width in bytes (16-bit)")
    max_binary_message_size: int = Field(default=64000, description="Maximum binary message size")
    
    @validator('sample_rate')
    def validate_sample_rate(cls, v):
        if v not in [8000, 16000]:
            raise ValueError(f"Invalid Genesys sample rate: {v}. Must be 8000 or 16000")
        return v


class AudioConfig(BaseModel):
    """Audio processing configuration"""
    # Genesys PCMU format: 100ms frame = 800 bytes (8000 samples/sec * 0.1 sec * 1 byte/sample)
    chunk_size: int = Field(default=800, description="Audio chunk size in bytes (100ms at 8kHz mono PCMU)")

    # chunk_size: int = Field(default=20, description="Audio chunk size in bytes (100ms at 8kHz mono PCMU)")
    max_buffer_size: int = Field(default=64000, description="Maximum buffer size in bytes (8 seconds)")
    base_send_interval: float = Field(default=0.020, description="Base send interval (20ms for smoother delivery)")
    min_send_interval: float = Field(default=0.020, description="Minimum send interval (20ms)")
    max_send_interval: float = Field(default=0.100, description="Maximum send interval (100ms)")
    
    @validator('chunk_size', 'max_buffer_size')
    def validate_positive(cls, v):
        if v <= 0:
            raise ValueError(f"Value must be positive: {v}")
        return v


class ServerConfig(BaseModel):
    """Server configuration"""
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=7860, description="Server port")
    max_connections: int = Field(default=100, description="Maximum concurrent connections")
    session_timeout: int = Field(default=180, description="Session timeout in seconds")
    
    @validator('port')
    def validate_port(cls, v):
        if not (1 <= v <= 65535):
            raise ValueError(f"Invalid port: {v}. Must be between 1 and 65535")
        return v


class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field(default="INFO", description="Log level")
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )
    
    @validator('level')
    def validate_level(cls, v):
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return v.upper()


class MonitoringConfig(BaseModel):
    """Monitoring and metrics configuration"""
    enabled: bool = Field(default=True, description="Enable monitoring")
    metrics_interval: int = Field(default=60, description="Metrics collection interval (seconds)")
    health_check_interval: int = Field(default=30, description="Health check interval (seconds)")


class Config(BaseModel):
    """Main configuration class"""
    pipecat: PipecatConfig = Field(default_factory=PipecatConfig)
    genesys: GenesysConfig = Field(default_factory=GenesysConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    
    # Environment-specific settings
    environment: str = Field(default="development", description="Environment name")
    debug: bool = Field(default=False, description="Debug mode")
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Create configuration from environment variables"""
        return cls(
            pipecat=PipecatConfig(
                url=os.getenv("PIPECAT_URL", "ws://localhost:7860/ws"),
                sample_rate=int(os.getenv("PIPECAT_SAMPLE_RATE", "16000")),
                reconnect_attempts=int(os.getenv("PIPECAT_RECONNECT_ATTEMPTS", "5")),
                reconnect_delay_base=float(os.getenv("PIPECAT_RECONNECT_DELAY_BASE", "1.0")),
                reconnect_delay_max=float(os.getenv("PIPECAT_RECONNECT_DELAY_MAX", "30.0")),
                connection_timeout=float(os.getenv("PIPECAT_CONNECTION_TIMEOUT", "10.0")),
            ),
            genesys=GenesysConfig(
                sample_rate=int(os.getenv("GENESYS_SAMPLE_RATE", "8000")),
                channels=int(os.getenv("GENESYS_CHANNELS", "1")),
                sample_width=int(os.getenv("GENESYS_SAMPLE_WIDTH", "2")),
                max_binary_message_size=int(os.getenv("GENESYS_MAX_BINARY_MESSAGE_SIZE", "64000")),
            ),
            audio=AudioConfig(
                chunk_size=int(os.getenv("AUDIO_CHUNK_SIZE", "800")),
                max_buffer_size=int(os.getenv("AUDIO_MAX_BUFFER_SIZE", "40000")),
                base_send_interval=float(os.getenv("AUDIO_BASE_SEND_INTERVAL", "0.100")),
                min_send_interval=float(os.getenv("AUDIO_MIN_SEND_INTERVAL", "0.080")),
                max_send_interval=float(os.getenv("AUDIO_MAX_SEND_INTERVAL", "0.200")),
            ),
            server=ServerConfig(
                host=os.getenv("SERVER_HOST", "0.0.0.0"),
                port=int(os.getenv("SERVER_PORT", "7860")),
                max_connections=int(os.getenv("SERVER_MAX_CONNECTIONS", "100")),
                session_timeout=int(os.getenv("SERVER_SESSION_TIMEOUT", "180")),
            ),
            logging=LoggingConfig(
                level=os.getenv("LOG_LEVEL", "INFO"),
            ),
            monitoring=MonitoringConfig(
                enabled=os.getenv("MONITORING_ENABLED", "true").lower() == "true",
                metrics_interval=int(os.getenv("METRICS_INTERVAL", "60")),
                health_check_interval=int(os.getenv("HEALTH_CHECK_INTERVAL", "30")),
            ),
            environment=os.getenv("ENVIRONMENT", "development"),
            debug=os.getenv("DEBUG", "false").lower() == "true",
        )


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance"""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def reload_config() -> Config:
    """Reload configuration from environment"""
    global _config
    _config = Config.from_env()
    return _config

