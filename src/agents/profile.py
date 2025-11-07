from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
import uuid
from datetime import datetime


class AgentStatus(str, Enum):
    """Agent status enumeration"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    TRAINING = "training"
    ERROR = "error"


class VoiceType(str, Enum):
    """Voice type enumeration"""
    SYNTHETIC = "synthetic"
    CLONED = "cloned"
    DEFAULT = "default"


class LanguageProficiency(str, Enum):
    """Language proficiency levels"""
    NATIVE = "native"
    FLUENT = "fluent"
    PROFICIENT = "proficient"
    INTERMEDIATE = "intermediate"
    BASIC = "basic"


class AgentProfile(BaseModel):
    """Agent profile data model"""
    
    # Core identification
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(..., description="Agent display name")
    description: Optional[str] = Field(None, description="Agent description")
    status: AgentStatus = Field(AgentStatus.INACTIVE, description="Current agent status")
    
    # Language capabilities
    language: str = Field("en", description="Primary language code")
    language_proficiency: LanguageProficiency = Field(LanguageProficiency.FLUENT, description="Language proficiency level")
    supported_languages: List[str] = Field(default_factory=list, description="List of supported language codes")
    
    # Voice configuration
    voice_id: Optional[str] = Field(None, description="Voice identifier for TTS")
    voice_type: VoiceType = Field(VoiceType.SYNTHETIC, description="Type of voice synthesis")
    voice_settings: Dict[str, Any] = Field(default_factory=dict, description="Voice-specific settings")
    
    # Personality and behavior
    personality_traits: List[str] = Field(default_factory=list, description="List of personality traits")
    domain_expertise: List[str] = Field(default_factory=list, description="Areas of expertise")
    custom_phrases: List[str] = Field(default_factory=list, description="Custom phrases and responses")
    response_style: str = Field("professional", description="Response style (professional, casual, friendly, etc.)")
    
    # Technical configuration
    speech_model_path: Optional[str] = Field(None, description="Path to custom speech model")
    audio_sample_path: Optional[str] = Field(None, description="Path to audio sample for voice cloning")
    model_parameters: Dict[str, Any] = Field(default_factory=dict, description="Model-specific parameters")
    
    # Performance metrics
    call_count: int = Field(0, description="Total calls handled")
    average_response_time: float = Field(0.0, description="Average response time in seconds")
    success_rate: float = Field(0.0, description="Success rate percentage")
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    created_by: Optional[str] = Field(None, description="User who created the agent")
    tags: List[str] = Field(default_factory=list, description="Tags for categorization")
    
    # Configuration limits
    max_concurrent_calls: int = Field(10, description="Maximum concurrent calls allowed")
    call_timeout: int = Field(300, description="Call timeout in seconds")
    
    class Config:
        """Pydantic configuration"""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
        schema_extra = {
            "example": {
                "agent_id": "agent-123",
                "name": "Customer Support Agent",
                "description": "Professional customer support agent",
                "status": "active",
                "language": "en",
                "language_proficiency": "fluent",
                "supported_languages": ["en", "es"],
                "voice_id": "voice-001",
                "voice_type": "synthetic",
                "personality_traits": ["professional", "empathetic"],
                "domain_expertise": ["customer_service", "technical_support"],
                "response_style": "professional",
                "call_count": 150,
                "average_response_time": 1.5,
                "success_rate": 95.5
            }
        }
    
    def update_timestamp(self):
        """Update the updated_at timestamp"""
        self.updated_at = datetime.now()
    
    def increment_call_count(self):
        """Increment call count and update timestamp"""
        self.call_count += 1
        self.update_timestamp()
    
    def update_performance_metrics(self, response_time: float, success: bool = True):
        """Update performance metrics"""
        self.average_response_time = (
            (self.average_response_time * self.call_count + response_time) / 
            (self.call_count + 1)
        )
        
        if success:
            current_successes = self.success_rate * self.call_count / 100
            self.success_rate = ((current_successes + 1) / (self.call_count + 1)) * 100
        else:
            self.success_rate = (self.success_rate * self.call_count / 100) / (self.call_count + 1) * 100
        
        self.increment_call_count()
    
    def validate_language_support(self, language: str) -> bool:
        """Validate if agent supports the given language"""
        return language in self.supported_languages or language == self.language
    
    def get_voice_settings(self) -> Dict[str, Any]:
        """Get voice settings with defaults"""
        default_settings = {
            "speed": 1.0,
            "pitch": 1.0,
            "energy": 1.0,
            "emotion": "neutral",
            "stability": 0.5,
            "similarity_boost": 0.75
        }
        default_settings.update(self.voice_settings)
        return default_settings
    
    def to_api_response(self) -> Dict[str, Any]:
        """Convert to API response format"""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "status": self.status.value,
            "language": self.language,
            "supported_languages": self.supported_languages,
            "voice_id": self.voice_id,
            "voice_type": self.voice_type.value,
            "personality_traits": self.personality_traits,
            "domain_expertise": self.domain_expertise,
            "response_style": self.response_style,
            "performance": {
                "call_count": self.call_count,
                "average_response_time": self.average_response_time,
                "success_rate": self.success_rate
            },
            "configuration": {
                "max_concurrent_calls": self.max_concurrent_calls,
                "call_timeout": self.call_timeout
            },
            "metadata": {
                "created_at": self.created_at.isoformat(),
                "updated_at": self.updated_at.isoformat(),
                "tags": self.tags
            }
        }


class AgentCreationRequest(BaseModel):
    """Request model for creating a new agent"""
    
    name: str = Field(..., min_length=1, max_length=100, description="Agent name")
    description: Optional[str] = Field(None, max_length=500, description="Agent description")
    language: str = Field("en", description="Primary language code")
    supported_languages: List[str] = Field(default_factory=list, description="Supported languages")
    
    # Voice configuration
    voice_id: Optional[str] = Field(None, description="Voice identifier")
    voice_type: VoiceType = Field(VoiceType.SYNTHETIC, description="Voice type")
    
    # Personality configuration
    personality_traits: List[str] = Field(default_factory=list, description="Personality traits")
    domain_expertise: List[str] = Field(default_factory=list, description="Domain expertise")
    response_style: str = Field("professional", description="Response style")
    
    # Technical configuration
    audio_sample_path: Optional[str] = Field(None, description="Path to audio sample")
    model_parameters: Dict[str, Any] = Field(default_factory=dict, description="Model parameters")
    
    # Configuration
    max_concurrent_calls: int = Field(10, ge=1, le=100, description="Max concurrent calls")
    tags: List[str] = Field(default_factory=list, description="Agent tags")


class AgentUpdateRequest(BaseModel):
    """Request model for updating an existing agent"""
    
    name: Optional[str] = Field(None, min_length=1, max_length=100, description="Agent name")
    description: Optional[str] = Field(None, max_length=500, description="Agent description")
    status: Optional[AgentStatus] = Field(None, description="Agent status")
    
    # Voice configuration
    voice_id: Optional[str] = Field(None, description="Voice identifier")
    voice_settings: Optional[Dict[str, Any]] = Field(None, description="Voice settings")
    
    # Personality configuration
    personality_traits: Optional[List[str]] = Field(None, description="Personality traits")
    domain_expertise: Optional[List[str]] = Field(None, description="Domain expertise")
    response_style: Optional[str] = Field(None, description="Response style")
    
    # Configuration
    max_concurrent_calls: Optional[int] = Field(None, ge=1, le=100, description="Max concurrent calls")
    tags: Optional[List[str]] = Field(None, description="Agent tags")


class AgentSearchCriteria(BaseModel):
    """Search criteria for finding agents"""
    
    languages: Optional[List[str]] = Field(None, description="Required languages")
    status: Optional[AgentStatus] = Field(None, description="Agent status")
    domain_expertise: Optional[List[str]] = Field(None, description="Required expertise")
    tags: Optional[List[str]] = Field(None, description="Required tags")
    min_success_rate: Optional[float] = Field(None, ge=0, le=100, description="Minimum success rate")
    max_response_time: Optional[float] = Field(None, ge=0, description="Maximum response time")
    
    # Pagination
    page: int = Field(1, ge=1, description="Page number")
    page_size: int = Field(20, ge=1, le=100, description="Page size")


class AgentSearchResponse(BaseModel):
    """Response model for agent search"""
    
    agents: List[AgentProfile]
    total_count: int
    page: int
    page_size: int
    total_pages: int


class AgentPerformanceMetrics(BaseModel):
    """Detailed performance metrics for an agent"""
    
    agent_id: str
    time_period: str  # "day", "week", "month", "all_time"
    
    # Call metrics
    total_calls: int
    successful_calls: int
    failed_calls: int
    average_call_duration: float
    
    # Performance metrics
    average_response_time: float
    success_rate: float
    customer_satisfaction: Optional[float] = None
    
    # Language-specific metrics
    language_breakdown: Dict[str, Dict[str, float]]
    
    # Time series data
    hourly_metrics: Optional[List[Dict[str, Any]]] = None
    daily_metrics: Optional[List[Dict[str, Any]]] = None
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }