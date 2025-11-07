from fastapi import APIRouter, HTTPException, Depends, status, Query
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict
import uuid
from datetime import datetime

from ..agents.profile import (
    AgentProfile, 
    AgentCreationRequest, 
    AgentUpdateRequest, 
    AgentSearchCriteria,
    AgentSearchResponse,
    AgentPerformanceMetrics
)
from ..agents.agent_manager import AgentManager
from ..core.pipeline import LiveCallPipeline, PipelineMetrics
from ..core.config import settings, get_settings
from ..utils.logger import get_logger, create_request_logger


# Create router
router = APIRouter(prefix="/api/v1", tags=["live-call-support"])

# Global instances (would be dependency injected in real app)
agent_manager = AgentManager()
pipeline = LiveCallPipeline()
logger = get_logger(__name__)


# @router.on_event("startup")
# async def startup_event():
#     """Initialize services on startup"""
#     try:
#         await agent_manager.initialize()
#         await pipeline.initialize()
#         logger.info("API routes initialized successfully")
#     except Exception as e:
#         logger.error(f"Failed to initialize API routes: {e}")
#         raise


# @router.on_event("shutdown")
# async def shutdown_event():
#     """Cleanup on shutdown"""
#     await agent_manager.shutdown()
#     await pipeline.shutdown()
#     logger.info("API routes shutdown completed")


# Agent Management Endpoints
@router.post("/agents", response_model=AgentProfile, status_code=status.HTTP_201_CREATED)
async def create_agent(
    request: AgentCreationRequest,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Create a new agent profile"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", "/api/v1/agents")
    
    try:
        agent = await agent_manager.create_agent(request)
        request_logger.end_request(201, 0)  # duration would be calculated in real implementation
        return agent
        
    except Exception as e:
        request_logger.log_error("CREATE_AGENT_ERROR", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create agent: {str(e)}"
        )


@router.get("/agents/{agent_id}", response_model=AgentProfile)
async def get_agent(
    agent_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Get agent profile by ID"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "GET", f"/api/v1/agents/{agent_id}")
    
    agent = await agent_manager.get_agent(agent_id)
    if not agent:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    request_logger.end_request(200, 0)
    return agent


@router.put("/agents/{agent_id}", response_model=AgentProfile)
async def update_agent(
    agent_id: str,
    request: AgentUpdateRequest,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Update an existing agent profile"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "PUT", f"/api/v1/agents/{agent_id}")
    
    agent = await agent_manager.update_agent(agent_id, request)
    if not agent:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    request_logger.end_request(200, 0)
    return agent


@router.delete("/agents/{agent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_agent(
    agent_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Delete an agent profile"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "DELETE", f"/api/v1/agents/{agent_id}")
    
    success = await agent_manager.delete_agent(agent_id)
    if not success:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    request_logger.end_request(204, 0)


@router.post("/agents/{agent_id}/activate", response_model=AgentProfile)
async def activate_agent(
    agent_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Activate an agent for handling calls"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", f"/api/v1/agents/{agent_id}/activate")
    
    success = await agent_manager.activate_agent(agent_id)
    if not success:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    agent = await agent_manager.get_agent(agent_id)
    request_logger.end_request(200, 0)
    return agent


@router.post("/agents/{agent_id}/deactivate", response_model=AgentProfile)
async def deactivate_agent(
    agent_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Deactivate an agent"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", f"/api/v1/agents/{agent_id}/deactivate")
    
    success = await agent_manager.deactivate_agent(agent_id)
    if not success:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    agent = await agent_manager.get_agent(agent_id)
    request_logger.end_request(200, 0)
    return agent


@router.post("/agents/search", response_model=AgentSearchResponse)
async def search_agents(
    criteria: AgentSearchCriteria,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Search agents based on criteria"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", "/api/v1/agents/search")
    
    agents = await agent_manager.search_agents(criteria)
    total_count = len(agents)  # This would be the total matching count in real implementation
    
    response = AgentSearchResponse(
        agents=agents,
        total_count=total_count,
        page=criteria.page,
        page_size=criteria.page_size,
        total_pages=(total_count + criteria.page_size - 1) // criteria.page_size
    )
    
    request_logger.end_request(200, 0)
    return response


@router.get("/agents", response_model=List[AgentProfile])
async def list_agents(
    status: Optional[str] = Query(None, description="Filter by status"),
    language: Optional[str] = Query(None, description="Filter by language"),
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """List all agents with optional filtering"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "GET", "/api/v1/agents")
    
    # Build search criteria from query parameters
    criteria = AgentSearchCriteria()
    if status:
        criteria.status = status
    if language:
        criteria.languages = [language]
    
    agents = await agent_manager.search_agents(criteria)
    request_logger.end_request(200, 0)
    return agents


# Call Management Endpoints
@router.post("/calls/{call_id}/start")
async def start_call(
    call_id: str,
    agent_id: str,
    language: str = Query(settings.default_agent_language, description="Call language"),
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Start a new call with specified agent"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", f"/api/v1/calls/{call_id}/start")
    
    # Validate agent exists and is active
    agent = await agent_manager.get_agent(agent_id)
    if not agent:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {agent_id} not found"
        )
    
    if agent.status != "active":
        request_logger.log_error("AGENT_INACTIVE", f"Agent {agent_id} is not active")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Agent {agent_id} is not active"
        )
    
    # In a real implementation, we would initialize call state here
    request_logger.end_request(200, 0)
    return {
        "call_id": call_id,
        "agent_id": agent_id,
        "language": language,
        "status": "started",
        "started_at": datetime.now().isoformat()
    }


@router.post("/calls/{call_id}/end")
async def end_call(
    call_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """End an active call"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", f"/api/v1/calls/{call_id}/end")
    
    # In a real implementation, we would clean up call state here
    await pipeline.end_call(call_id)
    
    request_logger.end_request(200, 0)
    return {
        "call_id": call_id,
        "status": "ended",
        "ended_at": datetime.now().isoformat()
    }


@router.post("/calls/{call_id}/swap-agent")
async def swap_agent(
    call_id: str,
    new_agent_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Swap agent during an active call"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", f"/api/v1/calls/{call_id}/swap-agent")
    
    # Validate new agent
    agent = await agent_manager.get_agent(new_agent_id)
    if not agent:
        request_logger.log_error("AGENT_NOT_FOUND", f"Agent {new_agent_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent {new_agent_id} not found"
        )
    
    # In a real implementation, we would handle agent swapping logic here
    request_logger.end_request(200, 0)
    return {
        "call_id": call_id,
        "old_agent_id": "previous_agent",  # This would be tracked in call state
        "new_agent_id": new_agent_id,
        "swapped_at": datetime.now().isoformat()
    }


@router.get("/calls/{call_id}/metrics")
async def get_call_metrics(
    call_id: str,
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Get metrics for a specific call"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "GET", f"/api/v1/calls/{call_id}/metrics")
    
    metrics = await pipeline.get_call_metrics(call_id)
    if not metrics:
        request_logger.log_error("CALL_NOT_FOUND", f"Call {call_id} not found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Call {call_id} not found"
        )
    
    request_logger.end_request(200, 0)
    return metrics


# System Management Endpoints
@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": settings.app_version,
        "services": {
            "agent_manager": "active",
            "pipeline": "active"
        }
    }


@router.get("/metrics")
async def get_system_metrics():
    """Get system-wide metrics"""
    agent_stats = await agent_manager.get_agent_statistics()
    
    # Get WebSocket connection stats
    from src.audio.websocket_handler import websocket_manager
    ws_stats = await websocket_manager.get_connection_stats()
    
    return {
        "timestamp": datetime.now().isoformat(),
        "agent_statistics": agent_stats,
        "system_metrics": {
            "active_connections": ws_stats.get("total_connections", 0),
            "active_calls": ws_stats.get("active_calls", 0),
            "total_calls_processed": agent_stats.get("total_calls", 0),
            "average_response_time": agent_stats.get("average_response_time", 0),
            "system_uptime": "0s"  # Would be calculated from startup time
        }
    }


@router.get("/config")
async def get_configuration():
    """Get current system configuration"""
    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "audio_settings": {
            "sample_rate": settings.sample_rate,
            "frame_duration": settings.frame_duration,
            "vad_aggressiveness": settings.vad_aggressiveness
        },
        "model_settings": {
            "whisper_model_size": settings.whisper_model_size,
            "tts_model_name": settings.tts_model_name
        },
        "performance_settings": {
            "max_concurrent_calls": settings.max_concurrent_calls,
            "max_latency_ms": settings.max_latency_ms
        }
    }


# Utility Endpoints
@router.get("/languages")
async def get_supported_languages():
    """Get list of supported languages"""
    # This would come from the STT service
    return {
        "supported_languages": [
            {"code": "en", "name": "English"},
            {"code": "es", "name": "Spanish"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"},
            {"code": "it", "name": "Italian"},
            {"code": "pt", "name": "Portuguese"},
            {"code": "ja", "name": "Japanese"},
            {"code": "ko", "name": "Korean"},
            {"code": "zh", "name": "Chinese"}
        ],
        "default_language": settings.default_agent_language
    }


@router.post("/audio/test")
async def test_audio_processing(
    audio_data: str,  # base64 encoded audio
    language: str = Query(settings.default_agent_language),
    request_id: str = Depends(lambda: str(uuid.uuid4()))
):
    """Test audio processing pipeline"""
    request_logger = create_request_logger(request_id)
    request_logger.start_request(request_id, "POST", "/api/v1/audio/test")
    
    # This would implement a full pipeline test
    # For now, return a mock response
    
    request_logger.end_request(200, 0)
    return {
        "status": "processed",
        "input_length": len(audio_data),
        "language": language,
        "processing_time_ms": 1500,
        "result": {
            "transcribed_text": "This is a test transcription",
            "synthesized_audio_length": 2048
        }
    }


# Error handlers
@router.get("/errors")
async def list_common_errors():
    """List common error codes and descriptions"""
    return {
        "errors": [
            {"code": "AGENT_NOT_FOUND", "description": "Specified agent not found"},
            {"code": "AGENT_INACTIVE", "description": "Agent is not active"},
            {"code": "CALL_NOT_FOUND", "description": "Call ID not found"},
            {"code": "AUDIO_PROCESSING_ERROR", "description": "Error processing audio"},
            {"code": "LANGUAGE_NOT_SUPPORTED", "description": "Language not supported"},
            {"code": "RATE_LIMIT_EXCEEDED", "description": "Rate limit exceeded"}
        ]
    }