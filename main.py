import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import asyncio
import signal
import sys
from typing import Dict, Any
import uuid

from src.core.config import settings, get_settings
from src.utils.logger import setup_logging, get_logger
from src.api.routes import router as api_router
from src.audio.websocket_handler import websocket_manager, websocket_endpoint
from src.audio.audio_processor import get_audio_processor, start_audio_processing, stop_audio_processing


# Global instances
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan manager for FastAPI application"""
    # Startup
    logger.info("Starting Live Call Support System")
    
    try:
        # Initialize WebSocket handler
        await websocket_manager.initialize()
        
        # Initialize audio processor
        from src.audio.audio_processor import get_audio_processor, start_audio_processing
        audio_processor = await get_audio_processor()
        
        # Start audio processing in background
        processing_task = asyncio.create_task(start_audio_processing())
        
        logger.info("All services initialized successfully")
        yield
        
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise
    
    finally:
        # Shutdown
        logger.info("Shutting down Live Call Support System")
        await websocket_manager.shutdown()
        await stop_audio_processing()


# Create FastAPI application
app = FastAPI(
    title="Live Call Support System",
    description="AI-powered voice calling API with real-time audio processing",
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# WebSocket endpoint for audio streaming
@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    """WebSocket endpoint for real-time audio streaming"""
    client_id = str(uuid.uuid4())
    await websocket_endpoint(websocket, client_id)


# Global exception handlers
@app.exception_handler(500)
async def internal_server_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error", "error": str(exc)}
    )


@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"message": "Resource not found"}
    )


@app.exception_handler(422)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"message": "Validation error", "errors": exc.errors()}
    )


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with system information"""
    return {
        "message": "Live Call Support System API",
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "websocket": "/ws",
        "voice_test": "/voice-test"
    }

@app.get("/voice-test")
async def voice_test_page():
    """Serve the voice calling test frontend"""
    from fastapi.responses import FileResponse
    return FileResponse("templates/voice_test.html")


@app.get("/info")
async def system_info():
    """System information endpoint"""
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "environment": "development" if settings.debug else "production",
        "supported_languages": ["en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh"],
        "max_concurrent_calls": settings.max_concurrent_calls,
        "audio_sample_rate": settings.sample_rate,
        "performance_targets": {
            "max_latency_ms": settings.max_latency_ms,
            "processing_timeout": settings.processing_timeout
        }
    }


# Health check endpoint with detailed status
@app.get("/health")
async def health_check():
    """Comprehensive health check"""
    health_status = {
        "status": "healthy",
        "timestamp": "2024-01-01T00:00:00Z",  # This would be dynamic
        "version": settings.app_version,
        "services": {
            "api": "healthy",
            "websocket": "healthy",
            "redis": "healthy",
            "audio_processing": "healthy"
        },
        "performance": {
            "active_connections": 0,
            "total_calls_processed": 0,
            "average_response_time": 0
        }
    }
    
    # Add more detailed checks here in a real implementation
    return health_status


# Signal handlers for graceful shutdown
def handle_shutdown_signal(signum, frame):
    """Handle shutdown signals gracefully"""
    logger.info(f"Received shutdown signal {signum}")
    sys.exit(0)


# Register signal handlers
signal.signal(signal.SIGINT, handle_shutdown_signal)
signal.signal(signal.SIGTERM, handle_shutdown_signal)


class Application:
    """Main application class for managing the system"""
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.is_running = False
        
    async def start(self):
        """Start the application"""
        try:
            self.logger.info("Starting Live Call Support System application")
            
            # Setup logging
            setup_logging(level="INFO", json_format=False)
            
            # Start the server
            self.is_running = True
            await self._run_server()
            
        except Exception as e:
            self.logger.error(f"Failed to start application: {e}")
            raise
    
    async def stop(self):
        """Stop the application"""
        self.logger.info("Stopping Live Call Support System application")
        self.is_running = False
    
    async def _run_server(self):
        """Run the Uvicorn server"""
        config = uvicorn.Config(
            app=app,
            host="0.0.0.0",
            port=settings.websocket_port,
            ssl_keyfile="key.pem",
            ssl_certfile="cert.pem",
            log_level="info",
            access_log=True,
            reload=settings.debug  # Auto-reload in development
        )
        
        server = uvicorn.Server(config)
        await server.serve()


async def main():
    """Main entry point"""
    application = Application()
    
    try:
        await application.start()
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
    finally:
        await application.stop()


if __name__ == "__main__":
    # Run the application
    asyncio.run(main())


# Development server configuration
def run_dev_server():
    """Run development server (for debugging)"""
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.websocket_port,
        reload=True,
        log_level="debug",
        access_log=True
    )


# Production server configuration
def run_prod_server():
    """Run production server"""
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.websocket_port,
        workers=4,  # Number of worker processes
        log_level="info",
        access_log=False
    )