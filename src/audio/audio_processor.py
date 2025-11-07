import asyncio
import json
import base64
import redis.asyncio as redis
from typing import Dict, Optional
from datetime import datetime

from ..core.pipeline import LiveCallPipeline
from ..core.config import settings
from ..utils.logger import get_logger


class AudioProcessor:
    """Audio processing service that bridges WebSocket and LiveCallPipeline"""
    
    def __init__(self, pipeline: LiveCallPipeline):
        self.logger = get_logger(__name__)
        self.pipeline = pipeline
        self.redis_url = settings.redis_url
        self.redis_client = None
        self.is_running = False
        self.active_processors: Dict[str, asyncio.Task] = {}
        
        self.logger.info("AudioProcessor initialized")
    
    async def initialize(self):
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("Redis connection established for AudioProcessor")
        except Exception as e:
            self.logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    async def start_processing(self):
        """Start processing audio from Redis"""
        self.is_running = True
        self.logger.info("Starting audio processing service")
        
        try:
            # Subscribe to audio input channels
            pubsub = self.redis_client.pubsub()
            await pubsub.psubscribe("audio_input:*")
            
            # Start listening for messages
            async for message in pubsub.listen():
                if message['type'] == 'pmessage':
                    await self._handle_audio_message(message)
                    
        except Exception as e:
            self.logger.error(f"Error in audio processing loop: {e}")
        finally:
            self.is_running = False
    
    async def _handle_audio_message(self, message: dict):
        """Handle incoming audio message from Redis"""
        try:
            data = json.loads(message['data'])
            call_id = data.get('call_id')
            client_id = data.get('client_id')
            audio_data = base64.b64decode(data.get('audio_data', ''))
            timestamp = data.get('timestamp')
            agent_id = data.get('agent_id')
            
            if not call_id or not audio_data or not client_id:
                self.logger.warning("Invalid audio message format")
                return
            
            # Process audio through pipeline
            await self._process_audio_chunk(call_id, client_id, audio_data, timestamp, agent_id)
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in audio message: {e}")
        except Exception as e:
            self.logger.error(f"Error handling audio message: {e}")
    
    async def _process_audio_chunk(self, call_id: str, client_id: str, audio_data: bytes, timestamp: float, agent_id: str = None):
        """Process a single audio chunk through the pipeline"""
        try:
            # Use provided agent_id or default
            if not agent_id:
                agent_id = "default-agent"
            
            # Get agent profile from agent manager
            agent_profile = await self.pipeline.agent_manager.get_agent(agent_id)
            if not agent_profile:
                agent_profile = {
                    'language': 'en',
                    'voice_id': 'default',
                    'name': 'Default Agent'
                }
            
            # Process audio through pipeline
            response_audio = await self.pipeline._process_audio_chunk(
                audio_data, call_id, agent_profile
            )
            
            if response_audio:
                # Publish response back to Redis for WebSocket handler
                await self._publish_audio_response(call_id, client_id, response_audio)
                
                self.logger.debug(f"Processed audio chunk for call {call_id}")
            else:
                self.logger.debug(f"No response generated for call {call_id}")
                
        except Exception as e:
            self.logger.error(f"Error processing audio for call {call_id}: {e}")
    
    async def _publish_audio_response(self, call_id: str, client_id: str, audio_data: bytes):
        """Publish processed audio response back to Redis"""
        try:
            response_message = {
                'call_id': call_id,
                'client_id': client_id,
                'audio_data': base64.b64encode(audio_data).decode('utf-8'),
                'processed_at': datetime.now().isoformat(),
                'timestamp': datetime.now().timestamp()
            }
            
            await self.redis_client.publish('audio_output', json.dumps(response_message))
            self.logger.debug(f"Published audio response for call {call_id}")
            
        except Exception as e:
            self.logger.error(f"Error publishing audio response for call {call_id}: {e}")
    
    async def shutdown(self):
        """Clean shutdown of audio processor"""
        self.logger.info("Shutting down AudioProcessor")
        self.is_running = False
        
        # Cancel all active processing tasks
        for task in self.active_processors.values():
            task.cancel()
        
        if self.redis_client:
            await self.redis_client.close()


# Global audio processor instance
audio_processor = None


async def get_audio_processor() -> AudioProcessor:
    """Get or create audio processor instance"""
    global audio_processor
    if audio_processor is None:
        # Create pipeline instance
        pipeline = LiveCallPipeline()
        await pipeline.initialize()
        
        # Create audio processor
        audio_processor = AudioProcessor(pipeline)
        await audio_processor.initialize()
    
    return audio_processor


async def start_audio_processing():
    """Start the audio processing service"""
    processor = await get_audio_processor()
    await processor.start_processing()


async def stop_audio_processing():
    """Stop the audio processing service"""
    global audio_processor
    if audio_processor:
        await audio_processor.shutdown()
        audio_processor = None