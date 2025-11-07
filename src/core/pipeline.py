import asyncio
import logging
from typing import Dict, List, Optional, AsyncGenerator
import numpy as np

from .config import settings, AudioConfig, PipelineConfig
from src.audio.vad import VADProcessor
from src.services.stt_service import WhisperSTTService
from src.services.tts_service import TTSService
from src.agents.agent_manager import AgentManager
from src.utils.logger import get_logger


class LiveCallPipeline:
    """Main orchestrator for the live call processing pipeline"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.audio_config = AudioConfig()
        self.pipeline_config = PipelineConfig()
        self.logger = get_logger(__name__)
        
        # Initialize components
        self.vad = VADProcessor(aggressiveness=settings.vad_aggressiveness,
                              sample_rate=settings.sample_rate,
                              frame_duration=settings.frame_duration)
        self.stt = WhisperSTTService(model_size=settings.whisper_model_size, sample_rate=settings.sample_rate)
        self.tts = TTSService(sample_rate=settings.sample_rate)
        self.agent_manager = AgentManager()
        
        # State management
        self.active_calls = {}
        self.conversation_contexts = {}
        
    async def initialize(self):
        """Initialize all pipeline components"""
        self.logger.info("Initializing Live Call Pipeline")
        
        # Initialize services
        await self.stt.initialize()
        await self.tts.initialize()
        await self.agent_manager.initialize()
        
        self.logger.info("Live Call Pipeline initialized successfully")
    
    async def process_audio_stream(self, 
                                 audio_stream: AsyncGenerator[bytes, None], 
                                 call_id: str, 
                                 agent_id: str) -> AsyncGenerator[bytes, None]:
        """
        Complete pipeline: VAD -> STT -> TTS
        Process audio stream and yield audio responses
        
        Args:
            audio_stream: Async generator yielding audio bytes
            call_id: Unique identifier for the call
            agent_id: Agent identifier for voice and language
        
        Yields:
            Audio response bytes
        """
        self.logger.info(f"Starting audio processing pipeline for call {call_id}")
        
        # Get agent profile
        agent_profile = await self.agent_manager.get_agent(agent_id)
        if not agent_profile:
            raise ValueError(f"Agent {agent_id} not found")
        
        # Initialize call state
        await self._initialize_call_state(call_id, agent_id)
        
        # Process audio stream
        async for audio_chunk in audio_stream:
            try:
                # Process through pipeline
                response_audio = await self._process_audio_chunk(
                    audio_chunk, call_id, agent_profile
                )
                
                if response_audio:
                    yield response_audio
                    
            except Exception as e:
                self.logger.error(f"Error processing audio chunk for call {call_id}: {e}")
                # Yield empty audio to avoid breaking the stream
                yield b''
    
    async def _process_audio_chunk(self, 
                                 audio_chunk: bytes, 
                                 call_id: str, 
                                 agent_profile: Dict) -> Optional[bytes]:
        """Process a single audio chunk through the pipeline"""
        
        # Step 1: Voice Activity Detection
        if not self.vad.detect_speech(audio_chunk):
            self.logger.debug(f"No speech detected in chunk for call {call_id}")
            return None
        
        # Step 2: Speech-to-Text
        stt_result = await self.stt.transcribe_audio(
            audio_chunk, 
            language=agent_profile.get('language', settings.default_agent_language)
        )
        
        if not stt_result.get('text'):
            self.logger.debug(f"No text detected in STT result for call {call_id}")
            return None
        
        # Update conversation context
        await self._update_conversation_context(call_id, stt_result)
        
        # Step 3: Generate response text (simple echo for now - no LLM layer)
        response_text = self._generate_simple_response(stt_result['text'])
        
        # Step 4: Text-to-Speech
        tts_result = await self.tts.synthesize_speech(
            text=response_text,
            language=agent_profile.get('language', settings.default_agent_language),
            voice_id=agent_profile.get('voice_id')
        )
        
        return tts_result
    
    async def _initialize_call_state(self, call_id: str, agent_id: str):
        """Initialize state for a new call"""
        self.active_calls[call_id] = {
            'agent_id': agent_id,
            'start_time': asyncio.get_event_loop().time(),
            'audio_chunks_processed': 0,
            'last_activity': asyncio.get_event_loop().time()
        }
        
        self.conversation_contexts[call_id] = {
            'messages': [],
            'language': settings.default_agent_language,
            'last_response': None
        }
    
    async def _update_conversation_context(self, call_id: str, stt_result: Dict):
        """Update conversation context with new STT result"""
        if call_id not in self.conversation_contexts:
            await self._initialize_call_state(call_id, 'default')
        
        context = self.conversation_contexts[call_id]
        context['messages'].append({
            'type': 'user',
            'text': stt_result['text'],
            'timestamp': asyncio.get_event_loop().time(),
            'language': stt_result.get('language', 'en')
        })
        
        # Keep only recent messages
        if len(context['messages']) > self.pipeline_config.max_conversation_history:
            context['messages'] = context['messages'][-self.pipeline_config.max_conversation_history:]
    
    def _generate_simple_response(self, user_text: str) -> str:
        """
        Generate a simple response (echo with confirmation)
        In a real implementation, this would use an LLM
        """
        # Simple echo response for demonstration
        responses = [
            f"I heard you say: {user_text}",
            f"You mentioned: {user_text}",
            f"Thank you for saying: {user_text}",
            f"I understand: {user_text}"
        ]
        
        import random
        return random.choice(responses)
    
    async def get_call_metrics(self, call_id: str) -> Dict:
        """Get metrics for a specific call"""
        if call_id not in self.active_calls:
            return {}
        
        call_data = self.active_calls[call_id]
        return {
            'call_id': call_id,
            'agent_id': call_data['agent_id'],
            'duration': asyncio.get_event_loop().time() - call_data['start_time'],
            'chunks_processed': call_data['audio_chunks_processed'],
            'active': True
        }
    
    async def end_call(self, call_id: str):
        """Clean up call state"""
        if call_id in self.active_calls:
            del self.active_calls[call_id]
        if call_id in self.conversation_contexts:
            del self.conversation_contexts[call_id]
        
        self.logger.info(f"Ended call {call_id}")
    
    async def shutdown(self):
        """Clean shutdown of pipeline components"""
        self.logger.info("Shutting down Live Call Pipeline")
        
        # Shutdown services
        await self.stt.shutdown()
        await self.tts.shutdown()
        await self.agent_manager.shutdown()
        
        self.logger.info("Live Call Pipeline shutdown complete")


class PipelineMetrics:
    """Metrics collection for pipeline performance"""
    
    def __init__(self):
        self.metrics = {
            'vad_latency': [],
            'stt_latency': [],
            'tts_latency': [],
            'total_latency': [],
            'vad_accuracy': [],
            'stt_accuracy': []
        }
    
    def record_latency(self, stage: str, latency_ms: float):
        """Record latency for a pipeline stage"""
        if stage in self.metrics:
            self.metrics[stage].append(latency_ms)
    
    def get_average_latency(self, stage: str) -> float:
        """Get average latency for a stage"""
        if stage in self.metrics and self.metrics[stage]:
            return sum(self.metrics[stage]) / len(self.metrics[stage])
        return 0.0
    
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary"""
        return {
            'vad_avg_latency': self.get_average_latency('vad_latency'),
            'stt_avg_latency': self.get_average_latency('stt_latency'),
            'tts_avg_latency': self.get_average_latency('tts_latency'),
            'total_avg_latency': self.get_average_latency('total_latency'),
            'total_calls_processed': len(self.metrics['total_latency'])
        }