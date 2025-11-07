import socketio
import asyncio
import json
import base64
from typing import Dict, Optional, Set
import redis.asyncio as redis
from datetime import datetime

from ..core.config import settings
from ..utils.logger import get_logger


class AudioBuffer:
    """Buffer for managing audio chunks with timestamp tracking"""
    
    def __init__(self, max_size: int = 1024):
        self.buffer = []
        self.max_size = max_size
        self.lock = asyncio.Lock()
        self.start_time = None
        self.last_chunk_time = None
        
    async def add_chunk(self, chunk: bytes, timestamp: float):
        """Add an audio chunk to the buffer"""
        async with self.lock:
            if self.start_time is None:
                self.start_time = timestamp
            
            self.buffer.append({
                'data': chunk,
                'timestamp': timestamp,
                'size': len(chunk)
            })
            self.last_chunk_time = timestamp
            
            # Maintain buffer size
            if len(self.buffer) > self.max_size:
                self.buffer.pop(0)
    
    async def get_chunks_since(self, timestamp: float) -> list:
        """Get all chunks since a specific timestamp"""
        async with self.lock:
            return [chunk for chunk in self.buffer if chunk['timestamp'] >= timestamp]
    
    async def clear(self):
        """Clear the buffer"""
        async with self.lock:
            self.buffer.clear()
            self.start_time = None
            self.last_chunk_time = None
    
    async def get_total_duration(self) -> float:
        """Get total duration of buffered audio"""
        if self.start_time is None or self.last_chunk_time is None:
            return 0.0
        return self.last_chunk_time - self.start_time


class SocketAudioHandler:
    """Socket.IO handler for real-time audio streaming with Redis pub-sub"""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.logger = get_logger(__name__)
        self.redis_url = redis_url or settings.redis_url
        
        # Socket.IO server
        self.sio = socketio.AsyncServer(
            async_mode='asgi',
            cors_allowed_origins=settings.cors_origins,
            logger=True,
            engineio_logger=True
        )
        
        # Redis clients
        self.redis_pub = None
        self.redis_sub = None
        
        # Connection management
        self.active_connections: Dict[str, Dict] = {}
        self.audio_buffers: Dict[str, AudioBuffer] = {}
        
        # Setup event handlers
        self._setup_handlers()
        
        self.logger.info("SocketAudioHandler initialized")
    
    def _setup_handlers(self):
        """Setup Socket.IO event handlers"""
        
        @self.sio.event
        async def connect(sid, environ):
            await self.handle_connection(sid, environ)
        
        @self.sio.event
        async def disconnect(sid):
            await self.handle_disconnection(sid)
        
        @self.sio.event
        async def audio_stream(sid, data):
            await self.handle_audio_stream(sid, data)
        
        @self.sio.event
        async def start_call(sid, data):
            await self.handle_start_call(sid, data)
        
        @self.sio.event
        async def end_call(sid, data):
            await self.handle_end_call(sid, data)
        
        @self.sio.event
        async def agent_selection(sid, data):
            await self.handle_agent_selection(sid, data)
    
    async def initialize(self):
        """Initialize Redis connections"""
        try:
            self.redis_pub = redis.from_url(self.redis_url)
            self.redis_sub = redis.from_url(self.redis_url)
            
            # Test connections
            await self.redis_pub.ping()
            await self.redis_sub.ping()
            
            self.logger.info("Redis connections established")
            
            # Start listening for Redis messages
            asyncio.create_task(self._listen_for_responses())
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Redis connections: {e}")
            raise
    
    async def handle_connection(self, sid: str, environ: dict):
        """Handle new Socket.IO connection"""
        try:
            # Extract connection info
            client_ip = environ.get('REMOTE_ADDR', 'unknown')
            user_agent = environ.get('HTTP_USER_AGENT', 'unknown')
            
            # Initialize connection state
            self.active_connections[sid] = {
                'ip': client_ip,
                'user_agent': user_agent,
                'connected_at': datetime.now(),
                'call_id': None,
                'agent_id': None,
                'language': settings.default_agent_language,
                'status': 'connected'
            }
            
            # Initialize audio buffer
            self.audio_buffers[sid] = AudioBuffer()
            
            await self.sio.emit('connection_ack', {
                'status': 'connected',
                'sid': sid,
                'timestamp': datetime.now().isoformat()
            }, room=sid)
            
            self.logger.info(f"Client connected: {sid} from {client_ip}")
            
        except Exception as e:
            self.logger.error(f"Error handling connection for {sid}: {e}")
            await self.sio.emit('error', {
                'message': 'Connection failed',
                'code': 'CONNECTION_ERROR'
            }, room=sid)
    
    async def handle_disconnection(self, sid: str):
        """Handle client disconnection"""
        try:
            if sid in self.active_connections:
                connection_info = self.active_connections[sid]
                
                # Clean up call if active
                if connection_info['call_id']:
                    await self._cleanup_call(sid, connection_info['call_id'])
                
                # Remove from active connections
                del self.active_connections[sid]
                
                # Clean up audio buffer
                if sid in self.audio_buffers:
                    await self.audio_buffers[sid].clear()
                    del self.audio_buffers[sid]
                
                self.logger.info(f"Client disconnected: {sid}")
                
        except Exception as e:
            self.logger.error(f"Error handling disconnection for {sid}: {e}")
    
    async def handle_audio_stream(self, sid: str, data: dict):
        """Handle incoming audio stream"""
        try:
            if sid not in self.active_connections:
                await self.sio.emit('error', {
                    'message': 'Not connected',
                    'code': 'NOT_CONNECTED'
                }, room=sid)
                return
            
            # Validate data format
            if 'audio' not in data or 'timestamp' not in data:
                await self.sio.emit('error', {
                    'message': 'Invalid audio data format',
                    'code': 'INVALID_FORMAT'
                }, room=sid)
                return
            
            # Decode base64 audio data
            audio_data = base64.b64decode(data['audio'])
            timestamp = data['timestamp']
            
            # Add to buffer
            await self.audio_buffers[sid].add_chunk(audio_data, timestamp)
            
            # Publish to Redis for processing
            call_id = self.active_connections[sid].get('call_id')
            if call_id:
                await self._publish_audio_to_redis(call_id, audio_data, timestamp, sid)
            
            # Acknowledge receipt
            await self.sio.emit('audio_ack', {
                'timestamp': timestamp,
                'chunk_size': len(audio_data),
                'received_at': datetime.now().isoformat()
            }, room=sid)
            
        except Exception as e:
            self.logger.error(f"Error handling audio stream for {sid}: {e}")
            await self.sio.emit('error', {
                'message': 'Audio processing error',
                'code': 'AUDIO_ERROR'
            }, room=sid)
    
    async def handle_start_call(self, sid: str, data: dict):
        """Handle call initiation"""
        try:
            if sid not in self.active_connections:
                await self.sio.emit('error', {
                    'message': 'Not connected',
                    'code': 'NOT_CONNECTED'
                }, room=sid)
                return
            
            # Validate call data
            agent_id = data.get('agent_id')
            language = data.get('language', settings.default_agent_language)
            
            if not agent_id:
                await self.sio.emit('error', {
                    'message': 'Agent ID required',
                    'code': 'MISSING_AGENT'
                }, room=sid)
                return
            
            # Generate unique call ID
            call_id = f"call-{sid}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
            
            # Update connection state
            self.active_connections[sid].update({
                'call_id': call_id,
                'agent_id': agent_id,
                'language': language,
                'call_started': datetime.now(),
                'status': 'in_call'
            })
            
            # Publish call start event
            await self.redis_pub.publish('call_events', json.dumps({
                'type': 'call_started',
                'call_id': call_id,
                'sid': sid,
                'agent_id': agent_id,
                'language': language,
                'timestamp': datetime.now().isoformat()
            }))
            
            await self.sio.emit('call_started', {
                'call_id': call_id,
                'agent_id': agent_id,
                'language': language,
                'timestamp': datetime.now().isoformat()
            }, room=sid)
            
            self.logger.info(f"Call started: {call_id} with agent {agent_id}")
            
        except Exception as e:
            self.logger.error(f"Error starting call for {sid}: {e}")
            await self.sio.emit('error', {
                'message': 'Call start failed',
                'code': 'CALL_START_ERROR'
            }, room=sid)
    
    async def handle_end_call(self, sid: str, data: dict):
        """Handle call termination"""
        try:
            if sid not in self.active_connections:
                return
            
            connection_info = self.active_connections[sid]
            call_id = connection_info.get('call_id')
            
            if not call_id:
                await self.sio.emit('error', {
                    'message': 'No active call',
                    'code': 'NO_ACTIVE_CALL'
                }, room=sid)
                return
            
            # Publish call end event
            await self.redis_pub.publish('call_events', json.dumps({
                'type': 'call_ended',
                'call_id': call_id,
                'sid': sid,
                'reason': data.get('reason', 'user_ended'),
                'timestamp': datetime.now().isoformat()
            }))
            
            # Clean up call
            await self._cleanup_call(sid, call_id)
            
            await self.sio.emit('call_ended', {
                'call_id': call_id,
                'reason': data.get('reason', 'user_ended'),
                'timestamp': datetime.now().isoformat()
            }, room=sid)
            
            self.logger.info(f"Call ended: {call_id}")
            
        except Exception as e:
            self.logger.error(f"Error ending call for {sid}: {e}")
            await self.sio.emit('error', {
                'message': 'Call end failed',
                'code': 'CALL_END_ERROR'
            }, room=sid)
    
    async def handle_agent_selection(self, sid: str, data: dict):
        """Handle agent selection/changes during call"""
        try:
            if sid not in self.active_connections:
                await self.sio.emit('error', {
                    'message': 'Not connected',
                    'code': 'NOT_CONNECTED'
                }, room=sid)
                return
            
            connection_info = self.active_connections[sid]
            call_id = connection_info.get('call_id')
            new_agent_id = data.get('agent_id')
            language = data.get('language', connection_info.get('language'))
            
            if not call_id or not new_agent_id:
                await self.sio.emit('error', {
                    'message': 'Call ID and agent ID required',
                    'code': 'MISSING_PARAMS'
                }, room=sid)
                return
            
            # Update connection state
            old_agent_id = connection_info.get('agent_id')
            connection_info.update({
                'agent_id': new_agent_id,
                'language': language
            })
            
            # Publish agent change event
            await self.redis_pub.publish('call_events', json.dumps({
                'type': 'agent_changed',
                'call_id': call_id,
                'sid': sid,
                'old_agent_id': old_agent_id,
                'new_agent_id': new_agent_id,
                'language': language,
                'timestamp': datetime.now().isoformat()
            }))
            
            await self.sio.emit('agent_changed', {
                'call_id': call_id,
                'old_agent_id': old_agent_id,
                'new_agent_id': new_agent_id,
                'language': language,
                'timestamp': datetime.now().isoformat()
            }, room=sid)
            
            self.logger.info(f"Agent changed for {call_id}: {old_agent_id} -> {new_agent_id}")
            
        except Exception as e:
            self.logger.error(f"Error changing agent for {sid}: {e}")
            await self.sio.emit('error', {
                'message': 'Agent change failed',
                'code': 'AGENT_CHANGE_ERROR'
            }, room=sid)
    
    async def _publish_audio_to_redis(self, call_id: str, audio_data: bytes, timestamp: float, sid: str):
        """Publish audio data to Redis for processing"""
        try:
            message = {
                'call_id': call_id,
                'audio_data': base64.b64encode(audio_data).decode('utf-8'),
                'timestamp': timestamp,
                'sid': sid,
                'processed_at': datetime.now().isoformat()
            }
            
            await self.redis_pub.publish(f'audio_input:{call_id}', json.dumps(message))
            
        except Exception as e:
            self.logger.error(f"Error publishing audio to Redis for call {call_id}: {e}")
    
    async def _listen_for_responses(self):
        """Listen for processed audio responses from Redis"""
        try:
            pubsub = self.redis_sub.pubsub()
            await pubsub.subscribe('audio_output')
            
            async for message in pubsub.listen():
                if message['type'] == 'message':
                    try:
                        response_data = json.loads(message['data'])
                        await self._handle_audio_response(response_data)
                    except json.JSONDecodeError as e:
                        self.logger.error(f"Invalid JSON in Redis message: {e}")
                    except Exception as e:
                        self.logger.error(f"Error processing Redis message: {e}")
                        
        except Exception as e:
            self.logger.error(f"Error in Redis response listener: {e}")
    
    async def _handle_audio_response(self, response_data: dict):
        """Handle audio response from processing pipeline"""
        try:
            call_id = response_data.get('call_id')
            audio_data = base64.b64decode(response_data.get('audio_data', ''))
            sid = response_data.get('sid')
            
            if not call_id or not audio_data or not sid:
                self.logger.warning("Invalid audio response format")
                return
            
            if sid not in self.active_connections:
                self.logger.warning(f"Received audio for disconnected client: {sid}")
                return
            
            # Send audio response to client
            await self.sio.emit('audio_response', {
                'audio': base64.b64encode(audio_data).decode('utf-8'),
                'call_id': call_id,
                'timestamp': datetime.now().isoformat()
            }, room=sid)
            
            self.logger.debug(f"Sent audio response to {sid} for call {call_id}")
            
        except Exception as e:
            self.logger.error(f"Error handling audio response: {e}")
    
    async def _cleanup_call(self, sid: str, call_id: str):
        """Clean up call resources"""
        try:
            # Clear audio buffer
            if sid in self.audio_buffers:
                await self.audio_buffers[sid].clear()
            
            # Update connection state
            if sid in self.active_connections:
                self.active_connections[sid].update({
                    'call_id': None,
                    'agent_id': None,
                    'status': 'connected'
                })
            
            # Unsubscribe from Redis channels
            if self.redis_pub:
                await self.redis_pub.publish('call_cleanup', json.dumps({
                    'call_id': call_id,
                    'sid': sid,
                    'timestamp': datetime.now().isoformat()
                }))
            
        except Exception as e:
            self.logger.error(f"Error cleaning up call {call_id}: {e}")
    
    async def get_connection_stats(self) -> Dict:
        """Get connection statistics"""
        active_calls = sum(1 for conn in self.active_connections.values() if conn.get('call_id'))
        total_connections = len(self.active_connections)
        
        return {
            'total_connections': total_connections,
            'active_calls': active_calls,
            'idle_connections': total_connections - active_calls,
            'audio_buffers': len(self.audio_buffers),
            'timestamp': datetime.now().isoformat()
        }
    
    async def shutdown(self):
        """Clean shutdown of Socket.IO handler"""
        self.logger.info("Shutting down SocketAudioHandler")
        
        # Close Redis connections
        if self.redis_pub:
            await self.redis_pub.close()
        if self.redis_sub:
            await self.redis_sub.close()
        
        # Clear connection state
        self.active_connections.clear()
        self.audio_buffers.clear()


# Create ASGI application for Socket.IO
def create_socket_app():
    """Create ASGI application for Socket.IO"""
    handler = SocketAudioHandler()
    return socketio.ASGIApp(handler.sio)