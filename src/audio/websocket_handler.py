import asyncio
import json
import base64
from typing import Dict, Optional, Set
import redis.asyncio as redis
from datetime import datetime
from fastapi import WebSocket, WebSocketDisconnect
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


class WebSocketAudioManager:
    """FastAPI WebSocket manager for real-time audio streaming with Redis pub-sub"""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.logger = get_logger(__name__)
        self.redis_url = redis_url or settings.redis_url
        
        # Redis clients
        self.redis_pub = None
        self.redis_sub = None
        
        # Connection management
        self.active_connections: Dict[str, WebSocket] = {}
        self.connection_states: Dict[str, Dict] = {}
        self.audio_buffers: Dict[str, AudioBuffer] = {}
        
        self.logger.info("WebSocketAudioManager initialized")
    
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
    
    async def connect(self, websocket: WebSocket, client_id: str):
        """Handle new WebSocket connection"""
        await websocket.accept()
        
        try:
            # Initialize connection state
            self.active_connections[client_id] = websocket
            self.connection_states[client_id] = {
                'client_id': client_id,
                'connected_at': datetime.now(),
                'call_id': None,
                'agent_id': None,
                'language': settings.default_agent_language,
                'status': 'connected'
            }
            
            # Initialize audio buffer
            self.audio_buffers[client_id] = AudioBuffer()
            
            await self._send_message(client_id, {
                'type': 'connection_ack',
                'status': 'connected',
                'client_id': client_id,
                'timestamp': datetime.now().isoformat()
            })
            
            self.logger.info(f"Client connected: {client_id}")
            
        except Exception as e:
            self.logger.error(f"Error handling connection for {client_id}: {e}")
            await self._send_error(client_id, 'Connection failed', 'CONNECTION_ERROR')
    
    async def disconnect(self, client_id: str):
        """Handle client disconnection"""
        try:
            if client_id in self.connection_states:
                connection_info = self.connection_states[client_id]
                
                # Clean up call if active
                if connection_info['call_id']:
                    await self._cleanup_call(client_id, connection_info['call_id'])
                
                # Remove from active connections
                if client_id in self.active_connections:
                    del self.active_connections[client_id]
                del self.connection_states[client_id]
                
                # Clean up audio buffer
                if client_id in self.audio_buffers:
                    await self.audio_buffers[client_id].clear()
                    del self.audio_buffers[client_id]
                
                self.logger.info(f"Client disconnected: {client_id}")
                
        except Exception as e:
            self.logger.error(f"Error handling disconnection for {client_id}: {e}")
    
    async def handle_message(self, client_id: str, message: dict):
        """Handle incoming WebSocket message"""
        try:
            message_type = message.get('type')
            
            if message_type == 'audio_stream':
                await self._handle_audio_stream(client_id, message)
            elif message_type == 'start_call':
                await self._handle_start_call(client_id, message)
            elif message_type == 'end_call':
                await self._handle_end_call(client_id, message)
            elif message_type == 'agent_selection':
                await self._handle_agent_selection(client_id, message)
            else:
                await self._send_error(client_id, f'Unknown message type: {message_type}', 'UNKNOWN_MESSAGE_TYPE')
                
        except Exception as e:
            self.logger.error(f"Error handling message for {client_id}: {e}")
            await self._send_error(client_id, 'Message processing error', 'MESSAGE_ERROR')
    
    async def _handle_audio_stream(self, client_id: str, message: dict):
        """Handle incoming audio stream"""
        if client_id not in self.connection_states:
            await self._send_error(client_id, 'Not connected', 'NOT_CONNECTED')
            return
        
        # Validate data format
        if 'audio' not in message or 'timestamp' not in message:
            await self._send_error(client_id, 'Invalid audio data format', 'INVALID_FORMAT')
            return
        
        # Decode base64 audio data
        audio_data = base64.b64decode(message['audio'])
        timestamp = message['timestamp']
        
        # Add to buffer
        await self.audio_buffers[client_id].add_chunk(audio_data, timestamp)
        
        # Publish to Redis for processing
        call_id = self.connection_states[client_id].get('call_id')
        if call_id:
            await self._publish_audio_to_redis(call_id, audio_data, timestamp, client_id)
        
        # Acknowledge receipt
        await self._send_message(client_id, {
            'type': 'audio_ack',
            'timestamp': timestamp,
            'chunk_size': len(audio_data),
            'received_at': datetime.now().isoformat()
        })
    
    async def _handle_start_call(self, client_id: str, message: dict):
        """Handle call initiation"""
        if client_id not in self.connection_states:
            await self._send_error(client_id, 'Not connected', 'NOT_CONNECTED')
            return
        
        # Validate call data
        agent_id = message.get('agent_id')
        language = message.get('language', settings.default_agent_language)
        
        if not agent_id:
            await self._send_error(client_id, 'Agent ID required', 'MISSING_AGENT')
            return
        
        # Generate unique call ID
        call_id = f"call-{client_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Update connection state
        self.connection_states[client_id].update({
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
            'client_id': client_id,
            'agent_id': agent_id,
            'language': language,
            'timestamp': datetime.now().isoformat()
        }))
        
        await self._send_message(client_id, {
            'type': 'call_started',
            'call_id': call_id,
            'agent_id': agent_id,
            'language': language,
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.info(f"Call started: {call_id} with agent {agent_id}")
    
    async def _handle_end_call(self, client_id: str, message: dict):
        """Handle call termination"""
        if client_id not in self.connection_states:
            return
        
        connection_info = self.connection_states[client_id]
        call_id = connection_info.get('call_id')
        
        if not call_id:
            await self._send_error(client_id, 'No active call', 'NO_ACTIVE_CALL')
            return
        
        # Publish call end event
        await self.redis_pub.publish('call_events', json.dumps({
            'type': 'call_ended',
            'call_id': call_id,
            'client_id': client_id,
            'reason': message.get('reason', 'user_ended'),
            'timestamp': datetime.now().isoformat()
        }))
        
        # Clean up call
        await self._cleanup_call(client_id, call_id)
        
        await self._send_message(client_id, {
            'type': 'call_ended',
            'call_id': call_id,
            'reason': message.get('reason', 'user_ended'),
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.info(f"Call ended: {call_id}")
    
    async def _handle_agent_selection(self, client_id: str, message: dict):
        """Handle agent selection/changes during call"""
        if client_id not in self.connection_states:
            await self._send_error(client_id, 'Not connected', 'NOT_CONNECTED')
            return
        
        connection_info = self.connection_states[client_id]
        call_id = connection_info.get('call_id')
        new_agent_id = message.get('agent_id')
        language = message.get('language', connection_info.get('language'))
        
        if not call_id or not new_agent_id:
            await self._send_error(client_id, 'Call ID and agent ID required', 'MISSING_PARAMS')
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
            'client_id': client_id,
            'old_agent_id': old_agent_id,
            'new_agent_id': new_agent_id,
            'language': language,
            'timestamp': datetime.now().isoformat()
        }))
        
        await self._send_message(client_id, {
            'type': 'agent_changed',
            'call_id': call_id,
            'old_agent_id': old_agent_id,
            'new_agent_id': new_agent_id,
            'language': language,
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.info(f"Agent changed for {call_id}: {old_agent_id} -> {new_agent_id}")
    
    async def _publish_audio_to_redis(self, call_id: str, audio_data: bytes, timestamp: float, client_id: str):
        """Publish audio data to Redis for processing"""
        try:
            # Get agent ID from connection state
            connection_info = self.connection_states.get(client_id, {})
            agent_id = connection_info.get('agent_id', 'default-agent')
            
            message = {
                'call_id': call_id,
                'audio_data': base64.b64encode(audio_data).decode('utf-8'),
                'timestamp': timestamp,
                'client_id': client_id,
                'agent_id': agent_id,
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
            client_id = response_data.get('client_id')
            
            if not call_id or not audio_data or not client_id:
                self.logger.warning("Invalid audio response format")
                return
            
            if client_id not in self.active_connections:
                self.logger.warning(f"Received audio for disconnected client: {client_id}")
                return
            
            # Send audio response to client
            await self._send_message(client_id, {
                'type': 'audio_response',
                'audio': base64.b64encode(audio_data).decode('utf-8'),
                'call_id': call_id,
                'timestamp': datetime.now().isoformat()
            })
            
            self.logger.debug(f"Sent audio response to {client_id} for call {call_id}")
            
        except Exception as e:
            self.logger.error(f"Error handling audio response: {e}")
    
    async def _cleanup_call(self, client_id: str, call_id: str):
        """Clean up call resources"""
        try:
            # Clear audio buffer
            if client_id in self.audio_buffers:
                await self.audio_buffers[client_id].clear()
            
            # Update connection state
            if client_id in self.connection_states:
                self.connection_states[client_id].update({
                    'call_id': None,
                    'agent_id': None,
                    'status': 'connected'
                })
            
            # Unsubscribe from Redis channels
            if self.redis_pub:
                await self.redis_pub.publish('call_cleanup', json.dumps({
                    'call_id': call_id,
                    'client_id': client_id,
                    'timestamp': datetime.now().isoformat()
                }))
            
        except Exception as e:
            self.logger.error(f"Error cleaning up call {call_id}: {e}")
    
    async def _send_message(self, client_id: str, message: dict):
        """Send message to WebSocket client"""
        try:
            if client_id in self.active_connections:
                await self.active_connections[client_id].send_json(message)
        except Exception as e:
            self.logger.error(f"Error sending message to {client_id}: {e}")
    
    async def _send_error(self, client_id: str, message: str, code: str):
        """Send error message to WebSocket client"""
        await self._send_message(client_id, {
            'type': 'error',
            'message': message,
            'code': code
        })
    
    async def get_connection_stats(self) -> Dict:
        """Get connection statistics"""
        active_calls = sum(1 for conn in self.connection_states.values() if conn.get('call_id'))
        total_connections = len(self.connection_states)
        
        return {
            'total_connections': total_connections,
            'active_calls': active_calls,
            'idle_connections': total_connections - active_calls,
            'audio_buffers': len(self.audio_buffers),
            'timestamp': datetime.now().isoformat()
        }
    
    async def shutdown(self):
        """Clean shutdown of WebSocket handler"""
        self.logger.info("Shutting down WebSocketAudioManager")
        
        # Close Redis connections
        if self.redis_pub:
            await self.redis_pub.close()
        if self.redis_sub:
            await self.redis_sub.close()
        
        # Clear connection state
        self.active_connections.clear()
        self.connection_states.clear()
        self.audio_buffers.clear()


# Create WebSocket endpoint handler
websocket_manager = WebSocketAudioManager()


async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """FastAPI WebSocket endpoint handler"""
    await websocket_manager.connect(websocket, client_id)
    
    try:
        while True:
            data = await websocket.receive_json()
            await websocket_manager.handle_message(client_id, data)
    except WebSocketDisconnect:
        await websocket_manager.disconnect(client_id)
    except Exception as e:
        websocket_manager.logger.error(f"WebSocket error for {client_id}: {e}")
        await websocket_manager.disconnect(client_id)