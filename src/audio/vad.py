import webrtcvad
import numpy as np
from typing import AsyncGenerator, List, Tuple, Optional
from collections import deque
import asyncio

from ..core.config import settings, AudioConfig
from ..utils.logger import get_logger


class AudioSegment:
    """Represents a segment of audio with speech activity"""
    
    def __init__(self, audio_data: bytes, start_time: float, end_time: float, 
                 sample_rate: int = 16000, contains_speech: bool = False):
        self.audio_data = audio_data
        self.start_time = start_time
        self.end_time = end_time
        self.sample_rate = sample_rate
        self.contains_speech = contains_speech
        self.duration = end_time - start_time
        
    def __len__(self) -> int:
        """Return length of audio data in bytes"""
        return len(self.audio_data)
    
    def to_numpy(self) -> np.ndarray:
        """Convert audio bytes to numpy array (int16 to float32)"""
        try:
            # VAD processor works with int16 audio, convert to float32
            audio_array = np.frombuffer(self.audio_data, dtype=np.int16)
            # Convert int16 to float32 [-32768, 32767] -> [-1.0, 1.0]
            return audio_array.astype(np.float32) / 32768.0
        except Exception as e:
            # Fallback to empty array if conversion fails
            return np.array([], dtype=np.float32)


class VADProcessor:
    """Voice Activity Detection processor using WebRTC VAD"""
    
    def __init__(self, aggressiveness: int = 3, sample_rate: int = 16000, 
                 frame_duration: int = 30):
        """
        Initialize VAD processor
        
        Args:
            aggressiveness: VAD aggressiveness mode (0-3)
            sample_rate: Audio sample rate in Hz
            frame_duration: Frame duration in milliseconds
        """
        self.logger = get_logger(__name__)
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.frame_size = int(sample_rate * frame_duration / 1000)
        
        # Speech detection state
        self.speech_buffer = deque(maxlen=100)  # Store recent speech decisions
        self.consecutive_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.is_speaking = False
        
        # Configuration
        self.speech_threshold = 3  # Minimum consecutive speech frames to trigger
        self.silence_threshold = 10  # Minimum consecutive silence frames to end
        
        self.logger.info(f"VAD Processor initialized: aggressiveness={aggressiveness}, "
                        f"sample_rate={sample_rate}, frame_duration={frame_duration}ms")
    
    def detect_speech(self, audio_frame: bytes) -> bool:
        """
        Detect speech in a single audio frame
        
        Args:
            audio_frame: Raw audio bytes (must be 16kHz, 16-bit mono)
            
        Returns:
            True if speech is detected, False otherwise
        """
        try:
            # Validate frame size and handle mismatches
            expected_size = self.frame_size * 2  # 16-bit = 2 bytes per sample
            actual_size = len(audio_frame)
            
            if actual_size != expected_size:
                # Handle frame size mismatch by resampling or truncating
                processed_frame = self._handle_frame_size_mismatch(audio_frame, expected_size)
                if processed_frame is None:
                    self.logger.debug(f"Audio frame size mismatch: expected {expected_size}, "
                                    f"got {actual_size} - frame skipped")
                    return False
                audio_frame = processed_frame
            
            # Detect speech using WebRTC VAD
            speech_detected = self.vad.is_speech(audio_frame, self.sample_rate)
            
            # Update speech state
            self._update_speech_state(speech_detected)
            
            return speech_detected
            
        except Exception as e:
            self.logger.error(f"Error in speech detection: {e}")
            return False
    
    def _handle_frame_size_mismatch(self, audio_frame: bytes, expected_size: int) -> Optional[bytes]:
        """
        Handle frame size mismatch by resampling or truncating
        
        Args:
            audio_frame: Original audio frame bytes
            expected_size: Expected frame size in bytes
            
        Returns:
            Processed audio frame or None if unable to process
        """
        actual_size = len(audio_frame)
        
        if actual_size == expected_size:
            return audio_frame
            
        # Calculate sample counts (16-bit audio = 2 bytes per sample)
        expected_samples = expected_size // 2
        actual_samples = actual_size // 2
        
        self.logger.debug(f"Frame size mismatch: {actual_samples} samples received, "
                         f"{expected_samples} samples expected")
        
        # Convert to numpy array for processing
        try:
            # Convert bytes to int16 array
            audio_array = np.frombuffer(audio_frame, dtype=np.int16)
            
            if actual_samples > expected_samples:
                # Truncate if frame is too large
                processed_array = audio_array[:expected_samples]
                self.logger.debug(f"Truncated frame from {actual_samples} to {expected_samples} samples")
            else:
                # Pad with zeros if frame is too small
                padding = np.zeros(expected_samples - actual_samples, dtype=np.int16)
                processed_array = np.concatenate([audio_array, padding])
                self.logger.debug(f"Padded frame from {actual_samples} to {expected_samples} samples")
            
            # Convert back to bytes
            return processed_array.tobytes()
            
        except Exception as e:
            self.logger.error(f"Error processing frame size mismatch: {e}")
            return None
    
    def _update_speech_state(self, speech_detected: bool):
        """Update internal speech state tracking"""
        if speech_detected:
            self.consecutive_speech_frames += 1
            self.consecutive_silence_frames = 0
        else:
            self.consecutive_silence_frames += 1
            self.consecutive_speech_frames = 0
        
        # Update speaking state with hysteresis
        if not self.is_speaking and self.consecutive_speech_frames >= self.speech_threshold:
            self.is_speaking = True
            self.logger.debug("Speech started")
        elif self.is_speaking and self.consecutive_silence_frames >= self.silence_threshold:
            self.is_speaking = False
            self.logger.debug("Speech ended")
    
    def extract_speech_segments(self, audio_stream: bytes, 
                              timestamp: float = 0.0) -> List[AudioSegment]:
        """
        Extract continuous speech segments from audio stream
        
        Args:
            audio_stream: Continuous audio bytes
            timestamp: Starting timestamp for the stream
            
        Returns:
            List of AudioSegment objects containing speech
        """
        segments = []
        current_segment = bytearray()
        segment_start = None
        in_speech = False
        
        # Process audio in frames
        frame_size = self.frame_size * 2  # 16-bit audio
        num_frames = len(audio_stream) // frame_size
        
        for i in range(num_frames):
            frame_start = i * frame_size
            frame_end = frame_start + frame_size
            frame = audio_stream[frame_start:frame_end]
            
            frame_time = timestamp + (i * self.frame_duration / 1000.0)
            speech_detected = self.detect_speech(frame)
            
            if speech_detected and not in_speech:
                # Start of speech segment
                in_speech = True
                segment_start = frame_time
                current_segment.extend(frame)
            elif speech_detected and in_speech:
                # Continue speech segment
                current_segment.extend(frame)
            elif not speech_detected and in_speech:
                # End of speech segment
                in_speech = False
                if segment_start is not None:
                    segment = AudioSegment(
                        bytes(current_segment),
                        segment_start,
                        frame_time,
                        self.sample_rate,
                        contains_speech=True
                    )
                    segments.append(segment)
                
                current_segment = bytearray()
                segment_start = None
        
        # Handle final segment if still in speech
        if in_speech and segment_start is not None:
            segment = AudioSegment(
                bytes(current_segment),
                segment_start,
                timestamp + (num_frames * self.frame_duration / 1000.0),
                self.sample_rate,
                contains_speech=True
            )
            segments.append(segment)
        
        return segments
    
    async def process_streaming_audio(self, audio_generator: AsyncGenerator[bytes, None], 
                                    sample_rate: int = 16000) -> AsyncGenerator[AudioSegment, None]:
        """
        Process streaming audio and yield speech segments
        
        Args:
            audio_generator: Async generator yielding audio chunks
            sample_rate: Audio sample rate
            
        Yields:
            AudioSegment objects containing detected speech
        """
        buffer = bytearray()
        current_segment = bytearray()
        segment_start_time = None
        in_speech = False
        total_time = 0.0
        
        async for audio_chunk in audio_generator:
            # Add chunk to buffer
            buffer.extend(audio_chunk)
            
            # Process complete frames from buffer
            frame_size = self.frame_size * 2  # 16-bit audio
            while len(buffer) >= frame_size:
                frame = buffer[:frame_size]
                buffer = buffer[frame_size:]
                
                frame_time = total_time
                total_time += self.frame_duration / 1000.0
                
                speech_detected = self.detect_speech(bytes(frame))
                
                if speech_detected and not in_speech:
                    # Start of speech segment
                    in_speech = True
                    segment_start_time = frame_time
                    current_segment.extend(frame)
                elif speech_detected and in_speech:
                    # Continue speech segment
                    current_segment.extend(frame)
                elif not speech_detected and in_speech:
                    # End of speech segment
                    in_speech = False
                    if segment_start_time is not None:
                        segment = AudioSegment(
                            bytes(current_segment),
                            segment_start_time,
                            frame_time,
                            sample_rate,
                            contains_speech=True
                        )
                        yield segment
                    
                    current_segment = bytearray()
                    segment_start_time = None
            
        # Yield final segment if speech was ongoing
        if in_speech and segment_start_time is not None:
            segment = AudioSegment(
                bytes(current_segment),
                segment_start_time,
                total_time,
                sample_rate,
                contains_speech=True
            )
            yield segment
    
    def get_speech_state(self) -> dict:
        """Get current speech detection state"""
        return {
            'is_speaking': self.is_speaking,
            'consecutive_speech_frames': self.consecutive_speech_frames,
            'consecutive_silence_frames': self.consecutive_silence_frames,
            'speech_threshold': self.speech_threshold,
            'silence_threshold': self.silence_threshold
        }
    
    def reset_state(self):
        """Reset VAD state for new audio stream"""
        self.speech_buffer.clear()
        self.consecutive_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.is_speaking = False
        self.logger.debug("VAD state reset")


class VADMetrics:
    """Metrics collection for VAD performance"""
    
    def __init__(self):
        self.total_frames = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.false_positives = 0
        self.false_negatives = 0
        self.detection_times = []
        
    def record_detection(self, is_speech: bool, ground_truth: Optional[bool] = None, 
                        processing_time: float = 0.0):
        """Record a speech detection event"""
        self.total_frames += 1
        
        if is_speech:
            self.speech_frames += 1
        else:
            self.silence_frames += 1
            
        if ground_truth is not None:
            if is_speech and not ground_truth:
                self.false_positives += 1
            elif not is_speech and ground_truth:
                self.false_negatives += 1
                
        if processing_time > 0:
            self.detection_times.append(processing_time)
    
    def get_accuracy(self) -> float:
        """Calculate detection accuracy"""
        if self.total_frames == 0:
            return 0.0
            
        correct = self.total_frames - self.false_positives - self.false_negatives
        return correct / self.total_frames
    
    def get_false_positive_rate(self) -> float:
        """Calculate false positive rate"""
        if self.total_frames == 0:
            return 0.0
            
        return self.false_positives / self.total_frames
    
    def get_average_processing_time(self) -> float:
        """Calculate average processing time per frame"""
        if not self.detection_times:
            return 0.0
            
        return sum(self.detection_times) / len(self.detection_times)
    
    def get_summary(self) -> dict:
        """Get comprehensive metrics summary"""
        return {
            'total_frames': self.total_frames,
            'speech_frames': self.speech_frames,
            'silence_frames': self.silence_frames,
            'speech_ratio': self.speech_frames / max(self.total_frames, 1),
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives,
            'accuracy': self.get_accuracy(),
            'false_positive_rate': self.get_false_positive_rate(),
            'avg_processing_time_ms': self.get_average_processing_time() * 1000
        }