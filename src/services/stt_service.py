import whisper
import numpy as np
import asyncio
from typing import Dict, Optional, AsyncGenerator, List
import logging
from pathlib import Path

from ..core.config import settings
from ..utils.logger import get_logger


class WhisperSTTService:
    """Speech-to-Text service using OpenAI Whisper V3 Large"""
    
    def __init__(self, model_size: str = "large-v3", device: str = "cuda", sample_rate = 16000):
        """
        Initialize Whisper STT service
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large, large-v3)
            device: Device to run model on (auto, cpu, cuda)
        """
        self.logger = get_logger(__name__)
        self.model_size = model_size
        self.device = device
        self.model = None
        self.sample_rate = sample_rate
        
        # Supported languages from Whisper
        self.supported_languages = {
            "en": "english", "es": "spanish", "fr": "french", "de": "german",
            "it": "italian", "pt": "portuguese", "nl": "dutch", "ru": "russian",
            "ja": "japanese", "ko": "korean", "zh": "chinese", "ar": "arabic",
            "hi": "hindi", "tr": "turkish", "pl": "polish", "sv": "swedish",
            "no": "norwegian", "da": "danish", "fi": "finnish", "el": "greek",
            "he": "hebrew", "hu": "hungarian", "cs": "czech", "ro": "romanian",
            "sk": "slovak", "sl": "slovenian", "hr": "croatian", "bg": "bulgarian",
            "uk": "ukrainian", "vi": "vietnamese", "th": "thai", "id": "indonesian",
            "ms": "malay", "fil": "filipino", "sw": "swahili", "af": "afrikaans",
            "ca": "catalan", "eu": "basque", "gl": "galician", "cy": "welsh",
            "ga": "irish", "mt": "maltese", "sq": "albanian", "sr": "serbian",
            "mk": "macedonian", "bs": "bosnian", "lt": "lithuanian", "lv": "latvian",
            "et": "estonian", "is": "icelandic", "fo": "faroese", "kl": "greenlandic"
        }
        
        self.logger.info(f"Initializing Whisper STT service with model: {model_size}")
    
    async def initialize(self):
        """Initialize the Whisper model"""
        try:
            self.logger.info("Loading Whisper model...")
            
            # Load Whisper model (this might take some time)
            self.model = whisper.load_model(
                self.model_size, 
                device=self.device,
                download_root="./models/whisper"
            )
            
            self.logger.info(f"Whisper model {self.model_size} loaded successfully")
            self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            
        except Exception as e:
            self.logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    async def transcribe_audio(self, audio_data: bytes, language: Optional[str] = None) -> Dict:
        """
        Transcribe audio using Whisper V3 Large locally
        
        Args:
            audio_data: Audio bytes (16kHz, float32)
            language: Optional language code for forced transcription
            
        Returns:
            Dictionary with transcription results
        """
        if self.model is None:
            raise RuntimeError("Whisper model not initialized. Call initialize() first.")
        
        try:
            # Convert bytes to numpy array and handle format conversion
            audio_array = self._convert_audio_format(audio_data)
            
            # Check if audio is empty or contains invalid values
            if len(audio_array) == 0 or np.any(np.isnan(audio_array)):
                self.logger.warning("Empty audio or NaN values detected")
                return {
                    "text": "",
                    "language": language or "en",
                    "confidence": 0.0,
                    "segments": [],
                    "duration": 0,
                    "words": []
                }
            
            # Validate audio data before processing
            validation_result = await self.validate_audio_format(audio_data)
            if not validation_result["valid"]:
                self.logger.warning(f"Invalid audio format: {validation_result.get('error', 'Unknown error')}")
                return {
                    "text": "",
                    "language": language or "en",
                    "confidence": 0.0,
                    "segments": [],
                    "duration": 0,
                    "words": [],
                    "error": validation_result.get("error", "Invalid audio format")
                }
            
            # Ensure audio is at correct sample rate (16kHz) and normalized
            if len(audio_array) > 0:
                # Normalize audio to Whisper's expected range [-1, 1]
                max_val = np.max(np.abs(audio_array))
                if max_val > 0:
                    audio_array = audio_array / max_val
                else:
                    self.logger.warning("Audio contains only silence")
                    return {
                        "text": "",
                        "language": language or "en",
                        "confidence": 0.0,
                        "segments": [],
                        "duration": 0,
                        "words": []
                    }
            
            # Transcribe using Whisper (run in thread pool to avoid blocking)
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_array,
                    language=language,
                    task="transcribe",
                    temperature=0.2,
                    word_timestamps=True,
                    condition_on_previous_text=False,  # Important for real-time processing
                    no_speech_threshold=0.6,  # Lower threshold for better real-time detection
                    logprob_threshold=None,
                    compression_ratio_threshold=2.4
                )
            )
            
            return self._format_transcription_result(result, language)
            
        except Exception as e:
            self.logger.error(f"Error transcribing audio: {e}")
            return {
                "text": "", 
                "language": language or "en", 
                "confidence": 0.0,
                "segments": [],
                "duration": 0,
                "words": [],
                "error": str(e)
            }
    
    def _format_transcription_result(self, result: Dict, requested_language: Optional[str]) -> Dict:
        """Format Whisper transcription result"""
        detected_language = result.get("language", requested_language or "en")
        
        # Calculate confidence from segments
        confidence = self._calculate_confidence(result)
        
        # Extract word-level information
        words = self._extract_words(result)
        
        return {
            "text": result["text"].strip(),
            "language": detected_language,
            "confidence": confidence,
            "segments": result.get("segments", []),
            "duration": result.get("duration", 0),
            "words": words,
            "language_probability": result.get("language_probability", 1.0)
        }
    
    def _calculate_confidence(self, result: Dict) -> float:
        """Calculate average confidence from segments"""
        segments = result.get("segments", [])
        if not segments:
            return 0.85  # Default confidence for Whisper
            
        confidences = []
        for seg in segments:
            if "confidence" in seg:
                confidences.append(seg["confidence"])
            else:
                # Whisper doesn't provide confidence, estimate from word probabilities
                words = seg.get("words", [])
                if words:
                    avg_prob = sum(w.get("probability", 0.8) for w in words) / len(words)
                    confidences.append(avg_prob)
                else:
                    confidences.append(0.85)
                    
        return sum(confidences) / len(confidences) if confidences else 0.85
    
    def _extract_words(self, result: Dict) -> List[Dict]:
        """Extract word-level timestamps and confidence"""
        words = []
        for segment in result.get("segments", []):
            for word in segment.get("words", []):
                words.append({
                    "word": word["word"].strip(),
                    "start": word.get("start", 0),
                    "end": word.get("end", 0),
                    "confidence": word.get("probability", 0.85)
                })
        return words
    
    async def transcribe_streaming(self, audio_stream: AsyncGenerator[bytes, None], 
                                 language: Optional[str] = None) -> AsyncGenerator[Dict, None]:
        """
        Streaming transcription for real-time processing
        
        Args:
            audio_stream: Async generator yielding audio chunks
            language: Optional language code
            
        Yields:
            Partial transcription results
        """
        buffer = bytearray()
        chunk_samples = self.sample_rate * 2  # 2 seconds of audio
        overlap_samples = self.sample_rate * 0.5  # 0.5 second overlap
        
        async for audio_chunk in audio_stream:
            buffer.extend(audio_chunk)
            
            # Process when we have enough audio with overlap
            if len(buffer) >= chunk_samples * 4:  # 4 bytes per float32 sample
                # Extract chunk for processing
                audio_data = buffer[:chunk_samples * 4]
                
                # Transcribe
                result = await self.transcribe_audio(bytes(audio_data), language)
                
                yield result
                
                # Keep overlap for next chunk
                buffer = buffer[chunk_samples * 4 - int(overlap_samples * 4):]
        
        # Process remaining audio
        if len(buffer) > 0:
            result = await self.transcribe_audio(bytes(buffer), language)
            yield result
    
    async def detect_language(self, audio_data: bytes) -> Dict:
        """
        Detect language from audio sample
        
        Args:
            audio_data: Audio bytes for language detection
            
        Returns:
            Dictionary with detected language and confidence
        """
        if self.model is None:
            raise RuntimeError("Whisper model not initialized")
        
        try:
            # Convert bytes to numpy array using the new conversion function
            audio_array = self._convert_audio_format(audio_data)
            
            # Check if audio is empty or contains invalid values
            if len(audio_array) == 0 or np.any(np.isnan(audio_array)):
                self.logger.warning("Empty audio or NaN values detected in language detection")
                return {"language": "en", "confidence": 0.0, "supported": True}
            
            # Validate audio data before processing
            validation_result = await self.validate_audio_format(audio_data)
            if not validation_result["valid"]:
                self.logger.warning(f"Invalid audio format for language detection: {validation_result.get('error', 'Unknown error')}")
                return {"language": "en", "confidence": 0.0, "supported": True}
            
            # Ensure audio is normalized
            if len(audio_array) > 0:
                max_val = np.max(np.abs(audio_array))
                if max_val > 0:
                    audio_array = audio_array / max_val
                else:
                    self.logger.warning("Audio contains only silence for language detection")
                    return {"language": "en", "confidence": 0.0, "supported": True}
            
            # Use Whisper's language detection
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_array,
                    task="transcribe",
                    language=None,  # Let Whisper detect language
                    temperature=0.0,  # Deterministic for language detection
                    word_timestamps=False
                )
            )
            
            detected_lang = result.get("language", "en")
            lang_prob = result.get("language_probability", 0.0)
            
            return {
                "language": detected_lang,
                "confidence": lang_prob,
                "supported": detected_lang in self.supported_languages
            }
            
        except Exception as e:
            self.logger.error(f"Error detecting language: {e}")
            return {"language": "en", "confidence": 0.0, "supported": True}
    
    def get_supported_languages(self) -> List[str]:
        """Return list of supported language codes"""
        return list(self.supported_languages.keys())
    
    def get_language_name(self, language_code: str) -> str:
        """Get language name from code"""
        return self.supported_languages.get(language_code, "unknown")
    
    def _convert_audio_format(self, audio_data: bytes) -> np.ndarray:
        """Convert audio data from various formats to float32"""
        try:
            # First try to interpret as float32 (expected format)
            try:
                audio_array = np.frombuffer(audio_data, dtype=np.float32)
                if len(audio_array) > 0 and not np.any(np.isnan(audio_array)):
                    return audio_array
                elif len(audio_array) > 0:
                    self.logger.warning("Float32 audio contains NaN values, trying other formats")
            except:
                pass
            
            # Try int16 format (common for VAD output)
            try:
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                if len(audio_array) > 0:
                    # Convert int16 to float32 [-32768, 32767] -> [-1.0, 1.0]
                    audio_array = audio_array.astype(np.float32) / 32768.0
                    # Check for NaN after conversion
                    if not np.any(np.isnan(audio_array)):
                        return audio_array
                    else:
                        self.logger.warning("Int16 conversion resulted in NaN values")
            except:
                pass
            
            # Try uint8 format (if audio comes from web sources)
            try:
                audio_array = np.frombuffer(audio_data, dtype=np.uint8)
                if len(audio_array) > 0:
                    # Convert uint8 to float32 [0, 255] -> [-1.0, 1.0]
                    audio_array = (audio_array.astype(np.float32) - 128.0) / 128.0
                    # Check for NaN after conversion
                    if not np.any(np.isnan(audio_array)):
                        return audio_array
                    else:
                        self.logger.warning("Uint8 conversion resulted in NaN values")
            except:
                pass
            
            # If all conversions fail or result in NaN, return empty array
            self.logger.error("Failed to convert audio data to valid format without NaN values")
            return np.array([], dtype=np.float32)
            
        except Exception as e:
            self.logger.error(f"Error converting audio format: {e}")
            return np.array([], dtype=np.float32)
    
    async def validate_audio_format(self, audio_data: bytes) -> Dict:
        """Validate audio format and provide conversion guidance"""
        try:
            # Convert audio to proper format first
            audio_array = self._convert_audio_format(audio_data)
            
            if len(audio_array) == 0:
                return {
                    "valid": False,
                    "error": "Empty audio array after conversion",
                    "samples": 0,
                    "duration_seconds": 0,
                    "sample_rate": self.sample_rate,
                    "format": "unknown"
                }
            
            # Check for NaN values
            if np.any(np.isnan(audio_array)):
                return {
                    "valid": False,
                    "error": "Audio contains NaN values",
                    "samples": len(audio_array),
                    "duration_seconds": len(audio_array) / self.sample_rate,
                    "sample_rate": self.sample_rate,
                    "format": "invalid"
                }
            
            # Check for extreme values that might cause issues
            max_val = np.max(np.abs(audio_array))
            if max_val > 10.0:  # Unreasonably large values
                return {
                    "valid": False,
                    "error": f"Audio contains extreme values (max: {max_val})",
                    "samples": len(audio_array),
                    "duration_seconds": len(audio_array) / self.sample_rate,
                    "sample_rate": self.sample_rate,
                    "format": "invalid"
                }
            
            return {
                "valid": True,
                "samples": len(audio_array),
                "duration_seconds": len(audio_array) / self.sample_rate,
                "sample_rate": self.sample_rate,
                "format": "float32",
                "normalized": max_val <= 1.0,
                "max_value": float(max_val)
            }
        except Exception as e:
            return {
                "valid": False,
                "error": str(e),
                "samples": 0,
                "duration_seconds": 0,
                "sample_rate": self.sample_rate,
                "format": "unknown"
            }
    
    async def shutdown(self):
        """Clean shutdown of STT service"""
        self.logger.info("Shutting down Whisper STT service")
        # Whisper models don't need explicit cleanup in this context
        self.model = None


class STTMetrics:
    """Metrics collection for STT performance"""
    
    def __init__(self):
        self.transcription_times = []
        self.audio_durations = []
        self.confidence_scores = []
        self.error_count = 0
        self.success_count = 0
        
    def record_transcription(self, processing_time: float, audio_duration: float, 
                           confidence: float, success: bool = True):
        """Record transcription metrics"""
        if success:
            self.transcription_times.append(processing_time)
            self.audio_durations.append(audio_duration)
            self.confidence_scores.append(confidence)
            self.success_count += 1
        else:
            self.error_count += 1
    
    def get_average_processing_time(self) -> float:
        """Get average processing time in seconds"""
        if not self.transcription_times:
            return 0.0
        return sum(self.transcription_times) / len(self.transcription_times)
    
    def get_average_confidence(self) -> float:
        """Get average confidence score"""
        if not self.confidence_scores:
            return 0.0
        return sum(self.confidence_scores) / len(self.confidence_scores)
    
    def get_real_time_factor(self) -> float:
        """Get real-time factor (processing time / audio duration)"""
        if not self.audio_durations or not self.transcription_times:
            return 0.0
        
        total_audio_duration = sum(self.audio_durations)
        total_processing_time = sum(self.transcription_times)
        
        if total_audio_duration == 0:
            return 0.0
            
        return total_processing_time / total_audio_duration
    
    def get_summary(self) -> Dict:
        """Get comprehensive metrics summary"""
        return {
            "total_transcriptions": self.success_count + self.error_count,
            "success_rate": self.success_count / max(self.success_count + self.error_count, 1),
            "average_processing_time_seconds": self.get_average_processing_time(),
            "average_confidence": self.get_average_confidence(),
            "real_time_factor": self.get_real_time_factor(),
            "error_count": self.error_count,
            "success_count": self.success_count
        }