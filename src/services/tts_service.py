import torch
import torchaudio
import numpy as np
from transformers import AutoProcessor, AutoModel
from typing import Dict, Optional, List
import asyncio
import io
import soundfile as sf
from pathlib import Path

from ..core.config import settings
from ..utils.logger import get_logger


class TTSService:
    """Text-to-Speech service using sesame/csm-1b model with sample audio references"""
    
    def __init__(self, model_name: str = "sesame/csm-1b", device: str = "cuda", sample_rate = 16000):
        """
        Initialize TTS service
        
        Args:
            model_name: Hugging Face model name
            device: Device to run model on (auto, cpu, cuda)
        """
        self.logger = get_logger(__name__)
        self.model_name = model_name
        self.device = device
        self.processor = None
        self.model = None
        self.sample_rate = sample_rate
        
        # Voice samples storage
        self.voice_samples = {}
        self.voice_models = {}
        
        # Default voice characteristics
        self.default_voice_settings = {
            "speed": 1.0,
            "pitch": 1.0,
            "energy": 1.0,
            "emotion": "neutral"
        }
        
        self.logger.info(f"Initializing TTS service with model: {model_name}")
    
    async def initialize(self):
        """Initialize the TTS model and processor"""
        try:
            self.logger.info("Loading CSM-1B model and processor...")
            
            # Determine device
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Load processor and model
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            
            # Set model to evaluation mode
            self.model.eval()
            
            self.logger.info(f"CSM-1B model loaded successfully on {self.device}")
            self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
            
        except Exception as e:
            self.logger.error(f"Failed to load TTS model: {e}")
            raise
    
    async def synthesize_speech(self, 
                              text: str, 
                              language: str = "en",
                              voice_id: Optional[str] = None,
                              **kwargs) -> bytes:
        """
        Synthesize speech from text using CSM-1B model
        
        Args:
            text: Text to synthesize
            language: Language code (en, es, fr, etc.)
            voice_id: Optional voice identifier for voice cloning
            **kwargs: Additional parameters (speed, pitch, emotion, etc.)
            
        Returns:
            Audio bytes in WAV format
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("TTS model not initialized. Call initialize() first.")
        
        try:
            # Prepare text input
            inputs = self.processor(
                text=text,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Get voice reference if available
            voice_reference = None
            if voice_id and voice_id in self.voice_samples:
                voice_reference = self.voice_samples[voice_id]
            
            # Generate speech
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    voice_reference=voice_reference,
                    **self._get_synthesis_params(language, voice_id, kwargs)
                )
            
            # Convert to audio bytes
            audio_array = outputs.audio.cpu().numpy()[0]
            audio_bytes = self._array_to_wav_bytes(audio_array, self.sample_rate)
            
            self.logger.debug(f"TTS synthesis completed: {len(text)} characters -> {len(audio_bytes)} bytes")
            return audio_bytes
            
        except Exception as e:
            self.logger.error(f"Error synthesizing speech: {e}")
            # Return empty audio on error
            return self._generate_silence(1.0)  # 1 second of silence
    
    def _get_synthesis_params(self, language: str, voice_id: Optional[str], kwargs: Dict) -> Dict:
        """Get synthesis parameters with defaults"""
        params = {
            "speed": kwargs.get("speed", self.default_voice_settings["speed"]),
            "pitch": kwargs.get("pitch", self.default_voice_settings["pitch"]),
            "energy": kwargs.get("energy", self.default_voice_settings["energy"]),
            "emotion": kwargs.get("emotion", self.default_voice_settings["emotion"]),
            "language": language
        }
        
        # Apply voice-specific settings if available
        if voice_id and voice_id in self.voice_models:
            voice_settings = self.voice_models[voice_id].get("settings", {})
            params.update(voice_settings)
        
        return params
    
    def _array_to_wav_bytes(self, audio_array: np.ndarray, sample_rate: int) -> bytes:
        """Convert numpy array to WAV bytes"""
        # Normalize audio to 16-bit PCM range
        audio_int16 = (audio_array * 32767).astype(np.int16)
        
        # Create in-memory WAV file
        buffer = io.BytesIO()
        sf.write(buffer, audio_int16, sample_rate, format='WAV')
        buffer.seek(0)
        
        return buffer.read()
    
    def _generate_silence(self, duration: float) -> bytes:
        """Generate silence audio for error handling"""
        samples = int(self.sample_rate * duration)
        silence_array = np.zeros(samples, dtype=np.float32)
        return self._array_to_wav_bytes(silence_array, self.sample_rate)
    
    async def register_voice_sample(self, 
                                  voice_id: str, 
                                  audio_data: bytes, 
                                  language: str = "en",
                                  settings: Optional[Dict] = None) -> bool:
        """
        Register a voice sample for voice cloning
        
        Args:
            voice_id: Unique identifier for the voice
            audio_data: Audio sample bytes (WAV format)
            language: Language of the sample
            settings: Voice-specific settings
            
        Returns:
            True if registration successful
        """
        try:
            # Load audio data
            audio_array, sample_rate = sf.read(io.BytesIO(audio_data))
            
            # Resample if necessary
            if sample_rate != self.sample_rate:
                audio_array = torchaudio.functional.resample(
                    torch.tensor(audio_array), sample_rate, self.sample_rate
                ).numpy()
            
            # Convert to tensor and store
            audio_tensor = torch.tensor(audio_array).to(self.device)
            
            self.voice_samples[voice_id] = {
                "audio": audio_tensor,
                "language": language,
                "sample_rate": self.sample_rate
            }
            
            # Store voice settings
            self.voice_models[voice_id] = {
                "settings": settings or self.default_voice_settings.copy(),
                "language": language,
                "sample_duration": len(audio_array) / self.sample_rate
            }
            
            self.logger.info(f"Voice sample registered for {voice_id}: {len(audio_array)} samples")
            return True
            
        except Exception as e:
            self.logger.error(f"Error registering voice sample: {e}")
            return False
    
    async def create_voice_model(self, 
                               voice_id: str, 
                               audio_samples: List[bytes],
                               language: str = "en") -> bool:
        """
        Create a voice model from multiple audio samples
        
        Args:
            voice_id: Voice identifier
            audio_samples: List of audio samples
            language: Target language
            
        Returns:
            True if model creation successful
        """
        try:
            if not audio_samples:
                self.logger.error("No audio samples provided for voice model creation")
                return False
            
            # Process each sample
            processed_samples = []
            for i, sample_data in enumerate(audio_samples):
                audio_array, sample_rate = sf.read(io.BytesIO(sample_data))
                
                # Resample if necessary
                if sample_rate != self.sample_rate:
                    audio_array = torchaudio.functional.resample(
                        torch.tensor(audio_array), sample_rate, self.sample_rate
                    ).numpy()
                
                processed_samples.append(torch.tensor(audio_array))
            
            # Create composite voice reference (simple averaging for demonstration)
            if processed_samples:
                # For CSM-1B, we might need more sophisticated voice model creation
                # This is a simplified implementation
                composite_audio = torch.mean(torch.stack(processed_samples), dim=0)
                
                self.voice_samples[voice_id] = {
                    "audio": composite_audio.to(self.device),
                    "language": language,
                    "sample_rate": self.sample_rate
                }
                
                self.voice_models[voice_id] = {
                    "settings": self.default_voice_settings.copy(),
                    "language": language,
                    "sample_count": len(audio_samples),
                    "composite": True
                }
                
                self.logger.info(f"Voice model created for {voice_id} from {len(audio_samples)} samples")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Error creating voice model: {e}")
            return False
    
    async def get_available_voices(self) -> List[Dict]:
        """Get list of available voices"""
        voices = []
        for voice_id, voice_data in self.voice_models.items():
            voices.append({
                "voice_id": voice_id,
                "language": voice_data.get("language", "en"),
                "sample_duration": voice_data.get("sample_duration", 0),
                "composite": voice_data.get("composite", False)
            })
        return voices
    
    async def update_voice_settings(self, voice_id: str, settings: Dict) -> bool:
        """Update settings for a specific voice"""
        if voice_id not in self.voice_models:
            self.logger.warning(f"Voice {voice_id} not found")
            return False
        
        self.voice_models[voice_id]["settings"].update(settings)
        self.logger.info(f"Updated settings for voice {voice_id}")
        return True
    
    async def validate_text(self, text: str, language: str) -> Dict:
        """Validate text for TTS synthesis"""
        # Basic validation
        issues = []
        
        if not text or not text.strip():
            issues.append("Text is empty")
        
        if len(text) > 1000:  # Arbitrary limit
            issues.append("Text too long")
        
        # Check for unsupported characters
        # This would be language-specific in a real implementation
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "character_count": len(text),
            "word_count": len(text.split()),
            "language": language
        }
    
    async def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        # CSM-1B supports multiple languages, but this would need to be verified
        # Based on the model card and documentation
        return ["en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh"]
    
    async def get_voice_characteristics(self, voice_id: str) -> Optional[Dict]:
        """Get characteristics of a specific voice"""
        if voice_id not in self.voice_models:
            return None
        
        voice_data = self.voice_models[voice_id]
        return {
            "voice_id": voice_id,
            "language": voice_data.get("language", "en"),
            "settings": voice_data.get("settings", {}),
            "sample_duration": voice_data.get("sample_duration", 0),
            "composite": voice_data.get("composite", False)
        }
    
    async def shutdown(self):
        """Clean shutdown of TTS service"""
        self.logger.info("Shutting down TTS service")
        
        # Clear models and samples
        if self.model:
            del self.model
            self.model = None
        
        if self.processor:
            del self.processor
            self.processor = None
        
        self.voice_samples.clear()
        self.voice_models.clear()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TTSMetrics:
    """Metrics collection for TTS performance"""
    
    def __init__(self):
        self.synthesis_times = []
        self.text_lengths = []
        self.audio_lengths = []
        self.error_count = 0
        self.success_count = 0
        
    def record_synthesis(self, processing_time: float, text_length: int, 
                        audio_length: int, success: bool = True):
        """Record TTS synthesis metrics"""
        if success:
            self.synthesis_times.append(processing_time)
            self.text_lengths.append(text_length)
            self.audio_lengths.append(audio_length)
            self.success_count += 1
        else:
            self.error_count += 1
    
    def get_average_synthesis_time(self) -> float:
        """Get average synthesis time in seconds"""
        if not self.synthesis_times:
            return 0.0
        return sum(self.synthesis_times) / len(self.synthesis_times)
    
    def get_characters_per_second(self) -> float:
        """Get average characters processed per second"""
        if not self.text_lengths or not self.synthesis_times:
            return 0.0
        
        total_chars = sum(self.text_lengths)
        total_time = sum(self.synthesis_times)
        
        if total_time == 0:
            return 0.0
            
        return total_chars / total_time
    
    def get_audio_ratio(self) -> float:
        """Get audio length to text length ratio"""
        if not self.text_lengths or not self.audio_lengths:
            return 0.0
        
        total_text = sum(self.text_lengths)
        total_audio = sum(self.audio_lengths)
        
        if total_text == 0:
            return 0.0
            
        return total_audio / total_text  # seconds per character
    
    def get_summary(self) -> Dict:
        """Get comprehensive metrics summary"""
        return {
            "total_syntheses": self.success_count + self.error_count,
            "success_rate": self.success_count / max(self.success_count + self.error_count, 1),
            "average_synthesis_time_seconds": self.get_average_synthesis_time(),
            "characters_per_second": self.get_characters_per_second(),
            "audio_ratio": self.get_audio_ratio(),
            "error_count": self.error_count,
            "success_count": self.success_count
        }