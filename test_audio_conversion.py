#!/usr/bin/env python3
"""
Test script to verify audio conversion and validation logic
"""

import numpy as np
import sys
import os

def test_audio_conversion_logic():
    """Test the audio conversion logic without importing the full STT service"""
    
    def convert_audio_format(audio_data):
        """Convert audio data from various formats to float32"""
        try:
            # First try to interpret as float32 (expected format)
            try:
                audio_array = np.frombuffer(audio_data, dtype=np.float32)
                if len(audio_array) > 0 and not np.any(np.isnan(audio_array)):
                    return audio_array
                elif len(audio_array) > 0:
                    print("WARNING: Float32 audio contains NaN values, trying other formats")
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
                        print("WARNING: Int16 conversion resulted in NaN values")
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
                        print("WARNING: Uint8 conversion resulted in NaN values")
            except:
                pass
            
            # If all conversions fail or result in NaN, return empty array
            print("ERROR: Failed to convert audio data to valid format without NaN values")
            return np.array([], dtype=np.float32)
            
        except Exception as e:
            print(f"ERROR: Error converting audio format: {e}")
            return np.array([], dtype=np.float32)
    
    def validate_audio_format(audio_data, sample_rate=16000):
        """Validate audio format and provide conversion guidance"""
        try:
            # Convert audio to proper format first
            audio_array = convert_audio_format(audio_data)
            
            if len(audio_array) == 0:
                return {
                    "valid": False,
                    "error": "Empty audio array after conversion",
                    "samples": 0,
                    "duration_seconds": 0,
                    "sample_rate": sample_rate,
                    "format": "unknown"
                }
            
            # Check for NaN values
            if np.any(np.isnan(audio_array)):
                return {
                    "valid": False,
                    "error": "Audio contains NaN values",
                    "samples": len(audio_array),
                    "duration_seconds": len(audio_array) / sample_rate,
                    "sample_rate": sample_rate,
                    "format": "invalid"
                }
            
            # Check for extreme values that might cause issues
            max_val = np.max(np.abs(audio_array))
            if max_val > 10.0:  # Unreasonably large values
                return {
                    "valid": False,
                    "error": f"Audio contains extreme values (max: {max_val})",
                    "samples": len(audio_array),
                    "duration_seconds": len(audio_array) / sample_rate,
                    "sample_rate": sample_rate,
                    "format": "invalid"
                }
            
            return {
                "valid": True,
                "samples": len(audio_array),
                "duration_seconds": len(audio_array) / sample_rate,
                "sample_rate": sample_rate,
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
                "sample_rate": sample_rate,
                "format": "unknown"
            }
    
    print("Testing audio conversion and validation logic...")
    
    # Test 1: Empty audio data
    print("\n1. Testing empty audio data:")
    empty_audio = b''
    result = validate_audio_format(empty_audio)
    print(f"   Empty audio validation: {result}")
    
    # Test 2: Valid float32 audio data
    print("\n2. Testing valid float32 audio:")
    # Create a simple sine wave in float32 format
    sample_rate = 16000
    duration = 1.0  # 1 second
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio_data = np.sin(2 * np.pi * 440 * t)  # 440 Hz sine wave
    audio_bytes = audio_data.astype(np.float32).tobytes()
    
    result = validate_audio_format(audio_bytes)
    print(f"   Float32 audio validation: {result}")
    
    # Test 3: Valid int16 audio data (simulating VAD output)
    print("\n3. Testing valid int16 audio (VAD format):")
    # Convert to int16 range [-32768, 32767]
    audio_int16 = (audio_data * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()
    
    result = validate_audio_format(audio_bytes)
    print(f"   Int16 audio validation: {result}")
    
    # Test 4: Test conversion function directly
    print("\n4. Testing direct conversion function:")
    converted_audio = convert_audio_format(audio_bytes)
    print(f"   Original type: int16, Converted type: {converted_audio.dtype}")
    print(f"   Converted shape: {converted_audio.shape}")
    print(f"   Contains NaN: {np.any(np.isnan(converted_audio))}")
    print(f"   Max value: {np.max(np.abs(converted_audio)) if len(converted_audio) > 0 else 'N/A'}")
    
    # Test 5: Invalid audio data
    print("\n5. Testing invalid audio data:")
    invalid_audio = b'invalid audio data'
    result = validate_audio_format(invalid_audio)
    print(f"   Invalid audio validation: {result}")
    
    # Test 6: Test with NaN values
    print("\n6. Testing audio with NaN values:")
    audio_with_nan = audio_data.copy()
    audio_with_nan[10:20] = np.nan
    audio_bytes = audio_with_nan.astype(np.float32).tobytes()
    result = validate_audio_format(audio_bytes)
    print(f"   NaN audio validation: {result}")
    
    print("\nAll tests completed!")

if __name__ == "__main__":
    test_audio_conversion_logic()