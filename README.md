# Live Call Support System - AI Voice Calling API

A real-time AI-powered voice calling system that converts voice calls to text, processes them through an AI pipeline, and converts responses back to speech with minimal latency.

## 🚀 Features

- **Real-time Audio Processing**: WebRTC-based audio streaming with low latency
- **Voice Activity Detection**: WebRTC VAD for accurate speech detection
- **Speech-to-Text**: OpenAI Whisper V3 Large for high-accuracy transcription
- **Text-to-Speech**: sesame/csm-1b model for natural speech synthesis
- **Multi-language Support**: Support for 99+ languages via Whisper
- **Agent Management**: Dynamic agent profiles with voice customization
- **WebSocket API**: Real-time audio streaming via Socket.IO
- **REST API**: Comprehensive agent and call management
- **Redis Integration**: Distributed processing with pub-sub messaging

## 🏗️ Architecture

The system implements a real-time audio processing pipeline:

```
Audio Input → VAD → STT (Whisper) → TTS (CSM-1B) → Audio Output
```

### Core Components

1. **Audio Streaming Layer**: Socket.IO with Redis Pub-Sub for real-time audio
2. **Voice Activity Detection**: WebRTC VAD for speech detection
3. **Speech-to-Text**: Whisper V3 Large for accurate transcription
4. **Text-to-Speech**: sesame/csm-1b for natural voice synthesis
5. **Agent Management**: Dynamic agent profiles with customization
6. **API Layer**: REST API and WebSocket interfaces

## 📋 Prerequisites

- Python 3.9+
- Redis server
- 8GB+ RAM (for model loading)
- 10GB+ disk space (for models)

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd mira-live-call
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Environment Configuration

Copy the example environment file and update with your settings:

```bash
cp .env.example .env
```

Edit `.env` with your configuration:

```env
# Redis Configuration
REDIS_URL=redis://localhost:6379

# Audio Processing
SAMPLE_RATE=16000
FRAME_DURATION=30

# Model Settings
WHISPER_MODEL_SIZE=large-v3
TTS_MODEL_NAME=sesame/csm-1b

# WebSocket Settings
WEBSOCKET_PORT=8000
```

### 5. Download Models

The system will automatically download required models on first run:

- Whisper V3 Large (~3GB)
- sesame/csm-1b (~1GB)

## 🚀 Quick Start

### 1. Start Redis Server

```bash
redis-server
```

### 2. Run the Application

```bash
python main.py
```

Or for development with auto-reload:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Verify Installation

Visit http://localhost:8000/docs for API documentation

## 📚 API Documentation

### REST API Endpoints

- `GET /` - System information
- `GET /health` - Health check
- `GET /api/v1/agents` - List agents
- `POST /api/v1/agents` - Create agent
- `GET /api/v1/agents/{agent_id}` - Get agent details
- `PUT /api/v1/agents/{agent_id}` - Update agent
- `POST /api/v1/calls/{call_id}/start` - Start call
- `POST /api/v1/calls/{call_id}/end` - End call

### WebSocket Events

- `connect` - Establish connection
- `audio_stream` - Stream audio data
- `start_call` - Initiate call with agent
- `end_call` - Terminate call
- `agent_selection` - Change agent during call

## 🎯 Usage Examples

### Creating an Agent

```python
import requests

url = "http://localhost:8000/api/v1/agents"
data = {
    "name": "Customer Support Agent",
    "language": "en",
    "supported_languages": ["en", "es"],
    "personality_traits": ["professional", "empathetic"],
    "domain_expertise": ["customer_service"],
    "response_style": "professional"
}

response = requests.post(url, json=data)
agent_id = response.json()["agent_id"]
```

### WebSocket Audio Streaming

```javascript
// JavaScript client example
const socket = io('http://localhost:8000/ws');

socket.on('connect', () => {
    console.log('Connected to server');
});

// Start a call
socket.emit('start_call', {
    agent_id: 'agent-123',
    language: 'en'
});

// Stream audio
navigator.mediaDevices.getUserMedia({ audio: true })
    .then(stream => {
        const audioContext = new AudioContext();
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(1024, 1, 1);
        
        source.connect(processor);
        processor.connect(audioContext.destination);
        
        processor.onaudioprocess = (e) => {
            const audioData = e.inputBuffer.getChannelData(0);
            socket.emit('audio_stream', {
                audio: btoa(audioData),
                timestamp: Date.now()
            });
        };
    });

// Receive audio responses
socket.on('audio_response', (data) => {
    const audio = new Audio('data:audio/wav;base64,' + data.audio);
    audio.play();
});
```

## 🔧 Configuration

### Audio Settings

- `SAMPLE_RATE`: Audio sample rate (default: 16000 Hz)
- `FRAME_DURATION`: Audio frame duration in ms (default: 30ms)
- `VAD_AGGRESSIVENESS`: VAD sensitivity (0-3, default: 3)

### Model Settings

- `WHISPER_MODEL_SIZE`: Whisper model size (tiny, base, small, medium, large, large-v3)
- `TTS_MODEL_NAME`: TTS model name (sesame/csm-1b)

### Performance Settings

- `MAX_CONCURRENT_CALLS`: Maximum concurrent calls (default: 100)
- `MAX_LATENCY_MS`: Maximum allowed latency (default: 2000ms)

## 🧪 Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

Or run specific test categories:

```bash
python -m pytest tests/test_basic.py -v
```

## 📊 Performance Targets

- **End-to-end latency**: < 2 seconds
- **VAD detection accuracy**: > 95%
- **STT accuracy**: > 90% for supported languages
- **Concurrent calls**: 100+ agents

## 🗂️ Project Structure

```
mira-live-call/
├── src/
│   ├── core/              # Core pipeline and configuration
│   ├── audio/             # Audio processing and WebSocket handlers
│   ├── services/          # STT and TTS services
│   ├── agents/            # Agent management system
│   ├── api/              # REST API routes
│   └── utils/            # Logging and utilities
├── tests/                # Test suite
├── main.py              # Application entry point
├── requirements.txt     # Python dependencies
└── .env.example        # Environment configuration template
```

## 🔄 Development

### Adding New Features

1. Follow the modular architecture
2. Add tests for new functionality
3. Update API documentation
4. Follow logging standards

### Code Style

- Use type hints
- Follow PEP 8 guidelines
- Use structured logging
- Write comprehensive docstrings

## 🐛 Troubleshooting

### Common Issues

**Redis Connection Failed**
- Ensure Redis server is running
- Check `REDIS_URL` in environment configuration

**Model Download Issues**
- Check internet connectivity
- Verify disk space availability
- Check model download paths

**Audio Processing Errors**
- Verify audio sample rate configuration
- Check WebRTC compatibility

### Logs

Enable debug logging for troubleshooting:

```env
LOG_LEVEL=DEBUG
LOG_JSON_FORMAT=false
```

## 📈 Monitoring

The system provides several monitoring endpoints:

- `/health` - Basic health check
- `/metrics` - Performance metrics
- `/config` - Current configuration

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI for Whisper model
- Hugging Face for transformer models
- WebRTC community for audio processing libraries

## 📞 Support

For issues and questions:
- Create a GitHub issue
- Check the documentation
- Review troubleshooting guide

---

**Built with ❤️ for real-time AI voice applications**