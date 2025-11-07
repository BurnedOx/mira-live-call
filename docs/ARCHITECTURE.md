# Live Call Support System Architecture

## System Overview

The Live Call Support system implements a real-time audio processing pipeline that converts voice calls to text, processes them through an LLM, and converts responses back to speech with minimal latency.

## Core Components

### 1. Audio Streaming Layer
- **Socket.IO with Redis Pub-Sub**: Handles real-time audio streaming using WebSocket connections and Redis for message distribution
- **Audio Capture**: Continuous audio input from call participants via Socket.IO
- **Audio Format Conversion**: Converts audio to appropriate formats for processing

### 2. Voice Activity Detection (VAD)
- **Technology**: WebRTC VAD (Voice Activity Detection)
- **Purpose**: Identifies when someone is speaking to trigger STT processing
- **Output**: Speech segments with start/end timestamps

### 3. Speech-to-Text (STT)
- **Provider**: OpenAI Whisper V3 Large (local deployment)
- **Features**: Superior accuracy, multi-language support, no API costs, offline capability
- **Output**: Text transcripts with confidence scores and timestamps

### 4. Large Language Model (LLM)
- **Provider**: OpenAI GPT models
- **Purpose**: Process conversation context and generate appropriate responses
- **Features**: Context-aware responses, agent personality integration

### 5. Text-to-Speech (TTS)
- **Provider**: sesame/csm-1b (Conversational Speech Model) with sample audio reference
- **Features**: Conversational speech synthesis, voice cloning from sample audio, emotional expression
- **Output**: Natural conversational audio with sample audio voice characteristics
- **Note**: Uses Hugging Face Transformers library (no direct Python package)

### 6. Agent Management System
- **Agent Profiles**: Language, voice characteristics, personality traits
- **Speech Model Generation**: Creates custom models based on language + audio samples
- **Dynamic Agent Switching**: SWAP functionality for language/region changes

## System Architecture

```mermaid
graph TB
    subgraph "Client Side"
        A[Socket.IO Client] --> B[Audio Stream]
    end
    
    subgraph "Server Side"
        B --> C[VAD Module]
        C --> D[STT Service]
        D --> E[LLM Processing]
        E --> F[TTS Service]
        F --> G[Audio Response]
        
        H[Agent Manager] --> D
        H --> E
        H --> F
        
        I[Speech Model Generator] --> H
        
        J[Redis Pub-Sub] --> B
        J --> G
    end
    
    subgraph "External APIs"
        J[Google Speech-to-Text]
        K[OpenAI GPT]
        L[ElevenLabs TTS]
    end
    
    D -.-> J
    E -.-> K
    F -.-> L
    
    G --> A
```

## Data Flow Pipeline

```mermaid
sequenceDiagram
    participant Client
    participant WebRTC
    participant VAD
    participant STT
    participant LLM
    participant TTS
    participant AgentManager
    
    Client->>WebRTC: Audio Stream
    WebRTC->>VAD: Raw Audio
    VAD->>VAD: Detect Speech Activity
    
    alt Speech Detected
        VAD->>STT: Audio Segment
        STT->>STT: Convert to Text
        STT->>LLM: Text + Context
        LLM->>LLM: Generate Response
        LLM->>TTS: Response Text
        TTS->>TTS: Convert to Speech
        TTS->>WebRTC: Audio Response
        WebRTC->>Client: Play Response
    end
    
    AgentManager->>STT: Language Model
    AgentManager->>LLM: Agent Profile
    AgentManager->>TTS: Voice Model
```

## Agent Speech Model Generation

```mermaid
graph LR
    A[Audio Sample] --> B[Language Detection]
    C[Language Preference] --> B
    B --> D[Voice Analysis]
    D --> E[Model Training]
    E --> F[Custom Speech Model]
    F --> G[Agent Profile]
```

## Key Features

### Real-time Processing
- Low-latency audio streaming
- Parallel processing of audio segments
- Buffer management for smooth playback

### Multi-language Support
- Automatic language detection
- Language-specific speech models
- Dynamic agent switching based on caller language

### Agent Customization
- Voice cloning with ElevenLabs
- Personality traits integration
- Context-aware responses

### Scalability
- Microservices architecture
- Horizontal scaling capability
- Load balancing for high call volumes

## Performance Targets

- **End-to-end latency**: < 2 seconds
- **VAD detection accuracy**: > 95%
- **STT accuracy**: > 90% for supported languages
- **TTS naturalness**: MOS score > 4.0
- **Concurrent calls**: 100+ agents

## Technology Stack

- **Backend**: Python 3.9+
- **Audio Processing**: PyAudio, WebRTC
- **APIs**: Google Cloud Speech-to-Text, OpenAI GPT, ElevenLabs
- **Real-time Communication**: WebRTC, Socket.IO
- **Data Storage**: Redis (caching), PostgreSQL (agent profiles)
- **Deployment**: Docker, Kubernetes
- **Monitoring**: Prometheus, Grafana

## Security Considerations

- API key management
- Audio data encryption in transit
- GDPR compliance for call recordings
- Rate limiting and abuse prevention
- Secure agent authentication

## Integration Points

- WebRTC signaling server
- REST API for agent management
- WebSocket for real-time status updates
- Webhook support for external systems
- Metrics and analytics endpoints