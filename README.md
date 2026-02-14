# PyTorch Inference APIs

A collection of Flask APIs wrapping pre-trained PyTorch models for different modalities. Each app is a standalone server you can run and test independently with curl.

## Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) for dependency management

## Setup

```bash
# Install core dependencies
uv sync

# For text-to-speech (VibeVoice), also install the optional TTS extra
uv sync --extra tts
```

Models are downloaded automatically from Hugging Face on first run and cached in `~/.cache/huggingface/`.

---

## Apps

| App | Model | Port | Input | Output |
|-----|-------|------|-------|--------|
| `text_to_text.py` | [T5-small](https://huggingface.co/t5-small) (~240MB) | 8000 | Text | Text |
| `text_to_speech.py` | [VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) (~1GB) | 8001 | Text | WAV audio |
| `speech_to_text.py` | [Whisper-small](https://huggingface.co/openai/whisper-small) (~460MB) | 8002 | WAV audio | Text |
| `image_to_text.py` | [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) (~990MB) | 8003 | Image | Text |
| `text_to_image.py` | [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) (~2.5GB) | 8004 | Text | PNG image |

---

### Text to Text

Translation, summarization, and Q&A using T5-small.

```bash
uv run python text_to_text.py
```

```bash
# Translate English to French
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "translate English to French: Hello, how are you?"}'

# Summarize text
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "summarize: The quick brown fox jumped over the lazy dog. The dog was not amused by this act of agility and decided to chase the fox through the forest."}'

# With custom max length
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "translate English to German: Good morning!", "max_length": 50}'
```

T5 uses task prefixes: `translate English to French:`, `translate English to German:`, `summarize:`, etc.

#### Streaming

Add `"stream": true` to get tokens as Server-Sent Events:

```bash
curl -N -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "translate English to French: Hello, how are you?", "stream": true}'
```

Each event is `data: {"token": "..."}`, ending with `data: [DONE]`.

#### Batch API

Submit multiple requests for asynchronous processing, then poll for results.

```bash
# 1. Submit a batch
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d '{"requests": [
    {"text": "translate English to French: Hello"},
    {"text": "translate English to German: Good morning"},
    {"text": "summarize: The quick brown fox jumped over the lazy dog."}
  ]}'
# Returns: {"batch_id": "abc123", "status": "pending", "total": 3, "created_at": "..."}

# 2. Poll for results
curl http://localhost:8000/batch/<batch_id>
# While running: {"status": "in_progress", "completed": 1, "total": 3, ...}
# When done:     {"status": "completed", "results": [{"input": "...", "output": "..."}, ...]}

# 3. List all batches
curl http://localhost:8000/batch
```

Each item in `requests` takes `"text"` (required) and `"max_length"` (optional, default 200). Results preserve the input order. If an individual item fails, its result contains an `"error"` field instead of `"output"`.

> **Note:** Batch state is stored in memory and is lost on server restart.

---

### Text to Speech

Speech synthesis using VibeVoice-Realtime-0.5B. Requires the `tts` extra.

```bash
uv run python text_to_speech.py
```

```bash
# Generate speech (default voice: carter)
curl -X POST http://localhost:8001/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you doing today?"}' \
  --output speech.wav

# Use a different voice
curl -X POST http://localhost:8001/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello!", "speaker": "emma"}' \
  --output speech.wav

# List available voices
curl http://localhost:8001/voices
```

---

### Speech to Text

Audio transcription using Whisper-small. Supports 99 languages.

```bash
uv run python speech_to_text.py
```

```bash
# Transcribe a WAV file
curl -X POST http://localhost:8002/transcribe -F "file=@speech.wav"

# Transcribe in a specific language
curl -X POST "http://localhost:8002/transcribe?language=french" -F "file=@audio.wav"
```

---

### Image to Text

Image captioning using BLIP. Accepts JPEG, PNG, WebP, and other common formats.

```bash
uv run python image_to_text.py
```

```bash
# Generate a caption
curl -X POST http://localhost:8003/caption -F "file=@photo.jpg"

# Conditional captioning with a text prompt
curl -X POST http://localhost:8003/caption \
  -F "file=@photo.jpg" \
  -F "prompt=a photography of"
```

---

### Text to Image

Image generation using SD-Turbo (distilled Stable Diffusion 2.1). Generates 512x512 images in a single inference step.

```bash
uv run python text_to_image.py
```

```bash
# Generate an image
curl -X POST http://localhost:8004/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A cinematic shot of a baby racoon wearing an intricate italian priest robe."}' \
  --output image.png

# With a seed for reproducibility
curl -X POST http://localhost:8004/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A sunset over mountains", "seed": 42}' \
  --output image.png

# With more inference steps (1-4, default is 1)
curl -X POST http://localhost:8004/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A cat astronaut", "num_steps": 4}' \
  --output image.png
```

---

## Health Checks

Every app exposes a `/health` endpoint:

```bash
curl http://localhost:<port>/health
```
