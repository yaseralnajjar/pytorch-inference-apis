from flask import Flask, request, jsonify
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import librosa
import io
import tempfile
import os

app = Flask(__name__)

# Load Whisper-small model for automatic speech recognition (~244M params)
print("Loading model... (this may take a moment on first run)")
model_name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name)
model.eval()  # set to inference mode
print("Model loaded!")


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """
    Speech-to-text transcription endpoint.

    Send a WAV audio file as multipart form data:
        curl -X POST http://localhost:8002/transcribe -F "file=@speech.wav"

    Optional query parameter:
        ?language=english  (default: english)

    Returns JSON with the transcribed text.
    """
    if "file" not in request.files:
        return jsonify({"error": "Missing 'file' in request. Send audio as multipart form data."}), 400

    audio_file = request.files["file"]

    # Save uploaded file to a temp location so librosa can read it
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    audio_file.save(tmp.name)

    try:
        # Load audio and resample to 16kHz (required by Whisper)
        audio_array, sampling_rate = librosa.load(tmp.name, sr=16000)

        # Pre-process audio into log-Mel spectrogram features
        input_features = processor(
            audio_array, sampling_rate=16000, return_tensors="pt"
        ).input_features

        # Set language and task
        language = request.args.get("language", "english")
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=language, task="transcribe"
        )

        # Run inference (no gradient computation needed)
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features, forced_decoder_ids=forced_decoder_ids
            )

        # Decode output tokens back to text
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        return jsonify({
            "transcription": transcription.strip(),
        })
    finally:
        os.unlink(tmp.name)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8002, debug=False)
