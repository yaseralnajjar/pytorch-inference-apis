from flask import Flask, request, jsonify, send_file
from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)
import torch
import copy
import tempfile
import os
import glob

app = Flask(__name__)

MODEL_PATH = "microsoft/VibeVoice-Realtime-0.5B"
DEFAULT_SPEAKER = "carter"

# Detect device
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.bfloat16
    ATTN_IMPL = "flash_attention_2"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float32
    ATTN_IMPL = "sdpa"
else:
    DEVICE = "cpu"
    DTYPE = torch.float32
    ATTN_IMPL = "sdpa"

print(f"Loading model on {DEVICE}... (this may take a moment on first run)")
processor = VibeVoiceStreamingProcessor.from_pretrained(MODEL_PATH)

try:
    if DEVICE == "mps":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, attn_implementation=ATTN_IMPL, device_map=None
        )
        model.to("mps")
    else:
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, device_map=DEVICE, attn_implementation=ATTN_IMPL
        )
except Exception:
    print("Flash attention failed, falling back to SDPA...")
    if DEVICE == "mps":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, attn_implementation="sdpa", device_map=None
        )
        model.to("mps")
    else:
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            MODEL_PATH, torch_dtype=DTYPE, device_map=DEVICE, attn_implementation="sdpa"
        )

model.eval()
model.set_ddpm_inference_steps(num_steps=5)

# Load voice presets (bundled .pt files from the vibevoice package)
voices_dir = os.path.join(os.path.dirname(__file__), "voices", "streaming_model")
if not os.path.exists(voices_dir):
    import vibevoice
    pkg_dir = os.path.dirname(vibevoice.__file__)
    voices_dir = os.path.join(os.path.dirname(pkg_dir), "demo", "voices", "streaming_model")

voice_presets = {}
if os.path.exists(voices_dir):
    for pt_file in glob.glob(os.path.join(voices_dir, "**", "*.pt"), recursive=True):
        name = os.path.splitext(os.path.basename(pt_file))[0].lower()
        voice_presets[name] = os.path.abspath(pt_file)
    print(f"Found {len(voice_presets)} voice(s): {', '.join(voice_presets.keys())}")
else:
    print("Warning: No voices directory found.")

print("Model loaded!")


def get_voice(speaker_name: str):
    """Load voice embeddings for a given speaker name."""
    speaker_name = speaker_name.lower()
    if speaker_name in voice_presets:
        return torch.load(voice_presets[speaker_name], map_location=DEVICE, weights_only=False)
    for name, path in voice_presets.items():
        if name in speaker_name or speaker_name in name:
            return torch.load(path, map_location=DEVICE, weights_only=False)
    if voice_presets:
        return torch.load(list(voice_presets.values())[0], map_location=DEVICE, weights_only=False)
    return None


@app.route("/synthesize", methods=["POST"])
def synthesize():
    """
    Text-to-speech endpoint using VibeVoice-Realtime-0.5B.

    Send a JSON body like:
        {"text": "Hello, how are you doing today?"}
        {"text": "Hello!", "speaker": "carter"}

    Returns a WAV audio file.
    """
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    input_text = data["text"].replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    speaker_name = data.get("speaker", DEFAULT_SPEAKER)

    voice_prompt = get_voice(speaker_name)
    if voice_prompt is None:
        return jsonify({"error": "No voice presets available"}), 500

    # Prepare inputs
    inputs = processor.process_input_with_cached_prompt(
        text=input_text,
        cached_prompt=voice_prompt,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(DEVICE)

    # Generate audio
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=1.5,
            tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            all_prefilled_outputs=copy.deepcopy(voice_prompt),
        )

    if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
        return jsonify({"error": "Failed to generate audio"}), 500

    # Save to a temp WAV file and return it
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    processor.save_audio(outputs.speech_outputs[0], output_path=tmp.name)

    return send_file(tmp.name, mimetype="audio/wav", as_attachment=True, download_name="speech.wav")


@app.route("/voices", methods=["GET"])
def list_voices():
    """List available voice presets."""
    return jsonify({"voices": list(voice_presets.keys())})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001, debug=False)
