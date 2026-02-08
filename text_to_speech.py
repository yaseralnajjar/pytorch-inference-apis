import copy
import glob
import os
import tempfile

import torch
from flask import Flask, request, jsonify, send_file
from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)

app = Flask(__name__)

MODEL_PATH = "microsoft/VibeVoice-Realtime-0.5B"
DEFAULT_SPEAKER = "carter"


# --- Device detection ---

def detect_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16, "flash_attention_2"
    if torch.backends.mps.is_available():
        return "mps", torch.float32, "sdpa"
    return "cpu", torch.float32, "sdpa"


DEVICE, DTYPE, ATTN_IMPL = detect_device()


# --- Model loading ---

def load_model(attn_impl):
    device_map = None if DEVICE == "mps" else DEVICE
    m = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        MODEL_PATH, torch_dtype=DTYPE, attn_implementation=attn_impl, device_map=device_map
    )
    if DEVICE == "mps":
        m.to("mps")
    return m


print(f"Loading model on {DEVICE}... (this may take a moment on first run)")
processor = VibeVoiceStreamingProcessor.from_pretrained(MODEL_PATH)

try:
    model = load_model(ATTN_IMPL)
except Exception:
    print("Flash attention failed, falling back to SDPA...")
    model = load_model("sdpa")

model.eval()
model.set_ddpm_inference_steps(num_steps=5)


# --- Voice presets ---

def find_voices_dir():
    local = os.path.join(os.path.dirname(__file__), "voices", "streaming_model")
    if os.path.exists(local):
        return local
    import vibevoice
    pkg = os.path.join(os.path.dirname(os.path.dirname(vibevoice.__file__)),
                       "demo", "voices", "streaming_model")
    if os.path.exists(pkg):
        return pkg
    return None


def load_voice_presets():
    presets = {}
    voices_dir = find_voices_dir()
    if voices_dir is None:
        print("Warning: No voices directory found.")
        return presets
    for pt_file in glob.glob(os.path.join(voices_dir, "**", "*.pt"), recursive=True):
        name = os.path.splitext(os.path.basename(pt_file))[0].lower()
        presets[name] = os.path.abspath(pt_file)
    print(f"Found {len(presets)} voice(s): {', '.join(presets.keys())}")
    return presets


voice_presets = load_voice_presets()
print("Model loaded!")


def resolve_voice_path(speaker_name):
    """Find the .pt file path for a speaker by exact or partial name match."""
    speaker_name = speaker_name.lower()
    if speaker_name in voice_presets:
        return voice_presets[speaker_name]
    for name, path in voice_presets.items():
        if speaker_name in name or name in speaker_name:
            return path
    if voice_presets:
        return next(iter(voice_presets.values()))
    return None


def load_voice(speaker_name):
    """Load voice embeddings tensor for a speaker."""
    path = resolve_voice_path(speaker_name)
    if path is None:
        return None
    return torch.load(path, map_location=DEVICE, weights_only=False)


# --- Routes ---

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

    voice_prompt = load_voice(speaker_name)
    if voice_prompt is None:
        return jsonify({"error": "No voice presets available"}), 500

    inputs = processor.process_input_with_cached_prompt(
        text=input_text,
        cached_prompt=voice_prompt,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    inputs = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in inputs.items()}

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

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    processor.save_audio(outputs.speech_outputs[0], output_path=tmp.name)

    return send_file(tmp.name, mimetype="audio/wav", as_attachment=True, download_name="speech.wav")


@app.route("/voices", methods=["GET"])
def list_voices():
    return jsonify({"voices": list(voice_presets.keys())})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001, debug=False)
