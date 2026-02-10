import io

import torch
from flask import Flask, request, jsonify, send_file
from diffusers import AutoPipelineForText2Image

app = Flask(__name__)

# Detect device and dtype
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
    VARIANT = "fp16"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16
    VARIANT = "fp16"
else:
    DEVICE = "cpu"
    DTYPE = torch.float32
    VARIANT = None

# Load SD-Turbo model (distilled Stable Diffusion 2.1 for single-step generation)
print(f"Loading model on {DEVICE}... (this may take a moment on first run)")
model_name = "stabilityai/sd-turbo"

load_kwargs = {"torch_dtype": DTYPE}
if VARIANT:
    load_kwargs["variant"] = VARIANT

pipe = AutoPipelineForText2Image.from_pretrained(model_name, **load_kwargs)
pipe.to(DEVICE)
print("Model loaded!")


@app.route("/generate", methods=["POST"])
def generate():
    """
    Text-to-image generation endpoint.

    Send a JSON body like:
        curl -X POST http://localhost:8004/generate \
            -H "Content-Type: application/json" \
            -d '{"prompt": "A cinematic shot of a baby racoon wearing an intricate italian priest robe."}' \
            --output image.png

    Optional parameters:
        - num_steps: number of inference steps (default: 1, SD-Turbo is optimized for 1-4)
        - seed: random seed for reproducibility

    Returns a PNG image.
    """
    data = request.get_json()

    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt' field in request body"}), 400

    prompt = data["prompt"]
    num_steps = data.get("num_steps", 1)
    seed = data.get("seed")

    generator = torch.Generator(device=DEVICE).manual_seed(seed) if seed is not None else None

    # Run inference — SD-Turbo does not use guidance_scale or negative_prompt
    image = pipe(
        prompt=prompt,
        num_inference_steps=num_steps,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]

    # Encode image to PNG in memory
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    return send_file(buf, mimetype="image/png", as_attachment=True, download_name="image.png")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8004, debug=False)
