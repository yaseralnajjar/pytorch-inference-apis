import io

import torch
from PIL import Image
from flask import Flask, request, jsonify
from transformers import BlipProcessor, BlipForConditionalGeneration

app = Flask(__name__)

# Load BLIP image captioning model (~990MB)
print("Loading model... (this may take a moment on first run)")
model_name = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(model_name)
model = BlipForConditionalGeneration.from_pretrained(model_name)
model.eval()
print("Model loaded!")


@app.route("/caption", methods=["POST"])
def caption():
    """
    Image-to-text captioning endpoint.

    Send an image file as multipart form data:
        curl -X POST http://localhost:8003/caption -F "file=@photo.jpg"

    Optional: conditional captioning with a text prompt:
        curl -X POST http://localhost:8003/caption -F "file=@photo.jpg" -F "prompt=a photography of"

    Returns JSON with the generated caption.
    """
    if "file" not in request.files:
        return jsonify({"error": "Missing 'file' in request. Send an image as multipart form data."}), 400

    # Read image from the upload buffer directly
    image = Image.open(io.BytesIO(request.files["file"].read())).convert("RGB")

    # Optional text prompt enables conditional captioning
    prompt = request.form.get("prompt")
    inputs = processor(image, prompt, return_tensors="pt")

    # Run inference
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=100)

    # Decode output tokens back to text
    caption_text = processor.decode(output_ids[0], skip_special_tokens=True)

    return jsonify({"caption": caption_text.strip()})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8003, debug=False)
