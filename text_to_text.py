from flask import Flask, request, jsonify
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

app = Flask(__name__)

# Load a small text-to-text model (T5-small: ~240MB)
# This model can do translation, summarization, Q&A, etc.
print("Loading model... (this may take a moment on first run)")
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)
model.eval()  # set to inference mode
print("Model loaded!")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Text-to-text prediction endpoint.

    Send a JSON body like:
        {"text": "translate English to French: Hello, how are you?"}
        {"text": "summarize: The quick brown fox jumped over the lazy dog. The dog was not amused."}

    T5 uses task prefixes:
        - "translate English to French: ..."
        - "translate English to German: ..."
        - "summarize: ..."
    """
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    input_text = data["text"]
    max_length = data.get("max_length", 200)

    # Tokenize input
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids

    # Run inference (no gradient computation needed)
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=max_length)

    # Decode output tokens back to text
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return jsonify({
        "input": input_text,
        "output": output_text,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
