import json
from pathlib import Path
from threading import Thread

import torch
from flask import Flask, Response, jsonify, request, send_from_directory
from transformers import T5ForConditionalGeneration, T5Tokenizer, TextIteratorStreamer

MODEL_NAME = "t5-small"
DEFAULT_MAX_LENGTH = 200
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR))

# Load a small text-to-text model (T5-small: ~240MB)
# This model can do translation, summarization, Q&A, etc.
print("Loading model... (this may take a moment on first run)")
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
model.eval()
print("Model loaded!")


def _generate_stream(input_text: str, max_length: int):
    """Generator that yields SSE events as tokens are produced by the model."""
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    # Run generation in a separate thread so the streamer can yield tokens
    thread = Thread(
        target=model.generate,
        kwargs={"input_ids": input_ids, "max_length": max_length, "streamer": streamer},
    )
    thread.start()

    for token_text in streamer:
        if token_text:
            yield f"data: {json.dumps({'token': token_text})}\n\n"

    yield "data: [DONE]\n\n"
    thread.join()


def _sse_response(input_text: str, max_length: int) -> Response:
    """Wrap the streaming generator in a proper SSE response."""
    return Response(
        _generate_stream(input_text, max_length),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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

    Optional fields:
        - "max_length": max output tokens (default 200)
        - "stream": if true, returns a Server-Sent Events stream of tokens
    """
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    input_text = data["text"]
    max_length = data.get("max_length", DEFAULT_MAX_LENGTH)

    if data.get("stream"):
        return _sse_response(input_text, max_length)

    input_ids = tokenizer(input_text, return_tensors="pt").input_ids

    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=max_length)

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return jsonify({"input": input_text, "output": output_text})


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
