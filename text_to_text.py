import json
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Thread
from uuid import uuid4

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

# Async batch API: in-memory store and background worker
_batch_store: dict = {}
_batch_queue: Queue = Queue()


def _batch_worker() -> None:
    """Process batch jobs from the queue. Runs in a dedicated daemon thread."""
    while True:
        batch_id = _batch_queue.get()
        batch = _batch_store.get(batch_id)
        if not batch or batch["status"] != "pending":
            continue
        batch["status"] = "in_progress"
        for req in batch["requests"]:
            input_text = req.get("text", "")
            max_length = req.get("max_length", DEFAULT_MAX_LENGTH)
            try:
                input_ids = tokenizer(input_text, return_tensors="pt").input_ids
                with torch.no_grad():
                    output_ids = model.generate(input_ids, max_length=max_length)
                output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                batch["results"].append({"input": input_text, "output": output_text})
            except Exception as e:
                batch["results"].append({"input": input_text, "error": str(e)})
            batch["completed"] = len(batch["results"])
        batch["status"] = "completed"
        batch["completed_at"] = datetime.now(timezone.utc).isoformat()


Thread(target=_batch_worker, daemon=True).start()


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


@app.route("/batch", methods=["POST"])
def create_batch():
    """
    Submit an async batch job.

    Request body:
        {"requests": [{"text": "...", "max_length": 200}, ...]}

    Returns 201 with the batch metadata. Poll GET /batch/<batch_id> for results.
    """
    data = request.get_json()

    if not data or "requests" not in data:
        return jsonify({"error": "Missing 'requests' field in request body"}), 400

    requests_list = data["requests"]
    if not isinstance(requests_list, list) or len(requests_list) == 0:
        return jsonify({"error": "'requests' must be a non-empty list"}), 400

    for i, req in enumerate(requests_list):
        if not isinstance(req, dict) or "text" not in req:
            return jsonify({"error": f"Item {i} is missing required 'text' field"}), 400

    batch_id = uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()

    _batch_store[batch_id] = {
        "batch_id": batch_id,
        "status": "pending",
        "total": len(requests_list),
        "completed": 0,
        "created_at": now,
        "completed_at": None,
        "requests": requests_list,
        "results": [],
    }

    _batch_queue.put(batch_id)

    return jsonify({
        "batch_id": batch_id,
        "status": "pending",
        "total": len(requests_list),
        "created_at": now,
    }), 201


@app.route("/batch/<batch_id>", methods=["GET"])
def get_batch(batch_id: str):
    """Poll for batch status and results."""
    batch = _batch_store.get(batch_id)

    if not batch:
        return jsonify({"error": "Batch not found"}), 404

    response = {
        "batch_id": batch["batch_id"],
        "status": batch["status"],
        "total": batch["total"],
        "completed": batch["completed"],
        "created_at": batch["created_at"],
        "completed_at": batch["completed_at"],
    }

    if batch["status"] == "completed":
        response["results"] = batch["results"]

    return jsonify(response)


@app.route("/batch", methods=["GET"])
def list_batches():
    """List all batch jobs."""
    batches = [
        {
            "batch_id": b["batch_id"],
            "status": b["status"],
            "total": b["total"],
            "completed": b["completed"],
            "created_at": b["created_at"],
            "completed_at": b["completed_at"],
        }
        for b in _batch_store.values()
    ]
    return jsonify(batches)


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
