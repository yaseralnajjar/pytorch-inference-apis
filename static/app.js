const inputEl = document.getElementById("input-text");
const outputEl = document.getElementById("output");
const runBtn = document.getElementById("run-btn");
const statusEl = document.getElementById("status");
const taskButtons = document.querySelectorAll(".task-btn");

let activePrefix = taskButtons[0].dataset.prefix;
let controller = null;

taskButtons.forEach(function (btn) {
  btn.addEventListener("click", function () {
    taskButtons.forEach(function (b) { b.classList.remove("active"); });
    btn.classList.add("active");
    activePrefix = btn.dataset.prefix;
  });
});

runBtn.addEventListener("click", run);

inputEl.addEventListener("keydown", function (e) {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    run();
  }
});

async function run() {
  const rawText = inputEl.value.trim();
  if (!rawText) return;

  if (controller) controller.abort();
  controller = new AbortController();

  outputEl.textContent = "";
  runBtn.disabled = true;
  setStatus("Connecting...", "streaming");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: activePrefix + rawText, stream: true }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || `HTTP ${response.status}`);
    }

    setStatus("Streaming...", "streaming");
    await readStream(response.body);
  } catch (err) {
    if (err.name === "AbortError") return;
    outputEl.textContent = "";
    setStatus(`Error: ${err.message}`, "error");
  } finally {
    runBtn.disabled = false;
    controller = null;
  }
}

async function readStream(body) {
  const cursor = document.createElement("span");
  cursor.className = "cursor-blink";
  outputEl.appendChild(cursor);

  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6);

      if (payload === "[DONE]") {
        cursor.remove();
        setStatus("Done", "");
        return;
      }

      try {
        const { token } = JSON.parse(payload);
        outputEl.insertBefore(document.createTextNode(token), cursor);
      } catch {
        // skip malformed events
      }
    }
  }

  // Stream ended without [DONE]
  cursor.remove();
  setStatus("Done", "");
}

function setStatus(text, className) {
  statusEl.textContent = text;
  statusEl.className = `status ${className}`.trim();
}
