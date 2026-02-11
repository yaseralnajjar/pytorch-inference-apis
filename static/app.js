const inputEl = document.getElementById("input-text");
const outputEl = document.getElementById("output");
const runBtn = document.getElementById("run-btn");
const statusEl = document.getElementById("status");
const taskButtons = document.querySelectorAll(".task-btn");

let activePrefix = taskButtons[0].dataset.prefix;
let controller = null; // AbortController for in-flight requests

// --- Task button selection ---
taskButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    taskButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activePrefix = btn.dataset.prefix;
  });
});

// --- Run button ---
runBtn.addEventListener("click", run);

// Allow Ctrl+Enter / Cmd+Enter to submit
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
    e.preventDefault();
    run();
  }
});

async function run() {
  const rawText = inputEl.value.trim();
  if (!rawText) return;

  // Abort any previous request
  if (controller) controller.abort();
  controller = new AbortController();

  const text = activePrefix + rawText;

  // Reset UI
  outputEl.textContent = "";
  runBtn.disabled = true;
  setStatus("Connecting...", "streaming");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, stream: true }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || `HTTP ${response.status}`);
    }

    setStatus("Streaming...", "streaming");
    const cursor = document.createElement("span");
    cursor.className = "cursor-blink";
    outputEl.appendChild(cursor);

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      // Keep the last (possibly incomplete) line in the buffer
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6);

        if (payload === "[DONE]") {
          cursor.remove();
          setStatus("Done", "");
          runBtn.disabled = false;
          return;
        }

        try {
          const { token } = JSON.parse(payload);
          // Insert token text before the blinking cursor
          outputEl.insertBefore(document.createTextNode(token), cursor);
        } catch {
          // skip malformed events
        }
      }
    }

    // Stream ended without [DONE] (edge case)
    cursor.remove();
    setStatus("Done", "");
  } catch (err) {
    if (err.name === "AbortError") return;
    outputEl.textContent = "";
    setStatus(`Error: ${err.message}`, "error");
  } finally {
    runBtn.disabled = false;
    controller = null;
  }
}

function setStatus(text, className) {
  statusEl.textContent = text;
  statusEl.className = "status" + (className ? ` ${className}` : "");
}
