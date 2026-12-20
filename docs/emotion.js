"use strict";

const byId = id => document.getElementById(id);
const form = byId("classify");
const input = byId("emotion-input");
const button = byId("classify-button");
const statusMessage = byId("model-status");
const display = byId("scores");
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
let worker;
let ready = false;

function message(text, error = false) {
  statusMessage.textContent = text;
  statusMessage.className = error ? "small error" : "small muted";
}

function showScores({ scores, truncated }) {
  byId("prediction").textContent = scores[0].label;
  byId("score-bars").replaceChildren(...scores.map(({ label, score }) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const name = document.createElement("span");
    const value = document.createElement("span");
    const definition = document.createElement("dd");
    const meter = document.createElement("meter");
    term.className = "bar-label";
    name.textContent = label;
    value.textContent = percent.format(score);
    term.append(name, value);
    meter.max = 1;
    meter.value = score;
    meter.setAttribute("aria-label", label);
    definition.append(meter);
    row.append(term, definition);
    return row;
  }));
  byId("truncation").hidden = !truncated;
  byId("empty-scores").hidden = true;
  display.hidden = false;
  message(`Classification complete. Highest score: ${scores[0].label}.`);
}

function setBusy(busy) {
  button.disabled = busy;
  input.readOnly = busy;
  document.querySelectorAll("[data-example]").forEach(example => { example.disabled = busy; });
}

function handleError() {
  worker?.terminate();
  worker = undefined;
  ready = false;
  setBusy(false);
  message("The model couldn’t load or run. Select Classify text to try again.", true);
}

input.addEventListener("input", () => input.setCustomValidity(""));
form.addEventListener("submit", event => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) {
    input.setCustomValidity("Enter a sentence to classify.");
    input.reportValidity();
    return;
  }
  display.hidden = true;
  byId("empty-scores").hidden = true;
  setBusy(true);
  message(ready ? "Classifying text…" : "Loading BERT for the first time…");
  try {
    if (!worker) {
      worker = new Worker("emotion-model/inference.mjs", { type: "module" });
      worker.addEventListener("error", handleError);
      worker.addEventListener("message", ({ data }) => {
        if (data.failed) {
          handleError();
        } else if (data.ready) {
          ready = true;
          message("Classifying text…");
        } else {
          setBusy(false);
          showScores(data);
        }
      });
    }
    worker.postMessage(text);
  } catch {
    handleError();
  }
});

document.querySelectorAll("[data-example]").forEach(example => {
  example.addEventListener("click", () => {
    input.value = example.dataset.example;
    input.setCustomValidity("");
    form.requestSubmit();
  });
});

fetch("emotion-model/metrics.json")
  .then(response => {
    if (!response.ok) throw new Error("Evaluation results unavailable.");
    return response.json();
  })
  .then(({ test }) => {
    byId("accuracy").textContent = percent.format(test.accuracy);
    byId("macro-f1").textContent = test.macroF1.toFixed(2);
    byId("test-count").textContent = test.samples.toLocaleString("en");
    const labels = ["Happy", "Sad", "Angry", "Neutral"];
    const rowTotals = test.confusion.map(row => row.reduce((sum, count) => sum + count, 0));
    byId("label-results").replaceChildren(...labels.map((label, index) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      const result = document.createElement("span");
      const predictions = test.confusion.reduce((sum, counts) => sum + counts[index], 0);
      const f1 = 2 * test.confusion[index][index] / (rowTotals[index] + predictions);
      name.textContent = label;
      result.textContent = `F1 ${f1.toFixed(2)} · ${rowTotals[index]} examples`;
      row.append(name, result);
      return row;
    }));
    byId("baseline").textContent = `Neutral is ${percent.format(rowTotals[3] / test.samples)} of the test set. An always-neutral classifier reaches that same accuracy.`;
    byId("evaluation-stats").hidden = false;
    byId("model-notes").hidden = false;
  })
  .catch(() => {});
