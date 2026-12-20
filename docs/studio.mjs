const get = id => document.getElementById(id);
const input = get("text");
const run = get("classify").querySelector("button");
const status = get("status");
const exampleButtons = [...get("examples").querySelectorAll("button")];
const scoreRows = [...get("score-lines").querySelectorAll(".score")];
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const count = new Intl.NumberFormat("en");
const examples = {
  happy: "I'm so happy! We got the news today and I've been smiling ever since.",
  sad: "I miss my dog so much. I still cry every time I see his old bed.",
  angry: "I hate when people make excuses instead of doing their job.",
  neutral: "The meeting starts at three on Tuesday.",
};

let worker;
let hasLoaded = false;

function clearScores(heading) {
  get("prediction").textContent = heading;
  get("top-score").textContent = "";
  for (const row of scoreRows) {
    row.querySelector(".value").textContent = "—";
    row.querySelector("i").style.width = "0";
  }
}

function setBusy(busy) {
  run.disabled = busy;
  input.readOnly = busy;
  for (const button of exampleButtons) button.disabled = busy;
}

function showScores({ scores, truncated }) {
  hasLoaded = true;
  setBusy(false);
  const [winner, topScore] = Object.entries(scores).sort((a, b) => b[1] - a[1])[0];
  get("prediction").textContent = winner;
  get("top-score").textContent = percent.format(topScore);
  for (const row of scoreRows) {
    const value = scores[row.dataset.label];
    row.querySelector(".value").textContent = percent.format(value);
    row.querySelector("i").style.width = `${value * 100}%`;
  }
  const note = truncated ? " The model used the first 62 WordPiece tokens." : "";
  status.textContent = `Highest score: ${winner}, ${percent.format(topScore)}.${note}`;
}

function showFailure() {
  worker?.terminate();
  worker = undefined;
  hasLoaded = false;
  clearScores("Analysis unavailable");
  setBusy(false);
  status.textContent = "The model could not run. Check your connection or try a browser with WebAssembly support.";
}

function analyze() {
  const text = input.value.trim();
  if (!text) {
    input.setCustomValidity("Enter a sentence to analyze.");
    input.reportValidity();
    return;
  }

  clearScores("Analyzing…");
  setBusy(true);
  status.textContent = hasLoaded ? "Scoring text…" : "Loading the model for the first analysis…";
  try {
    if (!worker) {
      worker = new Worker(new URL("emotion-model/classifier.worker.mjs", import.meta.url), { type: "module" });
      worker.addEventListener("message", ({ data }) => data.error ? showFailure() : showScores(data));
      worker.addEventListener("error", showFailure);
    }
    worker.postMessage(text);
  } catch {
    showFailure();
  }
}

function updateCount() {
  get("count").textContent = `${input.value.length} / ${input.maxLength}`;
  input.setCustomValidity("");
}

get("classify").addEventListener("submit", event => {
  event.preventDefault();
  analyze();
});
input.addEventListener("input", () => {
  updateCount();
  clearScores("Ready to analyze");
  status.textContent = "Analyze the updated text to see its scores.";
});
for (const button of exampleButtons) {
  button.addEventListener("click", () => {
    input.value = examples[button.dataset.example];
    updateCount();
    analyze();
  });
}
updateCount();

try {
  const response = await fetch(new URL("emotion-model/evaluation.json", import.meta.url));
  if (!response.ok) throw new Error("Evaluation download failed");
  const { test } = await response.json();
  get("macro").textContent = test.macroF1.toFixed(2);
  get("accuracy").textContent = percent.format(test.accuracy);
  get("baseline").textContent = percent.format(test.majorityBaseline);
  get("test-count").textContent = `${count.format(test.examples)} held-out comments`;
  for (const { label, f1, examples } of test.byLabel) {
    const row = get("label-results").insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.append(heading);
    row.insertCell().textContent = f1.toFixed(2);
    row.insertCell().textContent = count.format(examples);
  }
  get("evaluation-status").hidden = true;
  get("evaluation-data").hidden = false;
} catch {
  get("evaluation-status").textContent = "Evaluation results could not be loaded.";
}
