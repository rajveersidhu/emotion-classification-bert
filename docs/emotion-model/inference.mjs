import { env, InferenceSession, Tensor } from "./runtime/ort.wasm.min.mjs";
import { encode } from "./wordpiece.mjs";

const labels = ["Happy", "Sad", "Angry", "Neutral"];
const length = 64;
env.wasm.numThreads = 1;
env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
let loading;

function loadModel() {
  loading ??= Promise.all([
    fetch(new URL("vocab.txt", import.meta.url)).then(response => {
      if (!response.ok) throw new Error("BERT vocabulary could not be loaded.");
      return response.text();
    }),
    InferenceSession.create(new URL("emotion.onnx", import.meta.url).href, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    }),
  ]).then(([words, session]) => ({
    vocabulary: new Map(words.trimEnd().split(/\r?\n/).map((word, index) => [word, index])),
    session,
  })).catch(error => {
    loading = undefined;
    throw error;
  });
  return loading;
}

self.addEventListener("message", async ({ data }) => {
  try {
    const { vocabulary, session } = await loadModel();
    self.postMessage({ ready: true });
    const { ids, attention, truncated } = encode(data, vocabulary, length);
    const output = await session.run({
      input_ids: new Tensor("int64", ids, [1, length]),
      attention_mask: new Tensor("int64", attention, [1, length]),
    });
    const logits = Array.from(output.logits.data);
    const highest = Math.max(...logits);
    const exps = logits.map(logit => Math.exp(logit - highest));
    const denominator = exps.reduce((sum, value) => sum + value, 0);
    const scores = labels.map((label, index) => ({ label, score: exps[index] / denominator }));
    scores.sort((first, second) => second.score - first.score);
    self.postMessage({ scores, truncated });
  } catch (error) {
    console.error(error);
    self.postMessage({ failed: true });
  }
});
