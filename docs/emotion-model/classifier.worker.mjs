import { env, InferenceSession, Tensor } from "./runtime/ort.wasm.min.mjs";
import { encode } from "./tokenizer.mjs";

env.wasm.numThreads = 1;
env.wasm.wasmPaths = new URL("runtime/", import.meta.url).href;

const labels = ["Happy", "Sad", "Angry", "Neutral"];
const tokenLimit = 64;
let model;

async function loadVocabulary() {
  const response = await fetch(new URL("vocab.txt", import.meta.url));
  if (!response.ok) throw new Error("Vocabulary download failed");
  const words = (await response.text()).trimEnd().split(/\r?\n/u);
  return new Map(words.map((word, index) => [word, index]));
}

function loadModel() {
  model ??= Promise.all([
    loadVocabulary(),
    InferenceSession.create(new URL("model.onnx", import.meta.url).href, {
      executionProviders: ["wasm"],
    }),
  ]).catch(error => {
    model = undefined;
    throw error;
  });
  return model;
}

self.addEventListener("message", async ({ data: text }) => {
  try {
    const [vocabulary, session] = await loadModel();
    const { input, attention, truncated } = encode(text, vocabulary, tokenLimit);
    const shape = [1, tokenLimit];
    const { logits } = await session.run({
      input_ids: new Tensor("int64", input, shape),
      attention_mask: new Tensor("int64", attention, shape),
    });
    const peak = Math.max(...logits.data);
    const weights = Array.from(logits.data, value => Math.exp(value - peak));
    const sum = weights.reduce((total, value) => total + value, 0);
    const scores = Object.fromEntries(labels.map((label, index) => [label, weights[index] / sum]));
    self.postMessage({ scores, truncated });
  } catch (error) {
    console.error("Emotion classifier", error);
    self.postMessage({ error: true });
  }
});
