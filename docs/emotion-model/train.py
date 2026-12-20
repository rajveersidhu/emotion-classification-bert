"""Fine-tune compact BERT for the four-class portfolio demo."""

import argparse
import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForSequenceClassification, BertTokenizerFast

LABELS = ("Happy", "Sad", "Angry", "Neutral")
# GoEmotions labels in the order used by the classification head.
LABEL_MAP = {"17": 0, "25": 1, "2": 2, "27": 3}
LENGTH = 64


def read_split(path, tokenizer, limit=None):
    buckets = [[] for _ in LABELS]
    with path.open(encoding="utf-8", newline="") as source:
        for text, label, _ in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE):
            if label in LABEL_MAP:
                buckets[LABEL_MAP[label]].append(text)
    rng = random.Random(42)
    examples = []
    for label, texts in enumerate(buckets):
        rng.shuffle(texts)
        examples.extend((text, label) for text in texts[:limit])
    texts, labels = zip(*examples)
    encoded = tokenizer(list(texts), max_length=LENGTH, padding="max_length",
                        truncation=True, return_tensors="pt")
    return TensorDataset(encoded.input_ids, encoded.attention_mask, torch.tensor(labels))


def evaluate(predict, dataset, batch_size=64):
    counts = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.int64)
    with torch.inference_mode():
        for ids, mask, labels in DataLoader(dataset, batch_size=batch_size):
            predictions = predict(ids, mask)
            counts += torch.bincount(labels * len(LABELS) + predictions,
                                     minlength=len(LABELS) ** 2).reshape(counts.shape)
    correct = counts.diag()
    f1 = (2 * correct / (counts.sum(dim=0) + counts.sum(dim=1)).clamp_min(1)).mean()
    return {
        "samples": int(counts.sum()),
        "accuracy": round(float(correct.sum() / counts.sum()), 4),
        "macroF1": round(float(f1), 4),
        "confusion": counts.tolist(),
    }


class InferenceModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Local compact BERT config, vocabulary and weights")
    parser.add_argument("data", type=Path, help="Directory with train.tsv, dev.tsv and test.tsv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer = BertTokenizerFast.from_pretrained(args.base)
    model = BertForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), attn_implementation="eager",
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )
    train = read_split(args.data / "train.tsv", tokenizer, limit=1500)
    dev = read_split(args.data / "dev.tsv", tokenizer)
    test = read_split(args.data / "test.tsv", tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00008)
    best_metrics = {"macroF1": -1}
    best_weights = None
    for epoch in range(args.epochs):
        model.train()
        for ids, mask, labels in DataLoader(train, batch_size=48, shuffle=True):
            optimizer.zero_grad()
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            optimizer.step()
        model.eval()
        metrics = evaluate(lambda ids, mask: model(input_ids=ids, attention_mask=mask).logits.argmax(dim=-1), dev)
        print(f"Epoch {epoch + 1} validation: {metrics}", flush=True)
        if metrics["macroF1"] > best_metrics["macroF1"]:
            best_metrics = metrics
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_weights)
    tokenizer.save_pretrained(args.output)
    ids, mask, _ = train[0]
    path = args.output / "emotion.onnx"
    with TemporaryDirectory() as temporary:
        uncompressed = Path(temporary) / "emotion-fp32.onnx"
        torch.onnx.export(InferenceModel(model).eval(), (ids.unsqueeze(0), mask.unsqueeze(0)),
                          uncompressed, input_names=["input_ids", "attention_mask"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        quantize_dynamic(uncompressed, path, weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gather"])
    onnx.checker.check_model(str(path))

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def predict_export(ids, mask):
        logits = session.run(["logits"], {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[0]
        return torch.from_numpy(logits.argmax(axis=-1))

    report = {"train": len(train), "validation": best_metrics, "test": evaluate(predict_export, test, batch_size=1)}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Held-out test: {report['test']}", flush=True)


if __name__ == "__main__":
    main()
