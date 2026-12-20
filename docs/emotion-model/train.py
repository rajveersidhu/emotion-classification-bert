"""Train and export the four-label browser classifier from the GoEmotions splits."""

import argparse
import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForSequenceClassification, BertTokenizerFast

LABELS = ("Happy", "Sad", "Angry", "Neutral")
SOURCE_LABELS = ("17", "25", "2", "27")
TOKEN_LIMIT = 64


def examples(path, train=False):
    """Keep unambiguous single-label texts and group training examples by class."""
    categories = {label: [] for label in SOURCE_LABELS}
    with path.open(encoding="utf-8", newline="") as file:
        for text, labels, _ in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            if labels in categories:
                categories[labels].append(text)
    rng = random.Random(71)
    result = []
    for index, label in enumerate(SOURCE_LABELS):
        texts = categories[label]
        if train:
            rng.shuffle(texts)
            if label == "27":
                texts = texts[:2400]
        result.extend((text, index) for text in texts)
    return result


def dataset(tokenizer, rows):
    texts, labels = zip(*rows)
    tokens = tokenizer(list(texts), max_length=TOKEN_LIMIT, truncation=True,
                       padding="max_length", return_tensors="pt")
    return TensorDataset(tokens.input_ids, tokens.attention_mask, torch.tensor(labels))


def score(matrix):
    hits = np.diag(matrix)
    precision = hits / np.maximum(matrix.sum(axis=0), 1)
    recall = hits / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-10)
    return {
        "examples": int(matrix.sum()),
        "accuracy": round(float(hits.sum() / matrix.sum()), 5),
        "macroF1": round(float(f1.mean()), 5),
        "majorityBaseline": round(float(matrix.sum(axis=1).max() / matrix.sum()), 5),
        "labels": list(LABELS),
        "matrix": matrix.tolist(),
        "byLabel": [
            {"label": label, "f1": round(float(f1[index]), 5), "examples": int(matrix[index].sum())}
            for index, label in enumerate(LABELS)
        ],
    }


def validation(model, batches, device):
    matrix = np.zeros((4, 4), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for ids, masks, labels in batches:
            cutoff = int(masks.sum(dim=1).max())
            logits = model(input_ids=ids[:, :cutoff].to(device), attention_mask=masks[:, :cutoff].to(device)).logits
            np.add.at(matrix, (labels.numpy(), logits.argmax(dim=1).cpu().numpy()), 1)
    return score(matrix)


class ExportModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.classifier = model

    def forward(self, input_ids, attention_mask):
        return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--epochs", type=int, default=5)
    cli.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = cli.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(71)
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = BertTokenizerFast(vocab_file=str(args.base / "vocab.txt"))
    train = dataset(tokenizer, examples(args.data / "train.tsv", train=True))
    dev = dataset(tokenizer, examples(args.data / "dev.tsv"))
    model = BertForSequenceClassification.from_pretrained(args.base, num_labels=4,
              id2label=dict(enumerate(LABELS)), label2id={key: i for i, key in enumerate(LABELS)},
              attn_implementation="eager").to(args.device)
    batches = DataLoader(train, batch_size=48, shuffle=True)
    dev_batches = DataLoader(dev, batch_size=96)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00008, weight_decay=0.01)
    loss_function = torch.nn.CrossEntropyLoss(label_smoothing=0.035)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.00008,
                    total_steps=len(batches) * args.epochs, pct_start=0.12)
    best, best_weights = None, None

    for epoch in range(args.epochs):
        model.train()
        for ids, masks, labels in batches:
            cutoff = int(masks.sum(dim=1).max())
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=ids[:, :cutoff].to(args.device),
                           attention_mask=masks[:, :cutoff].to(args.device)).logits
            loss = loss_function(logits, labels.to(args.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        metrics = validation(model, dev_batches, args.device)
        print(f"Epoch {epoch + 1}: validation macro F1 {metrics['macroF1']:.4f}, accuracy {metrics['accuracy']:.4f}", flush=True)
        if best is None or metrics["macroF1"] > best["macroF1"]:
            best = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.cpu()
    model.load_state_dict(best_weights)
    model.eval()
    path = args.out / "model.onnx"
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "unquantized.onnx"
        ids, masks, _ = train[0]
        torch.onnx.export(ExportModel(model), (ids[None, :], masks[None, :]),
            source, input_names=["input_ids", "attention_mask"], output_names=["logits"],
            opset_version=17, dynamo=False)
        quantize_dynamic(source, path, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    test = dataset(tokenizer, examples(args.data / "test.tsv"))
    matrix = np.zeros((4, 4), dtype=np.int64)
    for ids, masks, label in test:
        prediction = session.run(["logits"], {"input_ids": ids[None, :].numpy(),
                    "attention_mask": masks[None, :].numpy()})[0].argmax()
        matrix[int(label), prediction] += 1
    results = {"trainExamples": len(train), "validation": best, "test": score(matrix), "maxTokens": TOKEN_LIMIT}
    (args.out / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out / "vocab.txt").write_bytes((args.base / "vocab.txt").read_bytes())
    print(json.dumps(results["test"]), flush=True)


if __name__ == "__main__":
    main()
