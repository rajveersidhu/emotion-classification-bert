"""Classify English text using the checkpoint shipped with the browser app."""

import argparse
from functools import lru_cache
from pathlib import Path

LABELS = ("Happy", "Sad", "Angry", "Neutral")
MODEL_DIR = Path(__file__).resolve().parents[1] / "docs" / "emotion-model"


@lru_cache(maxsize=2)
def onnx_model(directory):
    from onnxruntime import InferenceSession
    from tokenizers import BertWordPieceTokenizer

    tokenizer = BertWordPieceTokenizer(str(directory / "vocab.txt"), lowercase=True)
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(length=64)
    model_file = directory / "model.onnx"
    if not model_file.is_file():
        model_file = directory / "emotion.onnx"
    session = InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    return tokenizer, session


def score_emotions(text, model_path=None):
    import numpy as np

    directory = Path(model_path).resolve() if model_path else MODEL_DIR
    if not text.strip():
        raise ValueError("Enter some English text to classify.")

    if (directory / "model.onnx").is_file() or (directory / "emotion.onnx").is_file():
        tokenizer, session = onnx_model(directory)
        encoded = tokenizer.encode(text)
        logits = session.run(["logits"], {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        })[0][0]
    elif model_path:
        # Keep compatibility with full checkpoints from the original training pipeline.
        import torch
        from transformers import BertForSequenceClassification, BertTokenizer

        tokenizer = BertTokenizer.from_pretrained(directory)
        model = BertForSequenceClassification.from_pretrained(directory).eval()
        encoding = tokenizer(text, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**encoding).logits[0].numpy()
    else:
        raise FileNotFoundError(f"Could not find {directory / 'model.onnx'}.")

    weights = np.exp(logits - np.max(logits))
    return dict(zip(LABELS, map(float, weights / weights.sum())))


def predict_emotion(text, model_path=None):
    scores = score_emotions(text, model_path)
    return max(scores, key=scores.__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Text to classify. Prompts for text if omitted.")
    parser.add_argument("--scores", action="store_true", help="Show all four model scores.")
    args = parser.parse_args()
    text = args.text if args.text is not None else input("Enter text to classify emotion: ")
    try:
        scores = score_emotions(text)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Emotion: {max(scores, key=scores.__getitem__)}")
    if args.scores:
        for label, score in sorted(scores.items(), key=lambda item: -item[1]):
            print(f"{label}: {score:.1%}")


if __name__ == "__main__":
    main()
