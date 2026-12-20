# Browser emotion model

The classifier fine-tunes Google's [pretrained, uncased BERT with two layers and 128 hidden units](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2). Happy, Sad, Angry, and Neutral correspond to joy, sadness, anger, and neutral in [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions/data).

## Reproduce

The training environment used Python 3.13, PyTorch 2.16.0, Transformers 4.51.3, NumPy 2.5.5, ONNX 1.24.0, and ONNX Runtime 1.22.0. The browser and CLI inference use ONNX Runtime 1.22.0.

1. Place `config.json`, `model.safetensors`, and `vocab.txt` from the base model in `bert-base/`.
2. Place the GoEmotions `train.tsv`, `dev.tsv`, and `test.tsv` splits in `goemotions/`.
3. From the repository root, run:

```sh
python docs/emotion-model/train.py bert-base goemotions model-out --epochs 6
```

The script fine-tunes with a fixed seed and defaults to CPU. Use `--device mps` to run training with Apple Metal. It keeps single-label examples, limits Neutral to 2,400 training examples, and selects the epoch with the highest validation macro F1. It then exports the selected model, dynamically quantizes it to int8, and scores the exported model against the held-out test split. The output directory contains `model.onnx`, `vocab.txt`, and `evaluation.json`. The evaluation confusion matrix has true labels in rows and predictions in columns, in the reported label order.

The browser loads the shipped model and vocabulary into a Web Worker using the bundled ONNX Runtime Web and WebAssembly. The exported model expects 64 input positions, including the opening and closing special tokens. The BERT model is distributed under [Apache 2.0](BERT-LICENSE.txt). Runtime license and third-party notices are included in [runtime/](runtime/).
