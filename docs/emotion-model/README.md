# Browser emotion classifier

The demo extends the portfolio’s [original four-label BERT project](https://github.com/rajveersidhu/emotion-classification-bert). It uses a newly fine-tuned checkpoint based on Google's [uncased BERT with two layers and 128 hidden units](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2). It preserves the four labels from the original project. Inputs are limited to English and 62 WordPiece tokens, plus the two special tokens.

## Reproduce the checkpoint

Use Python 3.13 with PyTorch 2.16, Transformers 4.51.3, ONNX 1.24, and ONNX Runtime 1.22.

1. Put `config.json`, `model.safetensors`, and `vocab.txt` from the base model in a directory named `bert-base`.
2. Put `train.tsv`, `dev.tsv`, and `test.tsv` from the [GoEmotions data directory](https://github.com/google-research/google-research/tree/master/goemotions/data) in a directory named `goemotions`.
3. Run `python train.py bert-base goemotions model-out`.

The head labels map to the GoEmotions labels joy, sadness, anger, and neutral. Training uses up to 1,500 single-label examples per class. The validation split determines which epoch to export by macro F1. The test set is held out and scored against the exported int8 ONNX model. In `metrics.json`, confusion matrix rows are true labels and columns are predicted labels, both ordered Happy, Sad, Angry, Neutral.

The browser loads the exported ONNX model in a Web Worker with ONNX Runtime Web 1.22.0. The model, vocabulary, JavaScript, and WebAssembly are served with the portfolio. Text stays in the worker. The compact BERT weights are distributed under Apache 2.0. See `BERT-LICENSE.txt` and the runtime notices under `runtime/`.
