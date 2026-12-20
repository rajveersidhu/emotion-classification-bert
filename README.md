# Emotion Classification with BERT

[Open the standalone classifier](https://rajveersidhu.github.io/emotion-classification-bert/).

Explore how a compact BERT model scores short English text across Happy, Sad, Angry, and Neutral. The model runs in a browser worker. The site downloads the model on the first analysis and keeps your text in the browser.

## Run locally

From the repository root, start a local server and open [port 8000](http://127.0.0.1:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

The command-line interface loads the same exported model. Install the inference dependencies in a Python virtual environment, then try a sentence.

```sh
python -m pip install -r requirements-inference.txt
python src/predict.py --scores "I'm so happy! We got the news today and I've been smiling ever since."
```

## Evaluation

The published int8 ONNX model achieved 0.67 macro F1 and 84.9% accuracy on 1,932 held-out GoEmotions comments. Always predicting Neutral achieves 83.1% accuracy on this split. F1 was 0.68 for Happy, 0.57 for Sad, 0.52 for Angry, and 0.91 for Neutral.

The model recognizes four categories of English text and scores the first 62 WordPiece tokens. It can misread sarcasm, mixed emotions, and context that the text does not provide. See the [model documentation](docs/emotion-model/README.md) for the training and export process and the [evaluation data](docs/emotion-model/evaluation.json) for the full results.

The earlier training scripts and notebook remain available in `src/` and `notebooks/`.
