# Emotion Classification with BERT

[Open the standalone classifier](https://rajveersidhu.github.io/emotion-classification-bert/).

Enter a short English sentence or choose an example to explore four labels: Happy, Sad, Angry, and Neutral. The app runs a fine-tuned, quantized BERT model in a browser worker and shows the model’s scores for every label. The text stays on the device. After the first download, predictions reuse the model in the open page.

## Run independently

Use `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs` and open `http://127.0.0.1:8000/`. The runtime, trained model, and vocabulary ship with the app. The browser requires WebAssembly and Web Workers.

The held-out test set contains 1,932 examples. The published model scored 82.0% accuracy and 0.65 macro F1. Neutral makes up 83.1% of the test set, so the app reports macro F1, each label’s F1, and the always-neutral accuracy baseline. See the [training and evaluation notes](docs/emotion-model/README.md) for the data split, export, and reproducibility instructions.

The CLI uses the same shipped checkpoint. Install `requirements-inference.txt` with Python 3.11–3.13, then run:

```sh
python src/predict.py --scores "I finally finished the project and I'm so happy with how it turned out!"
```

The earlier training scripts and notebook are preserved in `src/` and `notebooks/`. The standalone model is trained with `docs/emotion-model/train.py`.
