# Fake News Detector, and why its 99% is misleading

[![tests](https://github.com/arnavUCD/Fake-News-Detector-Project/actions/workflows/tests.yml/badge.svg)](https://github.com/arnavUCD/Fake-News-Detector-Project/actions/workflows/tests.yml)

Two classifiers, TF-IDF and DistilBERT, trained on the popular Kaggle [Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) dataset. Like most projects using it, ours scored about 99%. This repository also shows where that number comes from.

## What was wrong with the data

- **The answer is written in the text.** 98.7% of the real articles carry a "(Reuters)" dateline near the start. Among fake articles it's under 0.01%.
- **Copies leak into the test set.** 5,793 of the 44,898 articles are exact repeats, so a random split can put the same article in both training and test.

[`prepare_dataset.py`](src/prepare_dataset.py) removes datelines, publisher names, photo credits, links and headline tags such as "[VIDEO]", then drops repeats. That leaves 38,312 articles.

## Results

Accuracy on the held-out 10% test split:

| Model | Original data | Cleaned data | Error rate |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 99.6% | **98.6%** | 0.4% → 1.4% |
| DistilBERT embeddings + logistic regression | 99.5% | **99.0%** | 0.5% → 1.0% |

Full metrics: [cleaned](results/metrics_clean.json), [original](results/metrics_raw.json). DistilBERT is used as a frozen feature extractor and is not fine-tuned.

![TF-IDF confusion matrix on the cleaned test set](results/confusion_tfidf.png)

## What the model really learned

Cleaning removes the obvious shortcuts, but scores stay high because all the real articles come from one news agency. The strongest TF-IDF terms are about house style, not truth:

| Pushes toward "real" | Pushes toward "fake" |
|---|---|
| said, president donald, wednesday, tuesday, thursday, friday, monday, republican | just, read, gop, watch, president trump, obama, breaking, america |

**So this is a detector of Reuters-style writing, not of false claims.** A true story from a blog could score as fake, and a false one written like a wire report could score as real. Testing on publishers missing from the training data would be the next step.

## Run it

The TF-IDF model is included:

```bash
git clone https://github.com/arnavUCD/Fake-News-Detector-Project.git
cd Fake-News-Detector-Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/predict.py "Parliament will vote on the budget next week, the minister said on Tuesday."
```

The output is a probability and a label: likely real (0.75 and up), uncertain, or likely fake (under 0.40).

To retrain, download `Fake.csv` and `True.csv` from Kaggle into `data/`:

```bash
python src/prepare_dataset.py                  # cleaned data
python src/train.py --models tfidf             # about a minute

pip install -r requirements-distilbert.txt     # adds PyTorch
python src/train.py                            # both models

python src/prepare_dataset.py --keep-leaks     # reproduce the inflated scores
python src/train.py --data raw
```

## Test it

```bash
pip install pytest
python -m pytest
```

The tests cover data cleaning and prediction, need no dataset download, and run on every push.

## Credits

This began as an ECS 170 (Artificial Intelligence) group project at UC Davis in fall 2025, by Varun Choudhary, Aaditya Grover, Anant Katiyar, Arnav Sharma, Tanay Agrawal, Rakel Munshi, David Sahagun, Xavier Gonzalez and Janson Duong. My part was model training and performance evaluation. The [team repository](https://github.com/vcro45/Fake-News-Classification) has the original version.

The leakage audit and the pipeline here are my later work, under the [MIT license](LICENSE).
