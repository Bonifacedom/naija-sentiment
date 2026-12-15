"""Classifiers with one interface: fit(train, train_y, dev, dev_y), predict(texts)."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion

from .subword_net import SubwordNet

TOKEN = r"<\w+>|\w[\w'’]*|[^\w\s]"  # words, masks, and single symbols such as emoji


class Majority:
    def fit(self, x, y, dev_x=None, dev_y=None):
        self.model = DummyClassifier(strategy="most_frequent").fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict(x)


class Linear:
    """TF-IDF and logistic regression; regularisation is chosen on dev data."""

    def __init__(self, features: str, strengths=(0.5, 2.0, 8.0)):
        words = TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=2,
                                sublinear_tf=True)
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                sublinear_tf=True)
        parts = {"words": [("words", words)], "characters": [("characters", chars)],
                 "both": [("words", words), ("characters", chars)]}[features]
        self.vectorizer, self.strengths = FeatureUnion(parts), strengths

    def fit(self, x, y, dev_x, dev_y):
        matrix, dev = self.vectorizer.fit_transform(x), self.vectorizer.transform(dev_x)
        best = -1.0
        for c in self.strengths:
            model = LogisticRegression(C=c, max_iter=1000).fit(matrix, y)
            score = f1_score(dev_y, model.predict(dev), average="weighted")
            if score > best:
                best, self.model, self.strength = score, model, c
        return self

    def predict(self, x):
        return self.model.predict(self.vectorizer.transform(x))


def build() -> dict:
    return {
        "Majority class": Majority,
        "Words": lambda: Linear("words"),
        "Characters": lambda: Linear("characters"),
        "Words + characters": lambda: Linear("both"),
        "Subword neural net": SubwordNet,
    }


def bootstrap_f1(truth, predicted, labels, draws=1000, seed=0, average="weighted"):
    """Weighted or macro F1 with a 95% interval, resampling test tweets."""
    codes = {label: i for i, label in enumerate(labels)}
    t = np.array([codes[v] for v in truth])
    p = np.array([codes[v] for v in predicted])
    k = len(labels)

    def score(index):
        c = np.bincount(t[index] * k + p[index], minlength=k * k).reshape(k, k)
        support, denominator = c.sum(1), c.sum(0) + c.sum(1)
        f1 = np.divide(2 * np.diag(c), denominator, out=np.zeros(k), where=denominator > 0)
        if average == "weighted":
            return float((f1 * support).sum() / support.sum())
        return float(f1[denominator > 0].mean())

    rng = np.random.default_rng(seed)
    everything = np.arange(len(t))
    boot = [score(rng.integers(0, len(t), len(t))) for _ in range(draws)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return score(everything), float(low), float(high)
