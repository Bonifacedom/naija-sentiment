"""A small neural text classifier written directly in NumPy.

Each tweet is the average of learned vectors for its words and character
n-grams (as in fastText), followed by a ReLU layer and a softmax:

    h = X E,   a = relu(h W1 + b1),   p = softmax(a W2 + b2)

X is a sparse, row-normalised matrix of hashed n-gram counts. Gradients are
derived by hand and checked numerically in the tests.
"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score


def ngrams(text: str) -> list[str]:
    """Whole words plus their character 3- to 5-grams, with word boundaries."""
    out = []
    for word in text.split():
        padded = f"<{word}>"
        out.append(padded)
        out += [padded[i:i + n] for n in (3, 4, 5) for i in range(len(padded) - n + 1)
                if n < len(padded)]
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SubwordNet:
    def __init__(self, dim=64, hidden=64, buckets=2**17, rate=0.05, dropout=0.3, decay=1e-5,
                 batch=64, epochs=25, patience=4, seed=0):
        self.dim, self.hidden, self.buckets = dim, hidden, buckets
        self.rate, self.dropout, self.decay = rate, dropout, decay
        self.batch, self.epochs, self.patience, self.seed = batch, epochs, patience, seed
        self.vectorizer = HashingVectorizer(analyzer=ngrams, n_features=buckets, norm="l1",
                                            alternate_sign=False, dtype=np.float64)

    def _init(self, classes):
        rng = np.random.default_rng(self.seed)
        self.p = {
            "E": rng.normal(0, 0.1, (self.buckets, self.dim)),
            "W1": rng.normal(0, np.sqrt(2 / self.dim), (self.dim, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.normal(0, np.sqrt(1 / self.hidden), (self.hidden, classes)),
            "b2": np.zeros(classes),
        }
        return rng

    def loss_and_gradients(self, x, y, mask=None):
        """Mean cross-entropy and gradients. E's gradient covers `touched` rows only."""
        p, n = self.p, x.shape[0]
        touched = np.unique(x.indices)
        x = x[:, touched]
        h = x @ p["E"][touched]
        z1 = h @ p["W1"] + p["b1"]
        a = np.maximum(z1, 0)
        if mask is not None:
            a = a * mask
        probability = softmax(a @ p["W2"] + p["b2"])
        loss = -np.log(probability[np.arange(n), y] + 1e-12).mean()

        d2 = probability
        d2[np.arange(n), y] -= 1
        d2 /= n
        d1 = d2 @ p["W2"].T * (z1 > 0)
        if mask is not None:
            d1 = d1 * mask
        g = {"W2": a.T @ d2, "b2": d2.sum(0), "W1": h.T @ d1, "b1": d1.sum(0),
             "E": x.T @ (d1 @ p["W1"].T)}
        return loss, g, touched

    def fit(self, texts, labels, dev_texts, dev_labels):
        """Adagrad with early stopping on the development set."""
        self.classes_ = np.unique(labels)
        y = np.searchsorted(self.classes_, labels)
        x, x_dev = self.vectorizer.transform(texts), self.vectorizer.transform(dev_texts)
        rng = self._init(len(self.classes_))
        cache = {k: np.full_like(v, 1e-8) for k, v in self.p.items()}
        best, best_params, waited = -1.0, None, 0
        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), self.batch):
                pick = order[start:start + self.batch]
                keep = 1 - self.dropout
                mask = (rng.random((len(pick), self.hidden)) < keep) / keep
                _, g, rows = self.loss_and_gradients(x[pick], y[pick], mask)
                for k, grad in g.items():
                    # Only rows present in the batch change, which keeps steps cheap.
                    where = rows if k == "E" else slice(None)
                    grad = grad + self.decay * self.p[k][where]
                    cache[k][where] += grad**2
                    self.p[k][where] -= self.rate * grad / np.sqrt(cache[k][where])
            score = f1_score(dev_labels, self._predict(x_dev), average="weighted")
            if score > best:
                best, waited = score, 0
                best_params = {k: v.copy() for k, v in self.p.items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.p, self.dev_score = best_params, best
        return self

    def _predict(self, x):
        a = np.maximum((x @ self.p["E"]) @ self.p["W1"] + self.p["b1"], 0)
        return self.classes_[np.argmax(a @ self.p["W2"] + self.p["b2"], axis=1)]

    def predict(self, texts):
        return self._predict(self.vectorizer.transform(texts))
