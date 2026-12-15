"""The experiments reported in the README. All scores are on the official test sets."""

import numpy as np
import pandas as pd

from .data import LABELS, LANGUAGES, fingerprint, strip_diacritics
from .models import Linear, bootstrap_f1, build


def _fit(make, parts_list):
    train = pd.concat([p["train"] for p in parts_list])
    dev = pd.concat([p["dev"] for p in parts_list])
    return make().fit(train["text"].to_numpy(), train["label"].to_numpy(),
                      dev["text"].to_numpy(), dev["label"].to_numpy())


def best_linear():
    return Linear("both")


def compare_models(corpus) -> pd.DataFrame:
    """Every model on every language, with and without overlapping test tweets."""
    rows = []
    for lang, parts in corpus.items():
        test = parts["test"]
        truth, overlap = test["label"].to_numpy(), test["overlap"].to_numpy()
        for name, make in build().items():
            predicted = _fit(make, [parts]).predict(test["text"].to_numpy())
            f1, low, high = bootstrap_f1(truth, predicted, LABELS)
            fresh, fresh_low, fresh_high = bootstrap_f1(truth[~overlap], predicted[~overlap],
                                                        LABELS)
            macro = bootstrap_f1(truth[~overlap], predicted[~overlap], LABELS, 1,
                                 average="macro")[0]
            rows.append({"language": LANGUAGES[lang], "model": name, "f1": f1, "f1_lo": low,
                         "f1_hi": high, "clean_f1": fresh, "clean_lo": fresh_low,
                         "clean_hi": fresh_high, "clean_macro_f1": macro})
    return pd.DataFrame(rows)


def overlap_report(corpus) -> pd.DataFrame:
    """Size of the overlap, and accuracy on repeated versus new test tweets."""
    rows = []
    for lang, parts in corpus.items():
        test, overlap = parts["test"], parts["test"]["overlap"].to_numpy()
        known = pd.concat([parts["train"], parts["dev"]])
        labels = known.assign(key=known["tweet"].map(fingerprint)).groupby("key")["label"].agg(set)
        repeated = test[overlap]
        same = [y in labels[fingerprint(t)] for t, y in
                zip(repeated["tweet"], repeated["label"], strict=True)]
        predicted = _fit(best_linear, [parts]).predict(test["text"].to_numpy())
        right = predicted == test["label"].to_numpy()
        rows.append({"language": LANGUAGES[lang], "test_tweets": len(test),
                     "overlapping": int(overlap.sum()), "overlap_share": overlap.mean(),
                     "same_label": float(np.mean(same)) if same else np.nan,
                     "accuracy_overlapping": right[overlap].mean() if overlap.any() else np.nan,
                     "accuracy_new": right[~overlap].mean()})
    return pd.DataFrame(rows)


def transfer(corpus) -> pd.DataFrame:
    """Train on one language (or all four), test on each. Overlap removed."""
    sources = {LANGUAGES[k]: [v] for k, v in corpus.items()} | {"All four": list(corpus.values())}
    table = {}
    for source, parts_list in sources.items():
        model = _fit(best_linear, parts_list)
        for lang, parts in corpus.items():
            test = parts["test"][~parts["test"]["overlap"]]
            predicted = model.predict(test["text"].to_numpy())
            table[(source, LANGUAGES[lang])] = bootstrap_f1(
                test["label"], predicted, LABELS, 1)[0]
    return pd.Series(table).unstack().loc[list(sources), list(LANGUAGES.values())]


def diacritics(corpus) -> pd.DataFrame:
    """What happens when people type without tone marks and underdots?"""
    rows = []
    for lang in ("ibo", "yor"):
        parts = corpus[lang]
        bare = {s: f.assign(text=f["text"].map(strip_diacritics)) for s, f in parts.items()}
        both = {s: pd.concat([parts[s], bare[s]]) for s in ("train", "dev")}
        for training, source in [("as written", parts), ("stripped", bare), ("both", both)]:
            model = _fit(best_linear, [source])
            for testing, target in [("as written", parts), ("stripped", bare)]:
                test = target["test"][~parts["test"]["overlap"]]
                f1, low, high = bootstrap_f1(test["label"], model.predict(test["text"].to_numpy()),
                                             LABELS)
                rows.append({"language": LANGUAGES[lang], "training_text": training,
                             "test_text": testing, "f1": f1, "f1_lo": low, "f1_hi": high})
    return pd.DataFrame(rows)
