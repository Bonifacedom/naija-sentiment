import unicodedata

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from sentiment import data
from sentiment.models import bootstrap_f1, build
from sentiment.subword_net import SubwordNet, ngrams

GOOD = ["ó dára gan ni", "dáadáa ni o dára", "mo fẹ́ràn rẹ̀ dára", "inú mi dùn dára"]
BAD = ["burú jáì ni", "ó burú gan", "mo kórìíra burú", "kò dára burú jáì"]
TEXTS = np.array((GOOD + BAD) * 10)
Y = np.array((["positive"] * 4 + ["negative"] * 4) * 10)


def test_clean_unifies_unicode_and_masks_identity():
    composed, decomposed = (unicodedata.normalize(f, "Ọjọ́ @Ada https://t.co/x") for f in
                            ("NFC", "NFD"))
    assert composed != decomposed
    assert data.clean(composed) == data.clean(decomposed) == "ọjọ́ <user> <url>"


def test_strip_diacritics():
    assert data.strip_diacritics("ọjọ́ Ṣé ńkọ́") == "ojo Se nko"


def test_overlap_ignores_case_and_punctuation():
    train = pd.DataFrame({"tweet": ["How far, my guy!"]})
    dev = pd.DataFrame({"tweet": ["E don do"]})
    test = pd.DataFrame({"tweet": ["how far my guy", "e don do...", "new one"]})
    assert data.mark_overlap(train, dev, test).tolist() == [True, True, False]


def test_ngrams_keep_word_boundaries():
    assert ngrams("dara")[:4] == ["<dara>", "<da", "dar", "ara"]


def test_gradients_match_finite_differences():
    net = SubwordNet(dim=5, hidden=6, buckets=256, seed=3)
    net._init(3)
    x = net.vectorizer.transform(["ó dára gan", "burú jáì", "mo wà"])
    y = np.array([0, 1, 2])
    mask = np.array([[1, 0, 1, 1, 1, 1], [1] * 6, [0, 1, 1, 1, 1, 1]]) / 0.8
    _, g, touched = net.loss_and_gradients(x, y, mask)
    rng, step = np.random.default_rng(0), 1e-6
    for name, gradient in g.items():
        for _ in range(12):
            at = tuple(int(rng.integers(s)) for s in gradient.shape)
            where = (int(touched[at[0]]), at[1]) if name == "E" else at
            original = net.p[name][where]
            net.p[name][where] = original + step
            up = net.loss_and_gradients(x, y, mask)[0]
            net.p[name][where] = original - step
            down = net.loss_and_gradients(x, y, mask)[0]
            net.p[name][where] = original
            assert gradient[at] == pytest.approx((up - down) / (2 * step), abs=1e-6)


@pytest.mark.parametrize("name", [n for n in build() if n != "Majority class"])
def test_models_learn_a_simple_rule(name):
    model = build()[name]().fit(TEXTS, Y, TEXTS, Y)
    assert (model.predict(TEXTS) == Y).mean() > 0.95


def test_network_is_reproducible():
    a, b = (SubwordNet(epochs=2, buckets=4096).fit(TEXTS, Y, TEXTS, Y) for _ in range(2))
    assert np.array_equal(a.p["E"], b.p["E"])


@pytest.mark.parametrize("average", ["weighted", "macro"])
def test_f1_matches_scikit_learn(average):
    rng = np.random.default_rng(0)
    t, p = rng.choice(data.LABELS, 300), rng.choice(data.LABELS, 300)
    value, low, high = bootstrap_f1(t, p, data.LABELS, 200, average=average)
    assert value == pytest.approx(f1_score(t, p, average=average))
    assert low < value < high
