"""NaijaSenti loading, text clean-up and train/test overlap detection."""

import csv
import re
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

COMMIT = "3f267dd565573500ee34e99df19171be3e056be0"
BASE = f"https://raw.githubusercontent.com/hausanlp/NaijaSenti/{COMMIT}/data/annotated_tweets"
LANGUAGES = {"hau": "Hausa", "ibo": "Igbo", "pcm": "Pidgin", "yor": "Yoruba"}
LABELS = ["negative", "neutral", "positive"]


def clean(text: str) -> str:
    """Lowercase, NFC-normalise, and mask links and user names.

    Yoruba and Igbo letters such as ẹ́ can be typed as one code point or as
    several. They look identical but would be different features without NFC.
    """
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"https?://\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_diacritics(text: str) -> str:
    """Remove tone marks and underdots: 'ọjọ́' becomes 'ojo'."""
    parts = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in parts if not unicodedata.combining(c)))


def fingerprint(text: str) -> str:
    """Key for spotting the same tweet despite changes in punctuation or case."""
    return re.sub(r"[\W_]+", " ", clean(text)).strip()


def mark_overlap(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """True for test tweets that also occur in the training or development data."""
    known = set(train["tweet"].map(fingerprint)) | set(dev["tweet"].map(fingerprint))
    return test["tweet"].map(fingerprint).isin(known)


def load(folder: Path = Path("data")) -> dict[str, dict[str, pd.DataFrame]]:
    names = [f"{lang}/{split}.tsv" for lang in LANGUAGES for split in ("train", "dev", "test")]

    def fetch(name):
        path = folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
                path.write_bytes(response.read())

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, names))
    corpus = {}
    for lang in LANGUAGES:
        parts = {}
        for split in ("train", "dev", "test"):
            frame = pd.read_csv(folder / lang / f"{split}.tsv", sep="\t",
                                quoting=csv.QUOTE_NONE, encoding="utf-8")
            if not set(frame["label"]) <= set(LABELS):
                raise ValueError(f"unexpected labels in {lang}/{split}")
            frame["text"] = frame["tweet"].map(clean)
            parts[split] = frame
        parts["test"]["overlap"] = mark_overlap(parts["train"], parts["dev"], parts["test"])
        corpus[lang] = parts
    return corpus
