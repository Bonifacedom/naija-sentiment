# Naija sentiment

**Sentiment analysis for Hausa, Igbo, Nigerian Pidgin and Yoruba, with an audit of the benchmark itself.**

Most sentiment tools are built for English. This project compares five approaches on [NaijaSenti](https://github.com/hausanlp/NaijaSenti), about 63,000 labelled tweets, including a small neural network written from scratch in NumPy. It then asks three practical questions: can the test scores be trusted, does one language help another, and what happens when people type without tone marks?

## Findings

**1. 27% of the Pidgin test tweets also appear in the training or development data.** On repeated tweets the best model is 86% accurate, and on new ones 61%. Removing the repeats lowers its F1 from 0.63 to 0.55. The other three languages have at most 1% overlap. All scores below exclude repeated tweets.

| Weighted F1 | Hausa | Igbo | Pidgin | Yoruba |
|---|---|---|---|---|
| Majority class | 0.17 | 0.27 | 0.36 | 0.25 |
| Words | 0.71 | 0.79 | 0.53 | 0.74 |
| Characters | **0.76** | 0.79 | 0.53 | 0.74 |
| Words + characters | 0.75 | **0.80** | **0.55** | **0.75** |
| Subword neural net | 0.66 | 0.78 | 0.52 | 0.72 |

The 95% intervals are about ±0.01 to ±0.02, so most differences between the linear models are within noise. The neural net is clearly weaker on Hausa and Yoruba.

**2. Models do not transfer between these languages.** Trained on one and tested on another, F1 falls to between 0.19 and 0.37. A single model trained on all four is within about 0.02 of the separate models, which makes it the simpler one to deploy.

<img src="results/transfer.png" width="560" alt="F1 for every pair of training and test language">

**3. Missing tone marks hurt Yoruba, and there is a cheap fix.** A Yoruba model trained on text as written drops from 0.75 to 0.65 when the marks are removed. Training on both versions of each tweet restores it to 0.74, with no loss on marked text. Igbo is barely affected.

![Effect of removing diacritics](results/diacritics.png)

## Method

- **Text:** lowercased, links and user names masked, and Unicode normalised to NFC. Without that step, the same letter typed two ways counts as two letters.
- **Linear models:** TF-IDF with logistic regression. Regularisation is chosen on the development set.
- **Neural net:** averaged vectors of words and their character 3- to 5-grams, a ReLU layer and a softmax, trained with Adagrad and early stopping. The gradients are derived by hand in [`subword_net.py`](sentiment/subword_net.py) and checked numerically in the tests.
- **Overlap:** two tweets match if they are equal after ignoring case, punctuation, links and user names.
- **Uncertainty:** 1,000 bootstrap samples of the test tweets.

## Run it

```bash
pip install -e ".[dev]"
python -m sentiment    # downloads the data and reproduces every number, about 7 minutes on 2 cores
pytest
```

## Limitations

- **No pretrained transformers were tested.** Models such as AfroXLMR would probably score higher, and are the natural next step. These results are a baseline that runs on a laptop.
- Only near-exact repeats are detected. Paraphrases and quoted tweets would still slip through, so the remaining overlap may be larger.
- Pidgin has only 1% neutral tweets in training but 10% in the test set, which limits every model there. This also means the fall after removing repeats is partly a change in class mix.
- The labels are the opinions of annotators on short texts without context.

## Data

NaijaSenti by Muhammad et al., *NaijaSenti: A Nigerian Twitter Sentiment Corpus for Multilingual Sentiment Analysis* (LREC 2022), CC BY 4.0. It is downloaded at a pinned commit. No tweets are stored in this repository.

## License

Code: MIT.
