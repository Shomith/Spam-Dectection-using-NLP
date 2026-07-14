# Spam Detection using NLP

Exploratory data analysis and text preprocessing for SMS spam classification, using the classic UCI **SMS Spam Collection** dataset.

## Overview

This project explores a dataset of 5,574 SMS messages labeled as `ham` (legitimate) or `spam`. It covers the first half of a typical NLP pipeline:

- Loading and inspecting the raw dataset
- Statistical exploration by label (ham vs. spam)
- Feature engineering (message length)
- Visualizing the distribution of message length by label
- Text preprocessing: punctuation removal and stopword filtering

> **Note:** This notebook currently covers EDA and preprocessing only. It stops at generating cleaned/tokenized text (`text_process`) and does not yet include vectorization (e.g. Bag-of-Words/TF-IDF) or a trained classification model — that would be a natural next step.

## Dataset

The [SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) is a set of SMS-tagged messages collected for spam research.

- Format: tab-separated values, no header
- Columns: `label` (`ham` or `spam`), `message` (raw SMS text)
- Expected path: `smsspamcollection/SMSSpamCollection`

The dataset file itself is not included in this repo (see `smsspamcollection/README.md` for the download link) — download it and place it in that folder before running the notebook.

## Project Structure

```
spam-detection/
├── spam_detection.ipynb        # Main analysis notebook
├── requirements.txt            # Python dependencies
├── smsspamcollection/
│   ├── README.md               # Where to get the dataset
│   └── SMSSpamCollection       # (you add this)
└── README.md
```

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/Shomith/Spam-Dectection-using-NLP.git
   cd Spam-Dectection-using-NLP
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Download the dataset (see `smsspamcollection/README.md`) and place `SMSSpamCollection` inside the `smsspamcollection/` folder.

4. Launch the notebook:
   ```bash
   jupyter notebook spam_detection.ipynb
   ```

## What the Notebook Does

| Step | Description |
|---|---|
| Load data | Reads the raw file line-by-line, then loads it into a pandas DataFrame with `label` and `message` columns |
| Group analysis | `groupby('label').describe()` compares ham vs. spam message stats |
| Feature engineering | Adds a `length` column (character count per message) |
| Visualization | Histograms of message length overall, and split by label (`matplotlib` / `seaborn`) |
| Text preprocessing | `text_process()` strips punctuation and removes English stopwords (via `nltk`) from each message |

## Key Libraries

- `pandas` — data loading and manipulation
- `matplotlib`, `seaborn` — visualization
- `nltk` — stopword removal
- `string` — punctuation filtering

## Next Steps

- Vectorize the cleaned text (Bag-of-Words or TF-IDF)
- Train/test split
- Train a classifier (e.g. Naive Bayes, which is a common baseline for this dataset)
- Evaluate with precision/recall/confusion matrix (important given the class imbalance between ham and spam)

## License

No license specified.
