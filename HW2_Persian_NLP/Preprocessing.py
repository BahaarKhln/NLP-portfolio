"""
# Persian Text Preprocessing — Digikala Product Comments
==========================================================

This module performs **text preprocessing on Persian (Farsi) comments** scraped
from Digikala (Iran's largest e-commerce platform).  The cleaned data is later
used for n-gram language modelling, POS tagging, and sentence generation.

## Pipeline Steps

| # | Step | Tool / Technique |
|---|------|-----------------|
| 1 | Load CSV | pandas `read_csv` |
| 2 | Sentence tokenisation | hazm `sent_tokenize` |
| 3 | Whitespace normalisation | regex `re.sub` |
| 4 | Word tokenisation | hazm `word_tokenize` |
| 5 | Stopword removal | hazm `stopwords_list` |
| 6 | Punctuation removal | `str.isalpha()` filter |
| 7 | Text normalisation | hazm `Normalizer` (half-space, Arabic–Farsi char mapping) |
| 8 | Number → `<NUM>` | regex |
| 9 | URL → `<URL>` | regex |

## Libraries Used
- **hazm** — the go-to NLP toolkit for Persian text processing
- **pandas** — tabular data I/O
- **tqdm** — progress bar for long-running `.apply()` calls
"""

import pandas as pd
from hazm import Normalizer, sent_tokenize, word_tokenize, stopwords_list
from tqdm import tqdm
import re

# ---------------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------------
# Load Digikala comments CSV into a DataFrame
df = pd.read_csv('digikala_comment.csv')

# The raw user comments column
comments = df['comment']


# ---------------------------------------------------------------------------
# Preprocessing function
# ---------------------------------------------------------------------------

def preprocess_text(text):
    """
    Clean and normalise a single Persian comment.

    Parameters
    ----------
    text : str or other
        Raw comment text. Non-string inputs (e.g. NaN) return an empty list.

    Returns
    -------
    list[str]
        A list of preprocessed sentence strings.
    """
    # Guard against non-string entries (NaN / float)
    if not isinstance(text, str):
        return []

    # --- Sentence tokenisation ---
    sentences = sent_tokenize(text)

    # --- Remove extra whitespace ---
    sentences = [re.sub(' +', ' ', sentence) for sentence in sentences]

    # --- Word tokenisation + stopword / punctuation removal ---
    stop_words = set(stopwords_list())
    preprocessed_sentences = []
    for sentence in sentences:
        tokens = word_tokenize(sentence)
        filtered_tokens = [token for token in tokens if token not in stop_words and token.isalpha()]
        preprocessed_sentences.append(' '.join(filtered_tokens))

    # --- Unicode normalisation (hazm Normalizer) ---
    normalizer = Normalizer()
    preprocessed_sentences = [normalizer.normalize(sentence) for sentence in preprocessed_sentences]

    # --- Replace numbers and URLs with special tokens ---
    preprocessed_sentences = [re.sub(r'\b\d+\b', '<NUM>', sentence) for sentence in preprocessed_sentences]
    preprocessed_sentences = [re.sub(r'http\S+', '<URL>', sentence) for sentence in preprocessed_sentences]

    return preprocessed_sentences


# ---------------------------------------------------------------------------
# Apply preprocessing and save
# ---------------------------------------------------------------------------

tqdm.pandas(desc="Processing Comments")
df['preprocessed_comments'] = comments.progress_apply(preprocess_text)

# Save the preprocessed DataFrame to a new CSV file
df.to_csv('preprocessed_data.csv', index=False)
print("Preprocessing complete — saved to preprocessed_data.csv")
