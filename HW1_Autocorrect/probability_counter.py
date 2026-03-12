"""
# Probability Counter — Word Frequency & Probability Estimation
=================================================================

This module reuses the preprocessing pipeline to compute:

1. **Word counts** — how many times each token appears in the corpus.
2. **Word probabilities** — the relative frequency of each token
   (i.e. count / total number of tokens).

These probabilities are later used by the corrector to **rank** spelling
suggestions — the candidate with the highest probability is surfaced as the
most likely intended word.

## Probability Model
The model is a simple **unigram maximum-likelihood estimate**:

$$
P(w) = \\frac{\\text{count}(w)}{\\sum_{w'} \\text{count}(w')}
$$

No smoothing is applied here; the corrector module handles unknown words
by falling back to the raw input.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')


# ---------------------------------------------------------------------------
# Text preprocessing (shared utility)
# ---------------------------------------------------------------------------

def preprocess_text(file_path):
    """Read, clean, tokenise and filter the text from *file_path*."""
    with open(file_path, 'r') as file:
        text = file.read().lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if len(word) > 2 and word not in stop_words]

    return filtered_words


# ---------------------------------------------------------------------------
# Word counting
# ---------------------------------------------------------------------------

def get_count(words):
    """
    Build a dictionary mapping each word to its occurrence count.

    This is a manual implementation (equivalent to `collections.Counter`)
    to illustrate the counting logic explicitly.
    """
    word_count = {}
    for word in words:
        if word in word_count:
            word_count[word] += 1
        else:
            word_count[word] = 1
    return word_count


def get_word_count(word, word_count_dict):
    """Look up the count of a specific word (returns 0 if absent)."""
    if word in word_count_dict:
        return word_count_dict[word]
    else:
        return 0


# ---------------------------------------------------------------------------
# Probability estimation
# ---------------------------------------------------------------------------

def get_probs(word_count_dict):
    """
    Convert raw counts into relative-frequency probabilities.

    Returns a dict  {word: P(word)}  where P(word) = count / total.
    """
    total_words = sum(word_count_dict.values())
    probs = {}
    for word, count in word_count_dict.items():
        probs[word] = count / total_words
    return probs


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    file_path = 'autocorrect.txt'  # Input text file

    filtered_words = preprocess_text(file_path)
    word_count_dict = get_count(filtered_words)
    word_probs = get_probs(word_count_dict)

    # Demo — look up a specific word
    word_to_count = 'thou'
    count_of_word = get_word_count(word_to_count, word_count_dict)
    print(f"The word '{word_to_count}' has been repeated {count_of_word} times.")

    word_to_find = 'thou'
    if word_to_find in word_probs:
        probability = word_probs[word_to_find]
        print(f"The probability of the word '{word_to_find}' is: {probability:.6f}")
    else:
        print(f"The word '{word_to_find}' is not present in the word probabilities dictionary.")
