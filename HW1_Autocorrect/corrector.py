"""
# Autocorrect Engine — Putting It All Together
================================================

This is the **main driver** of the autocorrect system.  It ties every other
module in HW1 together to perform end-to-end spelling correction:

```
raw text  ──► preprocess  ──► vocabulary + probabilities
                                       │
           misspelled word  ──► edit candidates (1 & 2 edits)
                                       │
                              filter by vocabulary membership
                                       │
                              rank by word probability  ──► suggestions
```

## Algorithm (Norvig-style)
1. If the word is already in the vocabulary, return it as-is.
2. Generate all **1-edit** candidates; keep those that exist in the vocabulary.
3. If no 1-edit candidate is found, generate all **2-edit** candidates and
   keep those in the vocabulary.
4. If still nothing is found, return the original word unchanged.
5. Suggestions are returned as `[word, probability]` pairs so the caller can
   pick the most probable correction.

## Modules Used
- `preprocessing_module` logic (inline) — text cleaning
- `editor_module` logic (inline) — edit-distance candidate generation
- `probability_counter` logic (inline) — word probability ranking
"""

import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')


# ===================================================================
# Edit-distance candidate generation
# ===================================================================

def delete_char(word):
    """Delete one character at every position."""
    deleted_words = [word[:i] + word[i+1:] for i in range(len(word))]
    return deleted_words

def switch_char(word):
    """Swap adjacent character pairs."""
    switched_words = [word[:i] + word[i+1] + word[i] + word[i+2:] for i in range(len(word) - 1)]
    return switched_words

def replace_char(word):
    """Replace every character with each other letter of the alphabet."""
    alphabet = 'abcdefghijklmnopqrstuvwxyz'
    replaced_words = [word[:i] + c + word[i+1:] for i in range(len(word)) for c in alphabet if c != word[i]]
    return replaced_words

def insert_char(word):
    """Insert every letter of the alphabet at every position."""
    alphabet = 'abcdefghijklmnopqrstuvwxyz'
    inserted_words = [word[:i] + c + word[i:] for i in range(len(word) + 1) for c in alphabet]
    return inserted_words


def edit_one_char(word):
    """Return all unique strings exactly **one edit** away from *word*."""
    edited_words = set()
    for deleted_word in delete_char(word):
        edited_words.add(deleted_word)
    for switched_word in switch_char(word):
        edited_words.add(switched_word)
    for replaced_word in replace_char(word):
        edited_words.add(replaced_word)
    for inserted_word in insert_char(word):
        edited_words.add(inserted_word)
    return list(edited_words)


def edit_two_char(word):
    """Return all unique strings exactly **two edits** away from *word*."""
    two_edited_words = set()
    one_edited_words = edit_one_char(word)
    for one_edited_word in one_edited_words:
        two_edited_words.update(edit_one_char(one_edited_word))
    return list(two_edited_words)


# ===================================================================
# Text preprocessing
# ===================================================================

def preprocess_text(file_path):
    """Clean, tokenise and filter the corpus text."""
    with open(file_path, 'r') as file:
        text = file.read().lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if len(word) > 2 and word not in stop_words]
    return filtered_words


# ===================================================================
# Vocabulary & probability helpers
# ===================================================================

def create_vocabulary(words):
    """Build a set of known words from the corpus."""
    return set(words)

def get_word_probs(words):
    """Compute unigram probabilities from word counts."""
    word_counts = Counter(words)
    total_words = len(words)
    word_probs = {word: count / total_words for word, count in word_counts.items()}
    return word_probs


# ===================================================================
# Suggestion engine
# ===================================================================

def get_suggestions(word, vocabulary, word_probs):
    """
    Return a list of `[candidate, probability]` pairs for the given word.

    Priority order:
    1. Exact match in vocabulary → return immediately.
    2. 1-edit matches → return all with their probabilities.
    3. 2-edit matches → return all (only if no 1-edit matches found).
    4. No match at all → return the original word with probability 0.
    """
    if word in vocabulary:
        return [[word, word_probs.get(word, 0)]]

    one_edit_words = edit_one_char(word)
    two_edit_words = edit_two_char(word)

    suggestions = []

    for one_edit_word in one_edit_words:
        if one_edit_word in vocabulary:
            suggestions.append([one_edit_word, word_probs.get(one_edit_word, 0)])

    if not suggestions:
        for two_edit_word in two_edit_words:
            if two_edit_word in vocabulary:
                suggestions.append([two_edit_word, word_probs.get(two_edit_word, 0)])

    if not suggestions:
        suggestions.append([word, word_probs.get(word, 0)])

    return suggestions


# ===================================================================
# Main execution — demo
# ===================================================================
if __name__ == "__main__":
    file_path = 'autocorrect.txt'  # Corpus file

    # Pre-process the text
    words = preprocess_text(file_path)

    # Create vocabulary and calculate word probabilities
    vocabulary = create_vocabulary(words)
    word_probs = get_word_probs(words)

    # Perform the task — correct "wrte" → likely "write"
    input_word = "wrte"
    suggestions = get_suggestions(input_word, vocabulary, word_probs)
    print(f"Suggestions for '{input_word}':")
    print(suggestions)
