"""
# String Manipulation Module — Edit Distance Operations
=========================================================

This module implements the **four fundamental string edit operations** used in
minimum-edit-distance (Levenshtein-style) algorithms for spelling correction:

1. **Deletion**  — remove one character at every position.
2. **Transposition (Switch)** — swap each pair of adjacent characters.
3. **Replacement** — substitute every character with each other letter of the
   alphabet.
4. **Insertion** — insert every letter of the alphabet at every position
   (including the boundaries).

These operations form the building blocks for generating candidate corrections
that are *one edit away* from a misspelled word.

## Key Concepts
- Each function returns **all possible results** of applying its operation to
  the input word.
- The number of candidates grows quickly:  for a word of length *n* the counts
  are  deletion → *n*,  transposition → *n − 1*,  replacement → *25 n*,
  insertion → *26 (n + 1)*.
"""

# ---------------------------------------------------------------------------
# 1. Deletion — remove one character
# ---------------------------------------------------------------------------
def delete_char(word):
    """Return every string obtainable by deleting exactly one character."""
    deleted_words = [word[:i] + word[i+1:] for i in range(len(word))]
    return deleted_words

# Example usage
input_word = "cans"
result = delete_char(input_word)
print(result)
print(len(result))

# ---------------------------------------------------------------------------
# 2. Transposition — swap two adjacent characters
# ---------------------------------------------------------------------------
def switch_char(word):
    """Return every string obtainable by swapping two adjacent characters."""
    switched_words = [word[:i] + word[i+1] + word[i] + word[i+2:] for i in range(len(word) - 1)]
    return switched_words

# Example usage
input_word = "wrod"
result = switch_char(input_word)
print(result)
print(len(result))

# ---------------------------------------------------------------------------
# 3. Replacement — substitute one character with another letter
# ---------------------------------------------------------------------------
def replace_char(word):
    """Return every string obtainable by replacing one character with a
    different letter of the English alphabet."""
    alphabet = 'abcdefghijklmnopqrstuvwxyz'  # Define the alphabet
    replaced_words = [word[:i] + c + word[i+1:] for i in range(len(word)) for c in alphabet if c != word[i]]
    return replaced_words

# Example usage
input_word = "can"
result = replace_char(input_word)
print(result)
print(len(result))

# ---------------------------------------------------------------------------
# 4. Insertion — add one character at any position
# ---------------------------------------------------------------------------
def insert_char(word):
    """Return every string obtainable by inserting one letter at any position."""
    alphabet = 'abcdefghijklmnopqrstuvwxyz'  # Define the alphabet
    inserted_words = [word[:i] + c + word[i:] for i in range(len(word) + 1) for c in alphabet]
    return inserted_words

# Example usage
input_word = "at"
result = insert_char(input_word)
print(result)
print(len(result))
