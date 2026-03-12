"""
# Editor Module — Generating All 1-Edit and 2-Edit Candidates
===============================================================

This module combines the four elementary string operations defined in
`string_manipulation.py` (deletion, transposition, replacement, insertion)
to produce the **full candidate sets** for spelling correction:

| Function          | Description                                    |
|-------------------|------------------------------------------------|
| `edit_one_char`   | All strings that are exactly **1 edit** away.  |
| `edit_two_char`   | All strings that are exactly **2 edits** away. |

## Why Two Levels of Edits?
Research (Norvig, Brill & Moore) shows that ~80 % of misspellings are within
one edit of the intended word, and ~95 % are within two edits.  By generating
both sets we can cover the vast majority of real-world typos while keeping
the candidate space manageable.

## Deduplication
A Python `set` is used internally to eliminate duplicates that arise when
different operation sequences produce the same candidate string.
"""

# ---------------------------------------------------------------------------
# Elementary edit operations (same as in string_manipulation.py)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# One-edit candidates
# ---------------------------------------------------------------------------

def edit_one_char(word):
    """
    Generate **all unique strings** that are exactly one edit away from `word`.

    Combines deletion, transposition, replacement, and insertion results
    into a deduplicated set, then returns them as a list.
    """
    edited_words = set()  # Set to avoid duplicates

    # Add words formed by deleting one character
    for deleted_word in delete_char(word):
        edited_words.add(deleted_word)

    # Add words formed by switching one pair of characters
    for switched_word in switch_char(word):
        edited_words.add(switched_word)

    # Add words formed by replacing one character
    for replaced_word in replace_char(word):
        edited_words.add(replaced_word)

    # Add words formed by inserting one character
    for inserted_word in insert_char(word):
        edited_words.add(inserted_word)

    edited_words = list(edited_words)
    return edited_words


# Quick demo — one edit away from "at"
input_word = "at"
edited_words = edit_one_char(input_word)

print(edited_words)
print(f"The list contains {len(edited_words)} strings.")


# ---------------------------------------------------------------------------
# Two-edit candidates
# ---------------------------------------------------------------------------

def edit_two_char(word):
    """
    Generate **all unique strings** that are exactly two edits away from `word`.

    Works by applying `edit_one_char` to every result of `edit_one_char(word)`,
    effectively exploring the "edit-distance-2" neighbourhood.

    > Note: This can produce a *very* large candidate set (tens of thousands
    > of strings for short words).
    """
    two_edited_words = set()  # Set to avoid duplicates

    # Get all one-edit-away words
    one_edited_words = edit_one_char(word)

    # Apply edit_one_char to each one-edited word
    for one_edited_word in one_edited_words:
        two_edited_words.update(edit_one_char(one_edited_word))

    two_edited_words = list(two_edited_words)
    return two_edited_words


# Quick demo — two edits away from "at"
input_word = "at"
two_edited_words = edit_two_char(input_word)
print(f"The list contains {len(two_edited_words)} strings.")
