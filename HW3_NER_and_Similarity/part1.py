"""
# Part 1 — Tokenisation, POS Tagging & Phrase Chunking (English)
==================================================================

This script demonstrates fundamental NLP operations on English text using NLTK:

## Tasks Performed

### 1. Word Tokenisation & POS Tagging
- Splits raw text into tokens with `word_tokenize`.
- Labels each token with its part-of-speech (POS) tag (e.g. NN = noun,
  VB = verb) using NLTK's pre-trained averaged perceptron tagger.

### 2. Noun Phrase (NP) Chunking
- Defines a **regex-based grammar** for noun phrases:
  `NP: {<DT>?<JJ>*<NN>}` — an optional determiner, zero or more adjectives,
  followed by a noun.
- Parses the tagged sentence into a chunk tree and pretty-prints it.

### 3. Verb Phrase (VP) Chunking
- Defines a grammar for verb phrases:
  `VP: {<MD>?<VB.*>+<RB>?}` — an optional modal, one or more verb forms,
  and an optional adverb.
- Applied to a different sample sentence to illustrate VP extraction.

## Libraries Used
- **NLTK** — tokenisation, POS tagging, `RegexpParser`, `Tree`
- **Matplotlib** — (available for optional tree visualisation)
"""

import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.tree import Tree
import matplotlib.pyplot as plt

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

# ===================================================================
# Task 1 — Word Tokenisation & POS Tagging
# ===================================================================

text = "Natural language processing is fun! This text is a sample text."

# Tokenise
words = word_tokenize(text)

# POS tag
pos_tags = pos_tag(words)

print("Word Tokenization:")
print(words)
print("\nPOS Tagging:")
print(pos_tags)


# ===================================================================
# Task 2 — Noun Phrase (NP) Chunking
# ===================================================================

from nltk import RegexpParser

# Grammar: optional determiner, zero+ adjectives, then a noun
chunk_grammar = r'''
    NP: {<DT>?<JJ>*<NN>}   # NP: Noun Phrase
'''

chunk_parser = RegexpParser(chunk_grammar)
tree = chunk_parser.parse(pos_tags)

print("\nNoun Phrase Chunking:")
print(tree)

# Pretty-print the parse tree in ASCII art
tree_str = str(tree)
tree = Tree.fromstring(tree_str)
tree.pretty_print()


# ===================================================================
# Task 3 — Verb Phrase (VP) Chunking
# ===================================================================

sentence = "She decided to take a stroll in the park."

words = word_tokenize(sentence)
pos_tags = pos_tag(words)

# Grammar: optional modal, one+ verbs, optional adverb
chunk_grammar = r'''
    VP: {<MD>?<VB.*>+<RB>?}
'''

chunk_parser = RegexpParser(chunk_grammar)
tree = chunk_parser.parse(pos_tags)

print("Word Tokenization:")
print(words)
print("\nPOS Tagging:")
print(pos_tags)
print("\nVerb Phrase Chunking:")
print(tree)

tree_str = str(tree)
tree = Tree.fromstring(tree_str)
tree.pretty_print()
