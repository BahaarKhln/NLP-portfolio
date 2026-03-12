"""
# Part 2 — Named Entity Recognition (NER) & IOB Encoding
============================================================

This script applies **Named Entity Recognition** to a rock-music biography
text (`Rock.txt`) using three different approaches:

## Approaches Compared

| # | Method | Tool |
|---|--------|------|
| 1 | Regex chunking + IOB encoding | NLTK `RegexpParser` + `tree2conlltags` |
| 2 | Pre-trained CRF classifier | Stanford NER (3-class: PERSON / LOCATION / ORGANIZATION) |
| 3 | Transformer-based NER | spaCy `en_core_web_sm` |

## Key NLP Concepts

### IOB Encoding
Inside-Outside-Beginning (IOB) encoding is the standard format for
representing chunk/entity boundaries:
- **B-NP** = beginning of a noun phrase
- **I-NP** = inside (continuation) of a noun phrase
- **O** = outside any chunk

### Stanford NER
Uses a Conditional Random Field (CRF) model trained on English news corpora
to detect PERSON, LOCATION, and ORGANIZATION entities.

### spaCy NER
Uses a statistical model (`en_core_web_sm`) built on word vectors and a
neural transition-based parser. Supports richer entity labels including
GPE (geopolitical entity), DATE, ORG, etc.

## Libraries Used
- **NLTK** — tokenisation, POS tagging, regex chunking, IOB utilities
- **Stanford NER** — Java-based CRF tagger (accessed via NLTK wrapper)
- **spaCy** — industrial-strength NLP pipeline
"""

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import pos_tag, RegexpParser
from nltk.chunk import tree2conlltags

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')


# ===================================================================
# Approach 1 — Regex NP Chunking + IOB Encoding
# ===================================================================

"""
First we POS-tag the text, then apply a grammar-based noun-phrase chunker.
The resulting parse trees are converted to **IOB tags** (CoNLL format) so
every token gets a B-NP / I-NP / O label.
"""

# Load the Rock.txt dataset
with open('Rock.txt', 'r', encoding='utf-8') as file:
    rock_text = file.read()

# Tokenize into sentences, then words, then POS tag
sentences = sent_tokenize(rock_text)
tagged_sentences = []
for sentence in sentences:
    words = word_tokenize(sentence)
    pos_tags = pos_tag(words)
    tagged_sentences.append(pos_tags)

# NP chunking grammar
chunk_grammar = r'''
    NP: {<DT>?<JJ>*<NN>}   # NP: Noun Phrase
'''

chunk_parser = RegexpParser(chunk_grammar)

# Apply IOB encoding
iob_encoded_sentences = []
for tagged_sentence in tagged_sentences:
    tree = chunk_parser.parse(tagged_sentence)
    iob_tags = tree2conlltags(tree)
    iob_encoded_sentences.append(iob_tags)

for iob_tags in iob_encoded_sentences:
    print(iob_tags)


# ===================================================================
# Approach 2 — Stanford NER (CRF-based)
# ===================================================================

"""
The Stanford NER tagger uses a **Conditional Random Field** model trained on
annotated English data.  We use the 3-class model which recognises:
- PERSON
- LOCATION
- ORGANIZATION
"""

from nltk.tag import StanfordNERTagger
import os

stanford_ner_path = 'stanford-ner-2020-11-17'
rock_text_path = 'Rock.txt'

ner_model = os.path.join(stanford_ner_path, 'classifiers/english.all.3class.distsim.crf.ser.gz')
ner_jar = os.path.join(stanford_ner_path, 'stanford-ner.jar')

st = StanfordNERTagger(ner_model, ner_jar, encoding='utf-8')

with open(rock_text_path, 'r', encoding='utf-8') as file:
    text = file.read()

ner_tags = st.tag(nltk.word_tokenize(text))

persons   = [entity[0] for entity in ner_tags if entity[1] == 'PERSON']
locations = [entity[0] for entity in ner_tags if entity[1] == 'LOCATION']

print("\n=== Stanford NER Results ===")
print("Names of People:", persons)
print("Names of Places:", locations)


# ===================================================================
# Approach 3 — spaCy NER (transformer / statistical)
# ===================================================================

"""
spaCy's `en_core_web_sm` pipeline includes a **statistical NER component**
that identifies entities like PERSON, GPE (countries/cities), ORG, DATE, etc.
"""

import spacy

nlp = spacy.load("en_core_web_sm")

with open("Rock.txt", "r", encoding="utf-8") as file:
    text = file.read()

doc = nlp(text)

persons   = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
locations = [ent.text for ent in doc.ents if ent.label_ == "GPE"]

print("\n=== spaCy NER Results ===")
print("Names of People:", persons)
print("Names of Places:", locations)
