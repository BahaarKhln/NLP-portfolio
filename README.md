# NLP Homework Portfolio

A collection of **Natural Language Processing** homework assignments completed as part of my NLP coursework. Each assignment showcases different NLP techniques, tools, and libraries — from basic string operations to language modelling, named entity recognition, and content-based recommendation.

---

## Repository Structure

```
NLP_Portfolio/
├── README.md
├── HW1_Autocorrect/          # Spelling correction system
├── HW2_Persian_NLP/          # Persian language modelling & POS tagging
└── HW3_NER_and_Similarity/   # NER, keyword extraction & movie similarity
```

---

## HW1 — Autocorrect System

**Goal:** Build an automatic spelling corrector from scratch using edit-distance algorithms and corpus-based word probabilities.

| File | Description |
|------|-------------|
| `string_manipulation.py` | Four fundamental edit operations: deletion, transposition, replacement, insertion |
| `editor_module.py` | Generates all 1-edit and 2-edit candidate words from a misspelled input |
| `preprocessing_module.py` | Text cleaning pipeline (lowercase, regex cleaning, tokenisation, stopword removal) with WordCloud and bar chart visualisations |
| `probability_counter.py` | Computes word frequencies and unigram probabilities from a corpus |
| `corrector.py` | **Main engine** — ties all modules together to suggest corrections ranked by probability |

### Skills & Tools
- Edit distance (Levenshtein-style operations)
- Corpus-based probabilistic language model
- NLTK (tokenisation, stopwords)
- WordCloud, Matplotlib

---

## HW2 — Persian (Farsi) NLP on Digikala Comments

**Goal:** Preprocess Persian e-commerce reviews and build n-gram language models for perplexity evaluation, sentence generation, and POS tagging.

| File | Description |
|------|-------------|
| `Preprocessing.py` | Full Persian text preprocessing pipeline using **hazm** (sentence/word tokenisation, normalisation, stopword removal, `<NUM>`/`<URL>` replacement) |
| `NLP.py` | N-gram extraction, smoothed perplexity calculation, sentence generation from unigram/bigram/trigram models, Persian POS tagging and noun extraction |

### Skills & Tools
- N-gram language models (unigram, bigram, trigram)
- Smoothing techniques (Laplace, Simple Good-Turing)
- Perplexity evaluation
- Random text generation from conditional distributions
- Persian POS tagging
- hazm, NLTK, pandas

---

## HW3 — NER, Keyword Extraction & Movie Similarity

**Goal:** Apply named entity recognition, TF-IDF keyword extraction, text summarisation, and cosine-similarity-based movie recommendation.

| File | Description |
|------|-------------|
| `part1.py` | Word tokenisation, POS tagging, noun phrase (NP) and verb phrase (VP) chunking with regex grammars |
| `part2.py` | Named Entity Recognition using three methods: NLTK regex chunker + IOB encoding, Stanford NER (CRF), and spaCy |
| `part3.py` | Stopword removal, TF-IDF keyword extraction (top 10), and extractive text summarisation with TextRank (gensim) |
| `part4.py` | Content-based movie recommendation using TF-IDF vectors + cosine similarity on TMDB 5000 dataset |

### Skills & Tools
- Named Entity Recognition (NER) — NLTK, Stanford NER, spaCy
- IOB (Inside-Outside-Beginning) encoding
- TF-IDF vectorisation
- Cosine similarity
- Extractive summarisation (TextRank)
- scikit-learn, gensim, spaCy, NLTK

---

## NLP Tools & Libraries Used Across All Assignments

| Library | Purpose |
|---------|---------|
| **NLTK** | Tokenisation, POS tagging, stopwords, chunking, n-grams, frequency distributions |
| **hazm** | Persian NLP — normalisation, tokenisation, POS tagging |
| **spaCy** | Industrial NLP pipeline with pre-trained NER models |
| **scikit-learn** | TF-IDF vectorisation, cosine similarity |
| **gensim** | TextRank extractive summarisation |
| **pandas** | Data loading and manipulation |
| **Matplotlib** | Visualisation (bar charts, word clouds) |
| **WordCloud** | Word cloud generation |
| **Stanford NER** | CRF-based named entity recognition |

---

## How to Run

Each homework folder is self-contained. To run any script:

```bash
cd NLP_Portfolio/HW1_Autocorrect   # or HW2_Persian_NLP / HW3_NER_and_Similarity
python <script_name>.py
```

> **Note:** Some scripts require data files (e.g. `autocorrect.txt`, `Rock.txt`, `tmdb_5000_movies.csv`, `digikala_comment.csv`) to be placed in the same directory. External models like the Stanford NER classifier and hazm POS tagger model should also be available at the expected paths.

---

*Bahaar Khalilian*
