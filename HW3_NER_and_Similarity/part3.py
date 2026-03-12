"""
# Part 3 — Stopword Removal, TF-IDF Keyword Extraction & Text Summarisation
==============================================================================

This script processes the `Rock.txt` biography text through three stages:

## Pipeline

### Stage 1 — Stopword & Punctuation Removal
Removes English stopwords and punctuation using NLTK to produce a cleaner
text that highlights content-bearing words.  The filtered output is saved
to `Rock_filtered.txt`.

### Stage 2 — TF-IDF Keyword Extraction
Applies **Term Frequency – Inverse Document Frequency (TF-IDF)** vectorisation
to identify the **top 10 most important keywords** in the filtered text.

$$
\\text{TF-IDF}(t, d) = \\text{TF}(t, d) \\times \\log\\!\\left(\\frac{N}{\\text{DF}(t)}\\right)
$$

> With a single document, IDF is uniform, so the ranking effectively reflects
> normalised term frequency — but the sklearn `TfidfVectorizer` pipeline is
> demonstrated for its generalisability to multi-document corpora.

### Stage 3 — Extractive Text Summarisation
Uses **gensim's TextRank** implementation (based on PageRank over sentence
similarity graphs) to produce a concise summary of the original text.

## Libraries Used
- **NLTK** — stopwords, tokenisation
- **scikit-learn** — `TfidfVectorizer`
- **pandas** — tabular display
- **gensim** — `summarize` (TextRank)
"""

import nltk
from nltk.corpus import stopwords
import string

nltk.download('stopwords')


# ===================================================================
# Stage 1 — Stopword & Punctuation Removal
# ===================================================================

stop_words = set(stopwords.words('english'))

with open("Rock.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Tokenize, lowercase, and filter
words = nltk.word_tokenize(text)
filtered_words = [
    word.lower() for word in words
    if (word.lower() not in stop_words) and (word not in string.punctuation)
]

filtered_text = ' '.join(filtered_words)

print("Filtered Text (without stopwords and punctuation):")
print(filtered_text[:500], "...")   # truncated for display

# Save to file
with open("Rock_filtered.txt", "w", encoding="utf-8") as filtered_file:
    filtered_file.write(filtered_text)


# ===================================================================
# Stage 2 — TF-IDF Keyword Extraction
# ===================================================================

from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

with open("Rock_filtered.txt", "r", encoding="utf-8") as file:
    preprocessed_text = file.read()

documents = [preprocessed_text]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

feature_names = vectorizer.get_feature_names_out()
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)

# Top 10 keywords by TF-IDF score
top_keywords = tfidf_df.sum().sort_values(ascending=False).head(10)

print("\nTop 10 Keywords (TF-IDF Scores):")
print(top_keywords)


# ===================================================================
# Stage 3 — Extractive Summarisation (TextRank via gensim)
# ===================================================================

"""
TextRank builds a graph of sentences where edge weights represent
inter-sentence similarity. PageRank is then run on this graph, and the
highest-scoring sentences form the summary.
"""

from gensim.summarization import summarize

with open("Rock.txt", "r", encoding="utf-8") as file:
    preprocessed = file.read()

# Keyword-guided summary (word count limited)
keywords = top_keywords.index.tolist()
keyword_str = ' '.join(keywords)
summary = summarize(preprocessed, word_count=100, split=True)

print("\nKeyword-Guided Summary:")
print('\n'.join(summary))

# Ratio-based summary (20 % of original text)
text_rank_summary = summarize(preprocessed, ratio=0.2)

print("\nTextRank Summary (20 % ratio):")
print(text_rank_summary)
