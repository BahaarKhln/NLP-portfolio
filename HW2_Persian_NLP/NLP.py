"""
# Persian N-gram Language Modelling, Perplexity & Sentence Generation
=======================================================================

This is the main analysis script for HW2.  It operates on **preprocessed
Persian (Farsi) e-commerce comments** (Digikala) and covers four major NLP
tasks:

## Table of Contents

1. **N-gram Extraction** — unigrams, bigrams, trigrams with frequency counts
2. **Perplexity Evaluation** — measure how well each n-gram model predicts
   held-out sentences, using Laplace and Good-Turing smoothing
3. **Sentence Generation** — generate new Persian text by sampling from
   n-gram probability distributions (unigram / bigram / trigram)
4. **POS Tagging** — tag each comment with parts-of-speech using the
   *hazm* POS tagger and report tag frequencies and top nouns

---

## Key Concepts Demonstrated
| Concept | Technique |
|---------|-----------|
| Language Modelling | N-gram models (1/2/3-gram) |
| Smoothing | Laplace (add-one), Simple Good-Turing |
| Model Evaluation | Perplexity ($PP$) |
| Text Generation | Weighted random sampling from conditional distributions |
| Morpho-syntactic Analysis | POS tagging with a pre-trained Persian model |

## Libraries Used
- **pandas** — data handling
- **NLTK** — `FreqDist`, `LaplaceProbDist`, `SimpleGoodTuringProbDist`, `ngrams`
- **hazm** — Persian POS tagger
- **collections** — `Counter`, `defaultdict`
- **math** — log-probability and perplexity calculations
"""

# ===================================================================
# PART 1 — N-gram Extraction & Frequency Counts
# ===================================================================

import pandas as pd
from collections import Counter

# Load the preprocessed CSV
df = pd.read_csv('preprocessed_data.csv')
preprocessed_comments = df['preprocessed_comments']


def extract_ngrams(text, n):
    """
    Split *text* into word-level n-grams of size *n*.

    Returns a list of tuples, e.g. for bigrams:
        [('word1', 'word2'), ('word2', 'word3'), ...]
    """
    words = text.split()
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    return ngrams


# --- Collect all unigrams, bigrams, trigrams across the corpus ---
unigrams = []
bigrams = []
trigrams = []

for comment in preprocessed_comments:
    unigrams.extend(extract_ngrams(comment, 1))
    bigrams.extend(extract_ngrams(comment, 2))
    trigrams.extend(extract_ngrams(comment, 3))

# Count occurrences
unigram_counts = Counter(unigrams)
bigram_counts = Counter(bigrams)
trigram_counts = Counter(trigrams)

# Display the 10 most frequent n-grams
print("Top 10 Unigrams:")
print(unigram_counts.most_common(10))

print("\nTop 10 Bigrams:")
print(bigram_counts.most_common(10))

print("\nTop 10 Trigrams:")
print(trigram_counts.most_common(10))


# ===================================================================
# PART 2 — Perplexity Evaluation with Smoothed N-gram Models
# ===================================================================

"""
**Perplexity** measures how surprised a language model is by a test sentence.
Lower perplexity = better model fit.

$$
PP(W) = 2^{-\\frac{1}{N} \\sum_{i=1}^{N} \\log_2 P(w_i | \\text{context})}
$$

Two smoothing methods are compared:
- **Laplace (add-one)** smoothing for unigrams
- **Simple Good-Turing** smoothing for bigrams and trigrams
"""

from nltk.probability import LaplaceProbDist, SimpleGoodTuringProbDist
from nltk.util import ngrams
from nltk import FreqDist
import math


def calculate_ngram_probabilities_smoothed(text_series, n):
    """
    Build a smoothed probability distribution over n-grams.

    - Unigrams → Laplace smoothing
    - Bigrams / Trigrams → Simple Good-Turing smoothing
    """
    n_grams = [ngrams(comment.split(), n) for comment in text_series]
    flattened_n_grams = [gram for sublist in n_grams for gram in sublist]
    n_gram_counts = FreqDist(flattened_n_grams)

    if n == 1:
        vocabulary_size = len(set(flattened_n_grams))
        prob_dist = LaplaceProbDist(n_gram_counts, bins=vocabulary_size)
    elif n == 2 or n == 3:
        prob_dist = SimpleGoodTuringProbDist(n_gram_counts)

    return prob_dist


def calculate_perplexity(sentence, prob_dist, n):
    """Compute perplexity of a *sentence* under the given n-gram model."""
    sentence_ngrams = list(ngrams(sentence.split(), n))
    sentence_probabilities = [prob_dist.prob(ngram) for ngram in sentence_ngrams]
    perplexity = math.exp(
        -sum(math.log2(prob) for prob in sentence_probabilities)
        / len(sentence_probabilities)
    )
    return perplexity


# --- Evaluate perplexity on sample Persian sentences ---
test_sentences = [
    "بوی تند ولی خوشبو داره",
    "بلوتوثش کار نمی کنه حالا تا بدستم رسیده باید برشگردونم",
    "بلند گو هاش بیس بالا و صدای زیادی بمی داره که بعد از مدتی باعث خسته شدن مغز آدم میشه",
    "لطفا کالای مورد نظر رو در پیشنهاد ویژه قرار بدید",
]

unigram_probabilities = calculate_ngram_probabilities_smoothed(preprocessed_comments, 1)
bigram_probabilities  = calculate_ngram_probabilities_smoothed(preprocessed_comments, 2)
trigram_probabilities = calculate_ngram_probabilities_smoothed(preprocessed_comments, 3)

for sentence in test_sentences:
    print(f"\n--- {sentence} ---")
    print("Unigram Perplexity:", calculate_perplexity(sentence, unigram_probabilities, 1))
    print("Bigram Perplexity:",  calculate_perplexity(sentence, bigram_probabilities, 2))
    print("Trigram Perplexity:", calculate_perplexity(sentence, trigram_probabilities, 3))


# ===================================================================
# PART 3 — Sentence Generation from N-gram Models
# ===================================================================

"""
Given a **starting phrase**, extend it word-by-word by sampling from the
conditional probability distribution of the appropriate n-gram model.

- **Unigram model** — each word is sampled independently (context-free).
- **Bigram model** — the next word depends on the previous word.
- **Trigram model** — the next word depends on the previous two words.

Generation stops when `max_length` is reached or no continuation is found.
"""

from collections import defaultdict
from random import choices


def calculate_ngram_probabilities(text_series, n):
    """
    Build n-gram conditional probability tables.

    - Unigrams use **add-one (Laplace)** smoothing.
    - Bigrams / trigrams use raw conditional probabilities
      P(w_n | w_1 ... w_{n-1}) = C(w_1..w_n) / C(w_1..w_{n-1}).
    """
    n_grams = [
        tuple(comment.split()[i:i+n])
        for comment in text_series
        for i in range(len(comment.split()) - (n - 1))
    ]
    n_gram_counts = Counter(n_grams)

    if n == 1:
        vocabulary = set(word for comment in text_series for word in comment.split())
        total_count = sum(n_gram_counts.values())
        return defaultdict(
            lambda: 1 / (total_count + len(vocabulary)),
            {gram[0]: (count + 1) / (total_count + len(vocabulary))
             for gram, count in n_gram_counts.items()}
        )
    else:
        previous_n_grams = [
            tuple(comment.split()[i:i+n-1])
            for comment in text_series
            for i in range(len(comment.split()) - (n - 2))
        ]
        previous_n_gram_counts = Counter(previous_n_grams)
        return {gram: count / previous_n_gram_counts[gram[:-1]]
                for gram, count in n_gram_counts.items()}


def generate_sentence(starting_sentence, n, ngram_probs, max_length=15):
    """
    Extend *starting_sentence* using the specified n-gram model.

    Sampling is done with `random.choices` weighted by probability.
    """
    tokens = starting_sentence.split()
    while len(tokens) < max_length:
        if n == 1:
            next_word = choices(list(ngram_probs.keys()), weights=ngram_probs.values())[0]
        else:
            context = tuple(tokens[-(n-1):])
            context_probs = {
                gram[-1]: prob
                for gram, prob in ngram_probs.items()
                if gram[:-1] == context
            }
            if context_probs:
                next_word = choices(list(context_probs.keys()), weights=context_probs.values())[0]
            else:
                break
        tokens.append(next_word)
    return ' '.join(tokens)


# --- Build probability tables ---
unigram_probs = calculate_ngram_probabilities(preprocessed_comments, 1)
bigram_probs  = calculate_ngram_probabilities(preprocessed_comments, 2)
trigram_probs = calculate_ngram_probabilities(preprocessed_comments, 3)

# --- Generate sentences from different starting phrases ---
starting_phrases = [
    "صرفه جویی در پودر ماشین",
    "یکی از چراغهای وضعیت",
    "گوشی سامسونگ",
    "کفش قرمز رنگ",
    "یک تن ماهی خوب",
]

for phrase in starting_phrases:
    print(f"\n--- Starting: {phrase} ---")
    print("Unigram Model:", generate_sentence(phrase, 1, unigram_probs))
    print("Bigram Model:",  generate_sentence(phrase, 2, bigram_probs))
    print("Trigram Model:", generate_sentence(phrase, 3, trigram_probs))


# ===================================================================
# PART 4 — POS Tagging with hazm
# ===================================================================

"""
**Part-of-Speech (POS) tagging** assigns grammatical labels (noun, verb,
adjective, …) to each token in a sentence.

Here we use the **hazm** POS tagger with a pre-trained model to:
1. Tag every token in every preprocessed comment.
2. Count the frequency of each POS tag across the entire corpus.
3. Extract the **top 15 most frequent nouns** — useful for understanding
   what products / topics users discuss most.
"""

from hazm import POSTagger, word_tokenize

# Load the pre-trained POS tagger model
tagger = POSTagger(model='pos_tagger.model')


def pos_tagging(text):
    """Tokenise and POS-tag a single text string."""
    tokens = word_tokenize(text)
    tagged_tokens = tagger.tag(tokens)
    return tagged_tokens


# Apply POS tagging to each comment
df['pos_tags'] = preprocessed_comments.apply(pos_tagging)
print(df[['preprocessed_comments', 'pos_tags']].head())

# --- POS tag frequency report ---
all_pos_tags = [tag for tags in df['pos_tags'] for _, tag in tags]
pos_tag_counts = Counter(all_pos_tags)

for tag, count in pos_tag_counts.items():
    print(f"{tag}: {count}")


# --- Extract and report top nouns ---
def extract_nouns(tags):
    """Return all tokens whose POS tag starts with 'N' (noun family)."""
    return [word for word, pos_tag in tags if pos_tag.startswith('N')]


all_nouns = [noun for tags in df['pos_tags'] for noun in extract_nouns(tags)]
noun_counts = Counter(all_nouns)
top_nouns = noun_counts.most_common(17)

print("\nTop 17 Most Frequent Nouns:")
for noun, count in top_nouns:
    print(f"{noun}: {count}")
