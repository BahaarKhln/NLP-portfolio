"""
# Part 4 — Movie Similarity with TF-IDF & Cosine Similarity
==============================================================

This script demonstrates a **content-based movie recommendation** system
using the TMDB 5000 Movies dataset.

## Algorithm

1. **Feature Engineering** — For each query movie, concatenate its `genres`
   and `keywords` fields into a single text string.
2. **TF-IDF Vectorisation** — Transform all movie feature strings into
   TF-IDF vectors using `sklearn.TfidfVectorizer`.
3. **Cosine Similarity** — Compute the cosine similarity between the query
   movie's vector and every other movie's vector.
4. **Ranking** — Return the top 5 most similar movies.

## Cosine Similarity

$$
\\text{sim}(A, B) = \\frac{A \\cdot B}{\\|A\\| \\, \\|B\\|}
$$

Values range from 0 (completely different) to 1 (identical feature profiles).

## Dataset
- **TMDB 5000 Movies** — contains metadata (genres, keywords, budget,
  revenue, etc.) for ~5 000 films.

## Libraries Used
- **pandas** — data loading and manipulation
- **scikit-learn** — `TfidfVectorizer`, `cosine_similarity`
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===================================================================
# Load and prepare the dataset
# ===================================================================

df = pd.read_csv('tmdb_5000_movies.csv')
print(df.head())

# Fill missing values so TF-IDF doesn't break on NaN
df['genres']   = df['genres'].fillna('')
df['keywords'] = df['keywords'].fillna('')


# ===================================================================
# Find similar movies
# ===================================================================

movies_to_search = ['Mortal Kombat', 'Flywheel', 'Frozen']

for movie_name in movies_to_search:
    # Locate the movie in the dataset
    selected_movie = df[df['original_title'] == movie_name].iloc[0]

    # Combine genre and keyword metadata into one feature string
    combined_features = f"{selected_movie['genres']} {selected_movie['keywords']}"

    # Build TF-IDF matrix: first row = query movie, remaining rows = all others
    vectorizer = TfidfVectorizer(stop_words='english')
    features_matrix = vectorizer.fit_transform(
        [combined_features] + list(df['genres'] + ' ' + df['keywords'])
    )

    # Compute cosine similarity between query and every other movie
    similarity_scores = cosine_similarity(features_matrix[0], features_matrix[1:]).flatten()

    # Get indices of the top 5 most similar movies (excluding self)
    top_indices = similarity_scores.argsort()[-6:-1][::-1]

    # Display results
    print(f"\nTop 5 movies similar to '{movie_name}':")
    for i, index in enumerate(top_indices):
        similar_movie = df.iloc[index]
        print(f"  {i+1}. {similar_movie['original_title']} "
              f"(Similarity Score: {similarity_scores[index]:.4f})")
