"""
# Preprocessing Module — Text Cleaning, Vocabulary & Visualisation
====================================================================

This module handles the **full preprocessing pipeline** for a raw English text
file and provides visualisation utilities:

| Step | What it does |
|------|--------------|
| 1. Read & lowercase | Load the file and convert to lowercase. |
| 2. Clean | Strip non-alphabetic characters and collapse whitespace. |
| 3. Tokenise | Split into words with NLTK `word_tokenize`. |
| 4. Filter | Remove stopwords and tokens shorter than 3 characters. |
| 5. Vocabulary | Build a unique-word set from the filtered tokens. |
| 6. Visualise | Generate a **WordCloud** and a **bar chart** of the top 10 words. |

## Libraries Used
- **NLTK** — tokenisation, stopwords
- **WordCloud** — word-cloud image generation
- **Matplotlib** — plotting
- **collections.Counter** — word frequency counting
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter

# Download stopwords if not downloaded
nltk.download('stopwords')
nltk.download('punkt')


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(file_path):
    """
    Read, clean, tokenise and filter the text from *file_path*.

    Returns
    -------
    processed_text : str
        Space-joined string of the filtered words.
    filtered_words : list[str]
        List of individual tokens after filtering.
    """
    # Read the file
    with open(file_path, 'r') as file:
        text = file.read().lower()  # Convert all characters to lowercase

    # Remove non-alphabetic characters, numbers, and multiple spaces
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text)

    # Tokenize the text
    words = word_tokenize(text)

    # Get English stopwords
    stop_words = set(stopwords.words('english'))

    # Filter words based on criteria
    filtered_words = [word for word in words if len(word) > 2 and word not in stop_words]

    # Join the filtered words
    processed_text = ' '.join(filtered_words)

    return processed_text, filtered_words


# ---------------------------------------------------------------------------
# Save processed text
# ---------------------------------------------------------------------------

def save_processed_text(processed_text, output_file):
    """Write the processed text string to a file."""
    with open(output_file, 'w') as file:
        file.write(processed_text)


# ---------------------------------------------------------------------------
# Vocabulary creation
# ---------------------------------------------------------------------------

def create_vocabulary(words):
    """Return a set of unique words (the vocabulary)."""
    vocabulary = set(words)
    return vocabulary


# ---------------------------------------------------------------------------
# Visualisation — Word Cloud
# ---------------------------------------------------------------------------

def generate_wordcloud(processed_text):
    """Display a word-cloud image of the given text."""
    wordcloud = WordCloud(width=800, height=800,
                          background_color='white',
                          stopwords=set(stopwords.words('english')),
                          min_font_size=10).generate(processed_text)

    plt.figure(figsize=(8, 8), facecolor=None)
    plt.imshow(wordcloud)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.show()


# ---------------------------------------------------------------------------
# Visualisation — Top-10 Bar Chart
# ---------------------------------------------------------------------------

def display_top_words_bar_chart(word_list):
    """Show a horizontal bar chart of the 10 most frequent words."""
    word_counts = Counter(word_list)
    most_common_words = word_counts.most_common(10)

    top_words, top_counts = zip(*most_common_words)

    plt.figure(figsize=(10, 6))
    plt.bar(top_words, top_counts, color='skyblue')
    plt.xlabel('Words')
    plt.ylabel('Frequency')
    plt.title('Top 10 Used Words')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    file_path = 'autocorrect.txt'  # Input text file

    processed_text, word_list = preprocess_text(file_path)
    save_processed_text(processed_text, 'processed.txt')
    print("Processed text saved to processed.txt")

    vocabulary = create_vocabulary(word_list)
    print("Number of unique words:", len(vocabulary))

    generate_wordcloud(processed_text)
    display_top_words_bar_chart(word_list)
