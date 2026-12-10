"""
Content-Based Movie Recommendation Engine
Trained on a real dataset of 1000 movies (title, genre, description, director,
actors). Uses TF-IDF vectorization + Cosine Similarity to find movies with
similar "content" to a given movie.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the real 1000-movie dataset
movies = pd.read_csv("imdb_1000.csv")
movies["Genre"] = movies["Genre"].fillna("")
movies["Description"] = movies["Description"].fillna("")
movies["Director"] = movies["Director"].fillna("")

# 2. Combine relevant text fields into one "tags" string per movie
movies["tags"] = (
    movies["Genre"].str.replace(",", " ", regex=False) + " " +
    movies["Description"] + " " +
    movies["Director"]
).str.lower()

# 3. Convert tags into TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(movies["tags"])

# 4. Precompute similarity matrix (1000 x 1000)
similarity_matrix = cosine_similarity(tfidf_matrix)

# Lookup: lowercase title -> dataframe index (first occurrence wins for duplicates)
title_to_index = {}
for i, t in enumerate(movies["Title"]):
    key = t.lower()
    if key not in title_to_index:
        title_to_index[key] = i


def get_all_titles():
    return movies["Title"].tolist()


def recommend(movie_title, top_n=6):
    """Return top_n movies most similar to the given movie title."""
    key = movie_title.strip().lower()
    if key not in title_to_index:
        return None

    idx = title_to_index[key]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:top_n]

    results = []
    for i, score in scores:
        row = movies.iloc[i]
        results.append({
            "title": row["Title"],
            "genre": row["Genre"],
            "year": int(row["Year"]),
            "rating": row["Rating"],
            "description": row["Description"],
            "similarity": round(float(score), 3),
        })
    return results


if __name__ == "__main__":
    print(f"Loaded {len(movies)} movies.\n")
    choice = input("Enter a movie you like: ").strip()
    results = recommend(choice)
    if results is None:
        print(f"'{choice}' not found. Try an exact title from the dataset.")
    else:
        print(f"\nBecause you liked '{choice}', you might also enjoy:")
        for r in results:
            print(f" -> {r['title']} ({r['year']}) [{r['genre']}] "
                  f"similarity: {r['similarity']}")
