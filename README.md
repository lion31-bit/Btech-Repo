# Movie Recommender AI 🎬

An AI project that recommends movies similar to one you already like — now
with a **real 1000-movie dataset** and a **local website (Flask)** to demo it.

## How it works
1. Loads `imdb_1000.csv` — a real dataset of 1000 movies (title, genre,
   description, director, actors, rating, year).
2. Combines genre + description + director into one text field per movie.
3. **TF-IDF** (Term Frequency–Inverse Document Frequency) converts that text
   into numeric vectors representing each movie's "content."
4. **Cosine Similarity** compares vectors — movies with closer vectors
   (similar genre/plot/director) are considered more similar.
5. A Flask web app lets you type a movie and see the top 6 similar movies
   with poster-style cards.

## Tech stack
- Python 3, pandas, scikit-learn (TF-IDF, Cosine Similarity)
- Flask (web server + HTML templates)

## Setup & Usage

```bash
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

- Type a movie title (autocomplete suggests real titles from the dataset)
- Click "Recommend"
- See similar movies with genre, year, rating, description & similarity score

### Command-line version (no browser needed)
```bash
python recommender.py
```

## Why this is a good AI/ML project
- Uses a **real dataset** (not hand-made data) — 1000 actual movies
- Demonstrates **text vectorization** and **similarity-based recommendation**,
  the same core idea behind Netflix/Spotify-style "Because you watched X..."
  features (simplified)
- Has a working, presentable **web interface** for live demo

## Possible extensions (for viva questions)
- Add collaborative filtering (user ratings) for a hybrid recommender
- Use word embeddings (Word2Vec/BERT) instead of TF-IDF for deeper semantics
- Add movie posters via an API
- Deploy the Flask app online (Render/Railway/PythonAnywhere)

## Author
Alfaiz — B.Tech (CSL), Career Point University
