"""
Flask Web App for the Movie Recommender.
Run with: python app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request
from recommender import recommend, get_all_titles

app = Flask(__name__)
all_titles = sorted(get_all_titles())


@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    searched_movie = None
    not_found = False

    if request.method == "POST":
        searched_movie = request.form.get("movie", "").strip()
        results = recommend(searched_movie)
        if results is None:
            not_found = True

    return render_template(
        "index.html",
        titles=all_titles,
        results=results,
        searched_movie=searched_movie,
        not_found=not_found,
        total=len(all_titles),
    )


if __name__ == "__main__":
    app.run(debug=True)
