"""Download and load the MovieLens 100K dataset."""
from pathlib import Path
import zipfile
import requests
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
ZIP_PATH = DATA_DIR / "ml-100k.zip"
EXTRACTED_DIR = DATA_DIR / "ml-100k"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def ensure_dataset() -> Path:
    """Download and extract MovieLens 100K if it is not present."""
    ratings_file = EXTRACTED_DIR / "u.data"
    if ratings_file.exists():
        return EXTRACTED_DIR

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)

    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(DATA_DIR)
    return EXTRACTED_DIR


def load_data():
    folder = ensure_dataset()
    ratings = pd.read_csv(
        folder / "u.data", sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1"
    )
    movies = pd.read_csv(
        folder / "u.item", sep="|", header=None, encoding="latin-1",
        usecols=[0, 1, 2],
        names=["movie_id", "title", "release_date"]
    )
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western"
    ]
    genre_frame = pd.read_csv(
        folder / "u.item", sep="|", header=None, encoding="latin-1",
        usecols=list(range(5, 24)), names=genre_names
    )
    movies = pd.concat([movies, genre_frame], axis=1)
    movies["genres"] = movies[genre_names].apply(
        lambda row: ", ".join(name for name in genre_names if row[name] == 1),
        axis=1
    )
    movies = movies[["movie_id", "title", "release_date", "genres"]]
    return ratings, movies
