import pandas as pd
from recommender import MovieRecommender


def sample_data():
    ratings = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "movie_id": [10, 20, 10, 30, 20, 30],
        "rating": [5, 4, 4, 5, 5, 3],
    })
    movies = pd.DataFrame({
        "movie_id": [10, 20, 30, 40],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D"],
        "release_date": ["", "", "", ""],
        "genres": ["Drama", "Comedy", "Action", "Mystery"],
    })
    return ratings, movies


def test_all_methods_return_unseen_movies():
    ratings, movies = sample_data()
    recommender = MovieRecommender(ratings, movies)
    watched = set(ratings.loc[ratings.user_id == 1, "movie_id"])
    for method in [
        "Popularity Baseline",
        "Item-Based Collaborative Filtering",
        "Matrix Factorization (SVD)",
    ]:
        result = recommender.recommend(1, method, top_k=5)
        assert not set(result.movie_id).intersection(watched)


def test_unknown_user_raises_error():
    ratings, movies = sample_data()
    recommender = MovieRecommender(ratings, movies)
    try:
        recommender.recommend(999, "Popularity Baseline")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for unknown user")
