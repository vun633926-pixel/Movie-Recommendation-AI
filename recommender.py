"""Recommendation algorithms for MovieLens 100K."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame, random_state=42):
        self.ratings = ratings.copy()
        self.movies = movies.copy()
        self.random_state = random_state
        self.user_item = self.ratings.pivot_table(
            index="user_id", columns="movie_id", values="rating", fill_value=0
        )
        self.movie_ids = self.user_item.columns.to_numpy()
        self.user_ids = self.user_item.index.to_numpy()
        self.matrix = self.user_item.to_numpy(dtype=float)
        self.movie_similarity = None
        self.svd_scores = None
        self._fit_item_similarity()
        self._fit_svd()

    def _fit_item_similarity(self):
        # Each row represents one movie and each column one user.
        self.movie_similarity = cosine_similarity(self.matrix.T)
        np.fill_diagonal(self.movie_similarity, 0.0)

    def _fit_svd(self):
        min_dim = min(self.matrix.shape)
        if min_dim < 2:
            self.svd_scores = self.matrix.copy()
            return
        components = min(40, min_dim - 1)
        model = TruncatedSVD(n_components=components, random_state=self.random_state)
        user_factors = model.fit_transform(self.matrix)
        self.svd_scores = user_factors @ model.components_

    def _user_row(self, user_id):
        positions = np.where(self.user_ids == int(user_id))[0]
        if len(positions) == 0:
            raise ValueError("User ID không tồn tại trong dữ liệu.")
        return int(positions[0])

    def _format(self, scores, user_id, top_k=10):
        row = self._user_row(user_id)
        watched = set(self.ratings.loc[
            self.ratings.user_id == int(user_id), "movie_id"
        ].astype(int))
        score_map = dict(zip(self.movie_ids, np.asarray(scores, dtype=float)))
        candidates = [
            (int(movie_id), float(score))
            for movie_id, score in score_map.items()
            if int(movie_id) not in watched and np.isfinite(score)
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        result = pd.DataFrame(candidates[:top_k], columns=["movie_id", "score"])
        result = result.merge(self.movies, on="movie_id", how="left")
        result.insert(0, "rank", np.arange(1, len(result) + 1))
        return result

    def popularity(self, user_id, top_k=10):
        stats = self.ratings.groupby("movie_id")["rating"].agg(["mean", "count"])
        global_mean = float(self.ratings.rating.mean())
        min_votes = float(stats["count"].quantile(0.60))
        stats["score"] = (
            stats["count"] / (stats["count"] + min_votes) * stats["mean"]
            + min_votes / (stats["count"] + min_votes) * global_mean
        )
        all_scores = pd.Series(stats["score"].to_dict())
        scores = np.array([all_scores.get(mid, global_mean) for mid in self.movie_ids])
        return self._format(scores, user_id, top_k)

    def item_based(self, user_id, top_k=10):
        row = self._user_row(user_id)
        user_ratings = self.matrix[row]
        rated_indices = np.flatnonzero(user_ratings > 0)
        if len(rated_indices) == 0:
            return self.popularity(user_id, top_k)

        # Weighted average of similarity to movies the user has rated.
        similarities = self.movie_similarity[:, rated_indices]
        numerator = similarities @ user_ratings[rated_indices]
        denominator = np.abs(similarities).sum(axis=1) + 1e-9
        scores = numerator / denominator
        return self._format(scores, user_id, top_k)

    def matrix_factorization(self, user_id, top_k=10):
        row = self._user_row(user_id)
        return self._format(self.svd_scores[row], user_id, top_k)

    def recommend(self, user_id, method="Popularity Baseline", top_k=10):
        methods = {
            "Popularity Baseline": self.popularity,
            "Item-Based Collaborative Filtering": self.item_based,
            "Matrix Factorization (SVD)": self.matrix_factorization,
        }
        if method not in methods:
            raise ValueError("Thuật toán không được hỗ trợ.")
        return methods[method](user_id, top_k)
