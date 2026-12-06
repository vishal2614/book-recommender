"""Hybrid book recommender (ALS + Content + User-CF + Item-CF) used by the Streamlit app.

The class loads the artifacts written by Section 12 of the notebook and reproduces the hybrid evaluated there:
every model proposes its 50 best books, scores are rescaled to 0-1, multiplied by the tuned weights and added,
the popularity ranking tops up short lists, and the final list keeps 10 DISTINCT works the reader does not own.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from sklearn.preprocessing import normalize

POSITIVE_THRESHOLD = 7      # a rating >= 7 means "the reader liked the book"
POOL_SIZE = 50              # candidates each model proposes
TOP_K = 10                  # length of the final list
ALS_REGULARIZATION = 0.05   # same value the ALS model was trained with


class UnknownUserError(KeyError):
    """The User-ID is not in the training data (use recommend_from_books for new readers)."""


class HybridRecommender:
    COMPONENTS = ("user_cf", "item_cf", "als", "content")

    # ------------------------------------------------------------------ loading
    def __init__(self, artifact_dir: str | Path = "models/artifacts"):
        d = Path(artifact_dir)
        self.config = json.loads((d / "config.json").read_text())
        self.weights = self.config["hybrid_weights"]

        self.user_ids = np.load(d / "user_ids.npy")
        self.isbns = np.load(d / "catalogue_isbns.npy")
        self._user_row = {int(u): i for i, u in enumerate(self.user_ids)}
        self._isbn_idx = {str(i): k for k, i in enumerate(self.isbns)}
        self.n_items = len(self.isbns)

        self.catalogue = pd.read_csv(d / "book_catalogue.csv.gz", dtype={"ISBN": str})
        assert (self.catalogue["ISBN"].to_numpy() == self.isbns).all(), "catalogue and ISBN lookup are out of sync"
        self.work = pd.factorize(self.catalogue["Work-Key"])[0]
        self._search_text = (self.catalogue["Book-Title"].fillna("") + " " + self.catalogue["Book-Author"].fillna("")).str.lower()

        # Ratings and "already owned" matrices
        self.R = load_npz(d / "rating_matrix.npz").tocsr().astype(np.float32)
        self.seen = load_npz(d / "seen_matrix.npz").tocsr()
        self._R_binary = self.R.copy()
        self._R_binary.data[:] = 1.0
        self._Rn_T = normalize(self.R, norm="l2", axis=1).T.tocsr()          # for cosine similarity between readers
        self.item_counts = np.diff(self.R.tocsc().indptr)                     # explicit ratings per book

        # Item-Based CF: top-K neighbours of each book -> sparse book x book matrix
        nb_idx = np.load(d / "item_neighbors_idx.npy")
        nb_sim = np.load(d / "item_neighbors_sim.npy").astype(np.float32)
        valid = nb_idx >= 0
        rows = np.repeat(np.arange(nb_idx.shape[0]), nb_idx.shape[1]).reshape(nb_idx.shape)[valid]
        self._N = csr_matrix((nb_sim[valid], (rows, nb_idx[valid])), shape=(self.n_items, self.n_items))

        # ALS vectors (stored as float16 to save space)
        self._U = np.load(d / "als_user_factors.npy")
        self._V = np.load(d / "als_item_factors.npy").astype(np.float32)
        self._VtV = self._V.T @ self._V                                       # used to fold in new readers

        # Content model and popularity
        self._tfidf = load_npz(d / "tfidf_matrix.npz").tocsr()
        self._popularity = np.load(d / "popularity_ranking.npy")

    # ------------------------------------------------------------------ public API
    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._user_row

    def recommend_for_user(self, user_id: int, n: int = TOP_K) -> pd.DataFrame:
        """Full hybrid for a reader who is in the training data."""
        if not self.has_user(user_id):
            raise UnknownUserError(f"User-ID {user_id} is not in the training data")
        row = self._user_row[int(user_id)]
        idx, vals = self._row_profile(row)
        owned = self.seen.indices[self.seen.indptr[row]:self.seen.indptr[row + 1]]
        als_vector = self._U[row].astype(np.float32)
        return self._recommend(idx, vals, owned, als_vector, exclude_row=row, n=n)

    def recommend_from_books(self, isbns: list[str], ratings: list[float] | None = None, n: int = TOP_K) -> pd.DataFrame:
        """Hybrid for a NEW reader described only by books they like (ISBNs, optional ratings 1-10)."""
        ratings = ratings if ratings is not None else [10.0] * len(isbns)
        pairs = {self._isbn_idx[str(i)]: float(r) for i, r in zip(isbns, ratings) if str(i) in self._isbn_idx}
        if not pairs:
            raise ValueError("None of the given ISBNs is in the catalogue")
        idx = np.array(sorted(pairs), dtype=np.int32)
        vals = np.array([pairs[i] for i in idx], dtype=np.float32)
        als_vector = self._fold_in(idx, vals)
        return self._recommend(idx, vals, idx, als_vector, exclude_row=None, n=n)

    def popular_books(self, n: int = TOP_K) -> pd.DataFrame:
        """Most popular distinct works (weighted rating)."""
        chosen, works = [], set()
        for item in self._popularity:
            if self.work[item] not in works:
                works.add(self.work[item]); chosen.append(int(item))
                if len(chosen) == n:
                    break
        return self._frame(chosen, None)

    def search_books(self, query: str, limit: int = 15) -> pd.DataFrame:
        """Find books by title/author words. Best-known edition of each work first."""
        mask = np.ones(self.n_items, dtype=bool)
        for token in query.lower().split():
            mask &= self._search_text.str.contains(token, regex=False).to_numpy()
        hits = np.flatnonzero(mask)
        hits = hits[np.argsort(-self.item_counts[hits], kind="stable")]
        seen_works, keep = set(), []
        for item in hits:
            if self.work[item] not in seen_works:
                seen_works.add(self.work[item]); keep.append(int(item))
                if len(keep) == limit:
                    break
        return self._frame(keep, None)

    def reader_history(self, user_id: int, n: int = 5) -> pd.DataFrame:
        """The reader's highest-rated books (for display)."""
        if not self.has_user(user_id):
            raise UnknownUserError(f"User-ID {user_id} is not in the training data")
        row = self._user_row[int(user_id)]
        idx, vals = self._row_profile(row)
        order = np.argsort(-vals, kind="stable")[:n]
        frame = self._frame([int(i) for i in idx[order]], None)
        frame["rating"] = vals[order].astype(int)
        return frame

    # ------------------------------------------------------------------ core
    def _row_profile(self, row):
        s, e = self.R.indptr[row], self.R.indptr[row + 1]
        return self.R.indices[s:e], self.R.data[s:e]

    def _recommend(self, idx, vals, owned_idx, als_vector, exclude_row, n):
        owned_mask = np.zeros(self.n_items, dtype=bool)
        owned_mask[owned_idx] = True
        owned_works = set(self.work[owned_idx].tolist())

        pools = {
            "user_cf": self._user_cf(idx, vals, exclude_row, owned_mask),
            "item_cf": self._item_cf(idx, vals, owned_mask),
            "als": self._als(als_vector, owned_mask),
            "content": self._content(idx, vals, owned_mask),
        }

        # Weighted sum of the rescaled scores; keep each model's share to explain the result
        total, parts = {}, {name: {} for name in self.COMPONENTS}
        for name, (items, scores) in pools.items():
            w = self.weights[name]
            if w == 0 or len(items) == 0:
                continue
            low, high = scores.min(), scores.max()
            scaled = (scores - low) / (high - low) if high > low else np.ones_like(scores)
            for item, s in zip(items, scaled):
                total[int(item)] = total.get(int(item), 0.0) + w * float(s)
                parts[name][int(item)] = w * float(s)
        ranked = [i for i, _ in sorted(total.items(), key=lambda kv: -kv[1])][:POOL_SIZE]
        ranked += [int(i) for i in self._popularity[:100]]                       # popularity fallback

        chosen, works = [], set()
        for item in ranked:
            w = self.work[item]
            if owned_mask[item] or w in owned_works or w in works:
                continue
            works.add(w); chosen.append(item)
            if len(chosen) == n:
                break
        return self._frame(chosen, {"score": total, **{f"from_{k}": v for k, v in parts.items()}})

    # ---- the four models (each returns up to 50 (items, scores), best first) ----
    def _top(self, scores, k=POOL_SIZE):
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return top[scores[top] > 0], scores[top][scores[top] > 0]

    def _sparse_scores(self, numerator, denominator, shrink, owned_mask):
        numerator.sort_indices(); denominator.sort_indices()
        items = numerator.indices
        scores = numerator.data / (denominator.data + shrink)                 # damped weighted average
        keep = ~owned_mask[items]
        items, scores = items[keep], scores[keep]
        if len(items) == 0:
            return items, scores
        order = np.argsort(-scores, kind="stable")[:POOL_SIZE]
        return items[order], scores[order]

    def _user_cf(self, idx, vals, exclude_row, owned_mask):
        cfg = self.config["user_cf"]
        query = csr_matrix((vals, (np.zeros(len(idx), dtype=np.int32), idx)), shape=(1, self.n_items))
        sims = (normalize(query, norm="l2", axis=1) @ self._Rn_T).toarray().ravel()
        if exclude_row is not None:
            sims[exclude_row] = 0.0                                           # a reader is not their own neighbour
        k = cfg["n_neighbors"]
        neighbours = np.argpartition(-sims, k - 1)[:k]
        neighbours = neighbours[sims[neighbours] > 0]
        weights = csr_matrix((sims[neighbours], (np.zeros(len(neighbours), dtype=np.int32), neighbours)),
                             shape=(1, self.R.shape[0]))
        return self._sparse_scores((weights @ self.R).tocsr(), (weights @ self._R_binary).tocsr(), cfg["shrink"], owned_mask)

    def _item_cf(self, idx, vals, owned_mask):
        cfg = self.config["item_cf"]
        order = np.argsort(-vals, kind="stable")[:cfg["n_seeds"]]             # the reader's best-rated books
        zeros = np.zeros(len(order), dtype=np.int32)
        seeds = csr_matrix((vals[order], (zeros, idx[order])), shape=(1, self.n_items))
        seeds_binary = csr_matrix((np.ones(len(order), np.float32), (zeros, idx[order])), shape=(1, self.n_items))
        return self._sparse_scores((seeds @ self._N).tocsr(), (seeds_binary @ self._N).tocsr(), cfg["shrink"], owned_mask)

    def _als(self, vector, owned_mask):
        if not vector.any():
            return np.array([], dtype=int), np.array([], dtype=np.float32)    # reader unknown to ALS
        scores = self._V @ vector
        scores = scores - scores.min() + 1.0
        scores[owned_mask] = -1.0
        return self._top(scores)

    def _content(self, idx, vals, owned_mask):
        liked = vals >= POSITIVE_THRESHOLD
        weights = np.where(liked, vals, 0.0) if liked.any() else vals       # fall back to all ratings
        w = csr_matrix((weights.astype(np.float32), (np.zeros(len(idx), dtype=np.int32), idx)), shape=(1, self.n_items))
        profile = normalize(w @ self._tfidf, norm="l2", axis=1)
        scores = (self._tfidf @ profile.T).toarray().ravel()
        scores[owned_mask] = -1.0
        return self._top(scores)

    def _fold_in(self, idx, vals):
        """ALS vector for a new reader from the books they like (same update ALS uses for a user)."""
        liked = vals >= POSITIVE_THRESHOLD
        if not liked.any():
            return np.zeros(self._V.shape[1], dtype=np.float32)
        weight = float(self.config["als"]["explicit_weight"])
        liked_vectors = self._V[idx[liked]]
        A = self._VtV + (weight - 1.0) * liked_vectors.T @ liked_vectors + ALS_REGULARIZATION * np.eye(self._V.shape[1], dtype=np.float32)
        return np.linalg.solve(A, weight * liked_vectors.sum(axis=0)).astype(np.float32)

    # ---- output ----
    def _frame(self, items, extras):
        c = self.catalogue.iloc[items]
        out = pd.DataFrame({
            "ISBN": c["ISBN"].to_numpy(), "Title": c["Book-Title"].to_numpy(), "Author": c["Book-Author"].to_numpy(),
            "Year": c["Year-Of-Publication"].to_numpy(), "Publisher": c["Publisher"].to_numpy(),
            "Image": c["Image-URL-M"].to_numpy(),
        })
        if extras:
            for name, mapping in extras.items():
                out[name] = [round(mapping.get(int(i), 0.0), 4) for i in items]
        out.insert(0, "Rank", np.arange(1, len(out) + 1))
        return out
