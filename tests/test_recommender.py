"""Run with:  pytest -q   (needs the files in models/artifacts)"""
from pathlib import Path

import numpy as np
import pytest

from src.recommender import HybridRecommender, UnknownUserError

ARTIFACTS = Path(__file__).resolve().parents[1] / "models" / "artifacts"
pytestmark = pytest.mark.skipif(not ARTIFACTS.exists(), reason="artifacts not found - run the notebook first")


@pytest.fixture(scope="module")
def rec():
    return HybridRecommender(ARTIFACTS)


def sample_users(rec, n=20):
    return [int(u) for u in rec.user_ids[np.random.default_rng(0).permutation(len(rec.user_ids))[:n]]]


def test_weights_sum_to_one(rec):
    assert sum(rec.weights.values()) == pytest.approx(1.0)


def test_lists_have_ten_distinct_unowned_books(rec):
    for user in sample_users(rec):
        out = rec.recommend_for_user(user)
        row = rec._user_row[user]
        owned = set(rec.seen.indices[rec.seen.indptr[row]:rec.seen.indptr[row + 1]])
        items = [rec._isbn_idx[i] for i in out["ISBN"]]
        works = [rec.work[i] for i in items]
        assert len(out) == 10
        assert len(set(works)) == 10                       # no repeated edition
        assert not owned & set(items)                      # nothing the reader already owns
        assert not {rec.work[i] for i in owned} & set(works)


def test_unknown_user_raises(rec):
    with pytest.raises(UnknownUserError):
        rec.recommend_for_user(-5)
    with pytest.raises(UnknownUserError):          # regression: the app calls this first
        rec.reader_history(-5)


def test_new_reader_flow(rec):
    liked = list(rec.search_books("harry potter", limit=2)["ISBN"])
    out = rec.recommend_from_books(liked)
    assert len(out) == 10
    assert not set(liked) & set(out["ISBN"])


def test_new_reader_with_unknown_isbns_fails_cleanly(rec):
    with pytest.raises(ValueError):
        rec.recommend_from_books(["0000000000"])


def test_search_and_popular_return_distinct_works(rec):
    for frame in (rec.search_books("king"), rec.popular_books(10)):
        works = [rec.work[rec._isbn_idx[i]] for i in frame["ISBN"]]
        assert len(works) == len(set(works)) and len(works) > 0


def test_recommendations_are_deterministic(rec):
    user = sample_users(rec, 1)[0]
    assert rec.recommend_for_user(user)["ISBN"].tolist() == rec.recommend_for_user(user)["ISBN"].tolist()
