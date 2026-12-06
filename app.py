"""Streamlit app for the hybrid book recommender.  Run:  streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.recommender import HybridRecommender

st.set_page_config(page_title="Book Recommender", page_icon="📚", layout="wide")

SOURCE_NAMES = {"from_als": "taste model (ALS)", "from_content": "similar title/author",
                "from_user_cf": "similar readers", "from_item_cf": "similar books"}


@st.cache_resource(show_spinner="Loading the models (first start only)...")
def load_recommender() -> HybridRecommender:
    return HybridRecommender(Path(__file__).parent / "models" / "artifacts")


rec = load_recommender()


def why(row: pd.Series) -> str:
    """Short explanation: which models pushed this book up the list."""
    parts = sorted(((row[c], name) for c, name in SOURCE_NAMES.items() if c in row and row[c] > 0), reverse=True)
    return "Because of: " + ", ".join(name for _, name in parts[:2]) if parts else "Popular choice"


def show_cover(url: str) -> None:
    """Show a cover image; works on both newer and older Streamlit versions."""
    try:
        st.image(url, width="stretch")
    except Exception:
        st.image(url, use_container_width=True)


def show_books(books: pd.DataFrame, explain: bool = False, columns: int = 5) -> None:
    """Display books as a grid of cover cards."""
    for start in range(0, len(books), columns):
        cols = st.columns(columns)
        for col, (_, book) in zip(cols, books.iloc[start:start + columns].iterrows()):
            with col:
                if isinstance(book["Image"], str) and book["Image"].startswith("http"):
                    show_cover(book["Image"].replace("http://", "https://"))   # https pages block http images
                st.markdown(f"**{book['Title'][:80]}**")
                year = f" · {int(book['Year'])}" if pd.notna(book["Year"]) else ""
                st.caption(f"{book['Author']}{year}")
                if explain:
                    st.caption(why(book))


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📚 Book Recommender")
mode = st.sidebar.radio("Choose a mode", ["Existing reader", "New reader: pick books you like", "Popular books"])

with st.sidebar.expander("About this model"):
    weights = rec.weights
    st.write("**Hybrid recommender** that blends four models, then removes books you already have and "
             "repeated editions of the same book.")
    st.table(pd.DataFrame({"Model": ["ALS taste model", "Title/author similarity", "Similar readers", "Similar books"],
                           "Weight": [weights["als"], weights["content"], weights["user_cf"], weights["item_cf"]]}))
    results = pd.DataFrame(rec.config["test_results"]).set_index("Model")
    st.caption("Held-out test results (Book-Crossing, 27,303 readers)")
    st.dataframe(results[["Hit Rate@10", "NDCG@10"]].round(4))

# ----------------------------------------------------------------------------- modes
if mode == "Existing reader":
    st.header("Recommendations for an existing reader")
    st.write("Enter a Book-Crossing **User-ID** from the training data (or try a random example).")

    active_readers = rec.user_ids[np.diff(rec.R.indptr) >= 8]
    if "example_id" not in st.session_state:
        st.session_state.example_id = int(active_readers[0])
    if st.button("🎲 Try a random reader"):
        st.session_state.example_id = int(np.random.choice(active_readers))

    user_id = st.number_input("User-ID", min_value=1, step=1, value=st.session_state.example_id)
    if rec.has_user(user_id):
        st.subheader("Books this reader rated highest")
        show_books(rec.reader_history(user_id, n=5).drop(columns=["Rank"]))
        st.subheader("Recommended for them")
        show_books(rec.recommend_for_user(user_id), explain=True)
    else:
        st.warning("This User-ID is not in the training data. Use **New reader: pick books you like** instead.")

elif mode == "New reader: pick books you like":
    st.header("Tell us a few books you liked")
    st.write("Search, add at least one book, and get recommendations. No account needed.")
    picked = st.session_state.setdefault("picked", {})

    query = st.text_input("Search by title or author", placeholder="e.g. harry potter, stephen king, dune")
    if query.strip():
        matches = rec.search_books(query, limit=8)
        if matches.empty:
            st.info("No books found. Try fewer words.")
        for _, book in matches.iterrows():
            left, right = st.columns([5, 1])
            left.write(f"**{book['Title'][:90]}** · {book['Author']}")
            if right.button("➕ Add", key=f"add_{book['ISBN']}"):
                picked[book["ISBN"]] = book["Title"]

    if picked:
        st.subheader("Your books")
        for isbn, title in list(picked.items()):
            left, right = st.columns([5, 1])
            left.write(f"✅ {title[:90]}")
            if right.button("Remove", key=f"rm_{isbn}"):
                del picked[isbn]
                st.rerun()
        st.subheader("Recommended for you")
        show_books(rec.recommend_from_books(list(picked)), explain=True)
    else:
        st.caption("Your list is empty.")

else:
    st.header("Popular books")
    st.write("The best-rated books with plenty of ratings (one edition of each).")
    show_books(rec.popular_books(10))

st.divider()
st.caption("Data: Book-Crossing dataset (2004). Models: ALS + TF-IDF content + user/item collaborative filtering, "
           "tuned on a validation split and evaluated on held-out books.")
