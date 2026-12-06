# 📚 Book Recommendation System

A hybrid recommender built on the Book-Crossing dataset (278k readers, 271k books, 1.1M ratings), served with Streamlit.

**Result:** Hit Rate@10 of **0.0515** on held-out books, up from 0.0116 for the earlier collaborative-filtering hybrid (4.4x), with a validated pipeline and a tested app.

## What it does
| Mode | For whom | How |
|---|---|---|
| Existing reader | A User-ID from the dataset | Full hybrid |
| New reader | Anyone: search and pick books you like | Same hybrid, built from the picked books (a temporary ALS vector is computed on the fly) |
| Popular books | Everyone | Weighted-rating ranking, one edition per book |

Every list contains **10 distinct books**: books the reader already has, and other editions of the same book, are removed. Each recommendation shows which models pushed it up the list.

## The model
A weighted blend of four recommenders (weights tuned on a validation split, not the test set):

| Component | Weight | Idea |
|---|---|---|
| ALS (256 factors) | 0.3 | Matrix factorisation; also learns from the 0-rating interactions (implicit feedback) |
| Content (TF-IDF title + author) | 0.4 | "Books like the ones you liked" |
| User-Based CF (400 neighbours) | 0.2 | "Readers like you liked these" (damped weighted average) |
| Item-Based CF (50 neighbours) | 0.1 | "Books similar to your favourites" |

A popularity ranking tops up any list that is still short.

## Results (27,303 held-out test readers, one hidden liked book each)
| Model | Hit Rate@10 | NDCG@10 | Coverage |
|---|---|---|---|
| Popularity | 0.0054 | 0.0026 | 0.0003 |
| Item-Based CF | 0.0146 | 0.0104 | 0.457 |
| Content-Based | 0.0257 | 0.0149 | 0.457 |
| User-Based CF | 0.0405 | 0.0264 | 0.235 |
| ALS (implicit) | 0.0425 | 0.0271 | 0.056 |
| **Hybrid** | **0.0515** (95% CI 0.0489-0.0542) | **0.0333** | 0.371 |

The upper limit for any model is 0.792: about 21% of hidden books have no other rating in the training data.

**Verification of the deployed code** (`src/recommender.py`)
- Replaying all 27,303 test readers through `HybridRecommender` gives **0.0513**, matching the notebook (0.0515).
- New-reader mode (built only from a reader's liked books): about 0.052 on a 1,000-reader sample (±0.014); without the ALS fold-in it drops to 0.044.
- About 26 ms per recommendation; about 570 MB of memory after loading.
- 7 unit tests (`pytest -q`) and a headless Streamlit test of every mode.

## Project structure
```
app.py                    Streamlit app
src/recommender.py        HybridRecommender (loads the artifacts and blends the models)
tests/                    unit tests
models/artifacts/         trained models (created by the notebook, Section 12)
notebooks/                full workflow: cleaning, EDA, features, models, evaluation
requirements.txt          app requirements
requirements-notebook.txt notebook requirements
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The app needs the files in `models/artifacts/`. To rebuild them, download the Book-Crossing CSVs into `data/`, `pip install -r requirements-notebook.txt` and run the notebook (about 30 minutes on one CPU core).

## Deploy
- **Hugging Face Spaces (recommended):** create a Space with the *Streamlit* SDK, push this repo (model files go through Git LFS; `.gitattributes` is included) and add this header to the Space's `README.md`:
  ```
  ---
  title: Book Recommender
  emoji: 📚
  sdk: streamlit
  app_file: app.py
  ---
  ```
  Free Spaces have far more memory than the app needs (~0.6 GB).
- **Streamlit Community Cloud:** works in principle, but the free tier's 1 GB memory limit is tight for this app.
- **GitHub:** the largest model file is 71 MB, under GitHub's 100 MB limit, but use Git LFS so the history stays small.

## Limitations
- Offline metrics only; a hidden book that is not found can still be a good recommendation.
- The data is from 2004. Cover images come from the Amazon URLs in the dataset and many may be missing.
- Readers with very little history get weaker recommendations.
- The content model can fill a list with one author; an author cap is a natural next step.
- Titles contain some character-encoding noise that comes from the source data.

## Data
Cai-Nicolas Ziegler et al., *Book-Crossing dataset* (2004).
