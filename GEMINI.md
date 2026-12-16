# Project Rules: All-Genre Anime Recommendation Engine

## Non-Negotiable ML & Data Invariants
1. NEVER assume CSV column names or delimiters. Always inspect headers, dtypes, and sample rows first.
2. CPU-first architecture: Do NOT assume CUDA/GPU availability. Use sparse matrices (`scipy.sparse`), `NearestNeighbors(metric="cosine")`, or batch-cached lightweight CPU embeddings (`all-MiniLM-L6-v2` / `TfidfVectorizer` + `TruncatedSVD`). Never materialize an N x N dense float64 similarity matrix in memory.
3. Zero sequel pollution: Recommending an anime must NOT flood the top 10 with its own seasons, movies, OVAs, or recaps unless explicitly requested. Implement franchise/root-title deduplication.
4. Preserve all genres: Never filter out niche genres, older classics, or non-Shounen demographics. Handle missing synopses or scores gracefully without dropping valid titles.
5. Reproducible artifacts: Save processed datasets as `.parquet` and vectorizers/matrices via `joblib` / `.npz` inside `artifacts/` so inference starts in under 2 seconds.
6. Verification required: Every pipeline change must pass `pytest` or `python tests/eval_engine.py` before marking a task complete.

## Code & UI Standards
- Modular layout: `src/data_prep.py`, `src/features.py`, `src/recommender.py`, `tests/eval_engine.py`, `app.py`.
- Python type hints and docstrings on all public functions.
- UI aesthetic: MoeMatch pastel sakura glassmorphic web frontend (`server.py` + `static/index.html`, `#fff7fc` radial candy gradients, `Baloo 2` + `Zen Maru Gothic` typography, `#ff8fb8` pink / `#c79cff` lilac / `#8fd3ff` sky accents, falling petals, 3D tilt stage & 1400px coverflow), alongside `app.py` Streamlit companion UI.
