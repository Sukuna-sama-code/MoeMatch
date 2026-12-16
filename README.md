<div align="center"> <img src="static/aether_lick.jpeg" alt="MoeMatch Logo" width="88" style="border-radius: 50%;" /> <h1>MoeMatch — All-Genre Hybrid ML Anime Recommendation Engine</h1> <p> <strong>CPU-first multi-channel machine learning recommender across 19,956 anime, 21 genres, and 52 themes — wrapped in a pastel 3D glassmorphic FastAPI web app.</strong> </p>

<p> <a href="https://moematch-anime-engine.onrender.com/"><strong>🚀 Live Demo on Render</strong></a> • <a href="#-screenshots"><strong>📸 Screenshots</strong></a> • <a href="#-ml-architecture"><strong>🧠 ML Architecture</strong></a> • <a href="#-quick-start"><strong>⚡ Quick Start</strong></a> </p>

<p> <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.13" /> <img src="https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /> <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" /> <img src="https://img.shields.io/badge/Catalog-19,956%20Anime-ff8fb8?style=flat-square" alt="19,956 Anime" /> <img src="https://img.shields.io/badge/Latency-%3C%2050ms%20CPU-8fd3ff?style=flat-square" alt="< 50ms CPU" /> </p> </div>

---

## ✨ Live App

Try it live here: **<https://moematch-anime-engine.onrender.com/>**

> **Note:** Hosted on Render's free tier — if the app has been idle for 15+ minutes, the first load may take \~30–60 seconds to wake up. Once awake, recommendations run in under **50 ms**.

---

## 📸 Screenshots

### 3D Hero Stage & Genre Discovery

![MoeMatch Hero Stage and Genre Bar](docs/screenshots/hero.png)

### Hybrid Recommendations ("Because You Loved...")

![MoeMatch Picked For You Shelf](docs/screenshots/picks.png)

---

## 🎯 Key Features

* **All-Genre Coverage (19,956 Titles):** Harmonizes and deduplicates MyAnimeList 2025 + 2026 datasets across all **21 MAL genres**, **52 themes**, and **5 demographics** without dropping classics or niche categories.
* **1–3 Seed Taste Blending:** Pick a single favorite anime or blend up to 3 distinct titles (e.g., *Steins;Gate* + *Cowboy Bebop*) by averaging their unit feature vectors.
* **Zero Sequel Pollution & Season-1 Entry Points:** Automatic `franchise_key` deduplication prevents sequels, movies, and OVAs from flooding results, while canonical entry-point resolution upgrades recommended franchises to Season 1 (curing MAL sequel survivorship bias).
* **Semantic Mood Matcher:** Choose 1–3 moods (*Cozy & soft*, *Cry a little*, *Hype me up*, *Slow burn*, *Weird & surreal*, *Found family*, *Underdog arc*, *Pure chaos*) to re-rank the catalog via 1,566-D mood-anchor centroid blending.
* **Sub-3ms Bilingual Instant Search (`⌘K` / `Ctrl+K`):** Search across English and Romaji titles with flagship Season-1 ranking and full ML controls (*Hidden Gems ↔ Mainstream* slider, genre/format/year/episode filters, NSFW safety toggle).
* **Explainable Match Breakdown + Live Jikan v4:** Every recommendation displays a calibrated Match %, shared genre/theme pills, per-channel similarity bars (`Plot`, `Themes`, `Genres`), cleaned synopsis, and a rate-limited cached Jikan v4 lookup for live airing status and trailers.
* **Pastel 3D Glassmorphic UI:** Features falling sakura petals, 3D mouse-tilt hero stage, 1400px 3D coverflow carousel, conic-gradient match rings, and interactive Watchlist + Weekly Recap tracking.
* **Built-In Accounts & Guest Mode:** Lightweight SQLite + PBKDF2-HMAC-SHA256 authentication with signed `HttpOnly` cookies syncs Watchlist, Weekly Recap, and Mood History per user, while guests can browse immediately with `localStorage` persistence.

---

## 🧠 ML Architecture

MoeMatch uses a **CPU-first, multi-channel hybrid content engine** (`19,956 × 1,566` `float32` CSR sparse matrix) that never materializes an $N \times N$ dense matrix in memory:

| Channel | Representation | Weight ($w_c$) |
| :--- | :--- | :---: |
| **Synopsis (Plot)** | `TfidfVectorizer` (1–2 n-grams, 25k features, sublinear TF) $\rightarrow$ `TruncatedSVD(300)` | `0.36` |
| **Themes** | `MultiLabelBinarizer` + mean-scaled smooth IDF + damped L2 ($\alpha = 0.35$) | `0.30` |
| **Genres** | `MultiLabelBinarizer` + mean-scaled smooth IDF + damped L2 ($\alpha = 0.35$) | `0.22` |
| **Context** | `Demographics` (`0.45`) + `Studios` (`0.35`) + `Decade` (`0.20`), independently normalized | `0.12` |

### Scoring & Ranking Pipeline

1. **Exact Dot-Product Weighting:** Each normalized block is scaled by $\sqrt{w_c}$ before horizontal stacking and final row-wise L2 normalization, ensuring missing metadata channels never penalize sparse titles and inner-product weights match the exact `0.36 / 0.30 / 0.22 / 0.12` shares.
2. **Damped L2 Tag Normalization:** Applying $x_i = \frac{v_i}{\sqrt{\|v_i\|_2^2 + 0.35}}$ prevents single-tag overlaps (e.g., sharing only `School`) from inflating to a `1.00` theme match.
3. **Bayesian Quality Prior:** Computes a quality prior using imputed `effective_votes` ($v$) and `score` ($R$), with $m$ set to the 60th percentile of votes and $C$ as the global mean score:

   $$
   W = \frac{v}{v + m} R + \frac{m}{v + m} C
   $$
4. **Hybrid Re-Ranking:** Retrieves the top 150 cosine neighbors via `NearestNeighbors(metric="cosine", algorithm="brute")` (with an exact sparse-mask fallback for strict filters) and ranks candidates by:

   $$
   \text{final\_score} = (1 - \lambda)\cdot \text{cosine\_similarity} + \lambda \cdot W_{\text{norm}}
   $$

   with default $\lambda = 0.22$ (adjustable from `0.00` Hidden Gems to `0.40` Mainstream in the UI), mapped through a monotonic PCHIP curve for human-readable Match % badges.

---

## 📁 Project Structure

```text
ML_Anime_Recom_eng/
├── server.py                  # FastAPI backend, ML lifespan loader, SQLite auth & Jikan v4 proxy
├── static/
│   ├── index.html             # Pastel 3D glassmorphic frontend (Hero, Coverflow, Moods, Watchlist)
│   └── aether_lick.jpeg       # App brand logo & favicon
├── src/
│   ├── audit_raw.py           # Raw CSV schema & overlap auditor
│   ├── data_prep.py           # 2025 + 2026 harmonization, franchise_key & effective_votes pipeline
│   ├── features.py            # Multi-channel feature builder & artifact serializer
│   └── recommender.py         # AnimeRecommender engine, hybrid ranking & entry-point resolution
├── artifacts/                 # Precomputed sparse matrices, SVD/IDF transformers & lookup tables
├── data/
│   └── anime_master.parquet   # Cleaned unified catalog (19,956 rows, ~50 ms load time)
├── tests/
│   ├── eval_engine.py         # 12/12 automated data-invariant & ML benchmark checks
│   └── test_api.py            # 9/9 FastAPI endpoint, auth & frontend checks
├── Dockerfile                 # Portable python:3.13-slim production container
├── render.yaml                # Render Blueprint configuration
└── requirements-deploy.txt    # Pinned production dependencies
```

---

## ⚡ Quick Start (Local)

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements-deploy.txt
```

### 2. Run the Server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open **<http://127.0.0.1:8000>** in your browser.

### 3. Run Verification Tests

```bash
python tests/eval_engine.py   # 12/12 core ML & data-invariant checks
python tests/test_api.py      # 9/9 FastAPI & auth round-trip checks
```

---

## 🐳 Docker & Deployment

Built for single-command deployment on **Render** (`render.yaml`) or any Docker host:

```bash
docker build -t moematch .
docker run -p 8000:8000 moematch
```

---

## 📄 License

MIT License — feel free to fork, customize, and build on top of MoeMatch.