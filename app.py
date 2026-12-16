"""Interactive Obsidian Slate Streamlit Frontend (`app.py`).

Optimized for zero typing lag (<3 ms Python-side instant search replacing 18k-option
multiselect), locked 60 FPS scrolling (zero CSS backdrop-filter / blur layers, uniform
fixed-height 3-column card slots with +N tag overflow badges), and a centered 2-column
`@st.dialog(width="large")` Details & Live Jikan v4 Trailer modal.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
import threading
import time
from typing import Any
import unicodedata
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.data_prep import DEFAULT_OUTPUT_PARQUET
from src.features import DEFAULT_ARTIFACTS_DIR
from src.recommender import DEFAULT_QUALITY_WEIGHT, SEQUEL_MARKER_RE, AnimeRecommender

st.set_page_config(
    page_title="AniPulse • All-Genre Anime Recommendation Engine",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inline dark obsidian SVG fallback poster (used when `image_url` is None or fails to load)
_SVG_RAW = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 420'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0%' stop-color='#0F172A'/>"
    "<stop offset='55%' stop-color='#131C31'/>"
    "<stop offset='100%' stop-color='#1E1B4B'/>"
    "</linearGradient></defs>"
    "<rect width='300' height='420' fill='url(#g)'/>"
    "<circle cx='150' cy='175' r='44' fill='none' stroke='#06B6D4' stroke-opacity='0.35' stroke-width='2'/>"
    "<text x='150' y='183' text-anchor='middle' fill='#06B6D4' font-family='sans-serif' font-size='26'>✦</text>"
    "<text x='150' y='248' text-anchor='middle' fill='#94A3B8' font-family='sans-serif' font-size='13' letter-spacing='1.5'>NO POSTER</text>"
    "</svg>"
)
PLACEHOLDER_POSTER_URI = f"data:image/svg+xml;utf8,{quote(_SVG_RAW)}"

STARTER_PRESETS: list[tuple[str, list[int], str]] = [
    ("⚔ Attack on Titan", [16498], "Dark survival action & mystery"),
    ("⏱ Steins;Gate", [9253], "Sci-fi time-travel thriller"),
    ("🎹 Your Lie in April", [23273], "Emotional music romance drama"),
    ("🎸 Bocchi the Rock!", [47917], "Slice-of-life band comedy"),
    ("✦ Blend: Steins;Gate + Bebop", [9253, 1], "Multi-seed sci-fi noir taste blend"),
]

FORMAT_OPTIONS: list[str] = ["TV", "Movie", "ONA", "OVA", "TV Special", "Special", "Unknown"]
FORMAT_SEARCH_BONUS: dict[str, float] = {
    "TV": 0.16,
    "Movie": 0.11,
    "ONA": 0.06,
    "OVA": 0.04,
    "TV Special": 0.01,
    "Special": 0.00,
    "Unknown": -0.05,
}

_JIKAN_LOCK = threading.Lock()
_LAST_JIKAN_TS: float = 0.0


@dataclass(frozen=True)
class EngineBundle:
    """Cached singleton bundle holding the ML recommender, synopses, and <3ms search index."""

    recommender: AnimeRecommender
    synopsis_by_id: dict[int, str | None]
    label_by_id: dict[int, str]
    short_title_by_id: dict[int, str]
    sfw_id_set: frozenset[int]
    all_id_set: frozenset[int]
    search_norm_primary: list[str]
    search_norm_romaji: list[str]
    search_tokens: list[frozenset[str]]
    search_prior: np.ndarray
    all_genres: list[str]
    all_demographics: list[str]
    min_year: int
    max_year: int
    cold_load_ms: float


def normalize_query_text(text: str) -> str:
    """ASCII-fold, lowercase, and collapse non-alphanumeric characters for fast title search."""
    decomposed = unicodedata.normalize("NFKD", text)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    collapsed = re.sub(r"[^a-z0-9]+", " ", no_marks.lower())
    return re.sub(r"\s+", " ", collapsed).strip()


def format_display_label(title: str, title_english: str | None, year_val: float) -> tuple[str, str]:
    """Return `(full_chip_label, short_header_title)` for an anime entry."""
    has_distinct_eng = bool(
        title_english
        and title_english.strip()
        and title_english.strip().casefold() != title.strip().casefold()
    )
    short_title = title_english.strip() if has_distinct_eng and title_english else title.strip()
    if has_distinct_eng and title_english:
        base = f"{title_english.strip()} ({title.strip()})"
    else:
        base = title.strip()

    if not np.isnan(year_val):
        return f"{base} • {int(year_val)}", short_title
    return base, short_title


@st.cache_resource(show_spinner=False)
def load_engine_bundle() -> EngineBundle:
    """Load `AnimeRecommender.from_artifacts()`, synopses, and pre-normalized search arrays once."""
    t0 = time.perf_counter()
    rec = AnimeRecommender.from_artifacts(DEFAULT_ARTIFACTS_DIR)

    syn_df = pd.read_parquet(DEFAULT_OUTPUT_PARQUET, columns=["mal_id", "synopsis"])
    synopsis_by_id: dict[int, str | None] = {
        int(mid): (None if pd.isna(syn) else str(syn))
        for mid, syn in zip(syn_df["mal_id"], syn_df["synopsis"])
    }

    log_mem = np.log1p(np.nan_to_num(rec.members, nan=0.0))
    max_log_mem = float(np.max(log_mem)) if len(log_mem) > 0 and np.max(log_mem) > 0 else 1.0
    pop_norm = (log_mem / max_log_mem).astype(np.float32)

    label_by_id: dict[int, str] = {}
    short_title_by_id: dict[int, str] = {}
    sfw_ids: list[int] = []
    all_ids: list[int] = []

    search_norm_primary: list[str] = []
    search_norm_romaji: list[str] = []
    search_tokens: list[frozenset[str]] = []
    search_prior = np.zeros(rec.n_items, dtype=np.float32)

    for i in range(rec.n_items):
        mid = int(rec.mal_ids[i])
        t_rom = rec.titles[i]
        t_eng = rec.titles_english[i]
        yr = float(rec.years[i])

        full_lbl, short_lbl = format_display_label(t_rom, t_eng, yr)
        label_by_id[mid] = full_lbl
        short_title_by_id[mid] = short_lbl

        all_ids.append(mid)
        if not rec.is_nsfw[i]:
            sfw_ids.append(mid)

        n_rom = normalize_query_text(t_rom)
        n_pri = normalize_query_text(t_eng) if t_eng else n_rom
        search_norm_primary.append(n_pri)
        search_norm_romaji.append(n_rom)

        toks = set(n_pri.split(" ")) | set(n_rom.split(" "))
        toks.discard("")
        search_tokens.append(frozenset(toks))

        fmt_bonus = FORMAT_SEARCH_BONUS.get(rec.types[i], 0.0)
        seq_pen = 0.14 if SEQUEL_MARKER_RE.search(t_rom) else 0.0
        search_prior[i] = float(pop_norm[i]) + fmt_bonus - seq_pen

    all_genres = sorted({g for seq in rec.genres for g in seq})
    all_demographics = sorted({d for seq in rec.demographics for d in seq})

    valid_years = rec.years[~np.isnan(rec.years)]
    min_yr = int(np.min(valid_years)) if len(valid_years) > 0 else 1961
    max_yr = int(np.max(valid_years)) if len(valid_years) > 0 else 2027

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return EngineBundle(
        recommender=rec,
        synopsis_by_id=synopsis_by_id,
        label_by_id=label_by_id,
        short_title_by_id=short_title_by_id,
        sfw_id_set=frozenset(sfw_ids),
        all_id_set=frozenset(all_ids),
        search_norm_primary=search_norm_primary,
        search_norm_romaji=search_norm_romaji,
        search_tokens=search_tokens,
        search_prior=search_prior,
        all_genres=all_genres,
        all_demographics=all_demographics,
        min_year=min_yr,
        max_year=max_yr,
        cold_load_ms=elapsed_ms,
    )


def search_catalog_instant(
    bundle: EngineBundle,
    raw_query: str,
    *,
    include_nsfw: bool,
    limit: int = 8,
) -> tuple[list[dict[str, Any]], float]:
    """Search 19,956 titles in <3 ms in Python, returning top `limit` flagship-ranked matches."""
    t0 = time.perf_counter()
    q = normalize_query_text(raw_query)
    if not q:
        return [], 0.0

    q_tokens = [tok for tok in q.split(" ") if tok]
    q_token_set = frozenset(q_tokens)
    n_q_toks = len(q_token_set)
    q_prefix_space = q + " "

    rec = bundle.recommender
    pri_list = bundle.search_norm_primary
    rom_list = bundle.search_norm_romaji
    tok_list = bundle.search_tokens
    priors = bundle.search_prior
    nsfw_arr = rec.is_nsfw

    scored: list[tuple[float, int]] = []
    for i in range(rec.n_items):
        if (not include_nsfw) and nsfw_arr[i]:
            continue

        p = pri_list[i]
        r = rom_list[i]

        if p == q or r == q:
            rel = 1.00
        elif p.startswith(q_prefix_space) or r.startswith(q_prefix_space):
            rel = 0.91
        elif p.startswith(q) or r.startswith(q):
            rel = 0.85
        elif q in p or q in r:
            rel = 0.74
        else:
            row_toks = tok_list[i]
            if n_q_toks > 0 and q_token_set.issubset(row_toks):
                rel = 0.68
            elif n_q_toks >= 2:
                ov = len(q_token_set & row_toks)
                rel = 0.50 * (ov / n_q_toks) if ov >= n_q_toks - 1 else 0.0
            else:
                rel = 0.0

        if rel > 0.0:
            scored.append((0.78 * rel + 0.22 * float(priors[i]), i))

    scored.sort(reverse=True)
    top_matches: list[dict[str, Any]] = []
    for _, idx in scored[:limit]:
        mid = int(rec.mal_ids[idx])
        sc = rec.scores[idx]
        yr = rec.years[idx]
        top_matches.append(
            {
                "mal_id": mid,
                "label": bundle.label_by_id[mid],
                "type": rec.types[idx],
                "year": None if np.isnan(yr) else int(yr),
                "score": None if np.isnan(sc) else round(float(sc), 2),
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return top_matches, elapsed_ms


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_jikan_live_info(mal_id: int) -> dict[str, Any]:
    """Fetch live airing status and trailer metadata from Jikan v4 (rate-limited <= 3 req/s)."""
    global _LAST_JIKAN_TS
    with _JIKAN_LOCK:
        wait_needed = 0.36 - (time.monotonic() - _LAST_JIKAN_TS)
        if wait_needed > 0:
            time.sleep(wait_needed)
        _LAST_JIKAN_TS = time.monotonic()

    url = f"https://api.jikan.moe/v4/anime/{int(mal_id)}"
    try:
        resp = requests.get(
            url,
            headers={"Accept": "application/json", "User-Agent": "AniPulse-Recommender/2.0"},
            timeout=4.5,
        )
        if resp.status_code == 429:
            return {"ok": False, "error": "Jikan API rate limit reached (3 req/s). Try again shortly."}
        if resp.status_code != 200:
            return {"ok": False, "error": f"Jikan API returned HTTP {resp.status_code}."}

        payload = resp.json().get("data") or {}
        trailer = payload.get("trailer") or {}
        aired = payload.get("aired") or {}
        trailer_url = trailer.get("url") or trailer.get("embed_url")
        if not trailer_url and trailer.get("youtube_id"):
            trailer_url = f"https://www.youtube.com/watch?v={trailer['youtube_id']}"

        return {
            "ok": True,
            "status": payload.get("status") or "Unknown",
            "aired_string": aired.get("string") or "N/A",
            "rating": payload.get("rating") or "N/A",
            "duration": payload.get("duration") or "N/A",
            "rank": payload.get("rank"),
            "trailer_url": trailer_url,
            "mal_url": payload.get("url") or f"https://myanimelist.net/anime/{mal_id}",
        }
    except requests.RequestException as exc:
        return {"ok": False, "error": f"Offline or Jikan unreachable ({exc.__class__.__name__})."}


def inject_obsidian_css() -> None:
    """Inject zero-blur 60 FPS high-contrast obsidian slate (`#0B0F19`) CSS styling."""
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background-color: #0B0F19;
    background-image:
        radial-gradient(circle at 12% 6%, rgba(6, 182, 212, 0.08) 0%, transparent 36%),
        radial-gradient(circle at 88% 8%, rgba(139, 92, 246, 0.08) 0%, transparent 38%);
    color: #F8FAFC;
}

.block-container {
    padding-top: 1.45rem !important;
    padding-bottom: 2.8rem !important;
    max-width: 1420px !important;
}

section[data-testid="stSidebar"] {
    background-color: #0D1322 !important;
    border-right: 1px solid rgba(148, 163, 184, 0.14) !important;
}

/* Crisp GPU-light buttons (zero backdrop-filter blur) */
.stButton > button {
    background: linear-gradient(180deg, #162033 0%, #111827 100%) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    color: #E2E8F0 !important;
    border-radius: 10px !important;
    font-size: 0.81rem !important;
    font-weight: 600 !important;
    transition: border-color 0.15s ease, color 0.15s ease !important;
}
.stButton > button:hover {
    border-color: #06B6D4 !important;
    color: #FFFFFF !important;
}

/* Docked card footer action button */
div[data-testid="stColumn"] .stButton > button {
    border-radius: 0 0 14px 14px !important;
    border-top: 1px solid rgba(148, 163, 184, 0.12) !important;
    margin-top: -1rem !important;
    margin-bottom: 0.85rem !important;
    padding-top: 0.52rem !important;
    padding-bottom: 0.52rem !important;
    background: #101726 !important;
    color: #67E8F9 !important;
}
div[data-testid="stColumn"] .stButton > button:hover {
    background: #152036 !important;
    border-color: rgba(6, 182, 212, 0.55) !important;
    color: #FFFFFF !important;
}

/* Hero Banner (layered obsidian, zero blur) */
.hero-shell {
    background: linear-gradient(135deg, #121A2D 0%, #0F172A 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 24px rgba(0, 0, 0, 0.30);
    border-radius: 16px;
    padding: 1.25rem 1.55rem;
    margin-bottom: 0.95rem;
}
.hero-eyebrow {
    display: inline-block;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #06B6D4;
    background: rgba(6, 182, 212, 0.12);
    border: 1px solid rgba(6, 182, 212, 0.28);
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}
.hero-title {
    font-size: 1.78rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.28rem 0;
    background: linear-gradient(90deg, #F8FAFC 0%, #67E8F9 55%, #C4B5FD 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 0.89rem;
    color: #94A3B8;
    margin: 0;
}

/* Search Result Row Box */
.search-tray-hdr {
    font-size: 0.76rem;
    color: #94A3B8;
    margin: 0.15rem 0 0.45rem 0;
}
.search-hit-meta {
    font-size: 0.82rem;
    color: #E2E8F0;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    padding-top: 0.38rem;
}
.search-hit-sub {
    color: #94A3B8;
    font-weight: 500;
    font-size: 0.75rem;
}

/* Section Header Above Grid */
.results-section-hdr {
    background: linear-gradient(90deg, #111827 0%, rgba(17, 24, 39, 0.45) 100%);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-left: 3px solid #06B6D4;
    border-radius: 12px;
    padding: 0.82rem 1.15rem;
    margin: 0.65rem 0 1.15rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
}
.results-hdr-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.15rem 0;
}
.results-hdr-title span {
    color: #67E8F9;
}
.results-hdr-sub {
    font-size: 0.78rem;
    color: #94A3B8;
    margin: 0;
}
.perf-pill {
    font-size: 0.75rem;
    font-weight: 600;
    color: #67E8F9;
    background: rgba(6, 182, 212, 0.11);
    border: 1px solid rgba(6, 182, 212, 0.28);
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    white-space: nowrap;
}

/* Uniform 60 FPS Layered Obsidian Card (zero backdrop-filter) */
.anime-card {
    background: linear-gradient(180deg, #131C2E 0%, #0F172A 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-bottom: none;
    border-radius: 14px 14px 0 0;
    overflow: hidden;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 6px 18px rgba(0, 0, 0, 0.28);
    transition: border-color 0.16s ease;
}
.anime-card:hover {
    border-color: rgba(6, 182, 212, 0.52);
}

.poster-wrap {
    position: relative;
    width: 100%;
    height: 240px;
    background: #0B1120;
    overflow: hidden;
}
.poster-img {
    width: 100%;
    height: 240px;
    object-fit: cover;
    object-position: center 18%;
    display: block;
}
.poster-gradient {
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(11, 15, 25, 0.52) 0%, transparent 40%, rgba(15, 23, 42, 0.94) 100%);
    pointer-events: none;
}

.badge-top-left {
    position: absolute;
    top: 10px;
    left: 10px;
    display: flex;
    gap: 6px;
}
.badge-fmt {
    background: #0B0F19;
    border: 1px solid rgba(148, 163, 184, 0.30);
    color: #E2E8F0;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 0.19rem 0.5rem;
    border-radius: 6px;
}
.badge-score {
    background: #0B0F19;
    border: 1px solid rgba(250, 204, 21, 0.38);
    color: #FDE047;
    font-size: 0.71rem;
    font-weight: 700;
    padding: 0.19rem 0.5rem;
    border-radius: 6px;
}
.badge-match {
    position: absolute;
    top: 10px;
    right: 10px;
    background: linear-gradient(135deg, #0891B2 0%, #7C3AED 100%);
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    padding: 0.21rem 0.62rem;
    border-radius: 999px;
}

/* Strict Fixed-Height Card Body Slots */
.card-body {
    padding: 0.88rem 1.0rem 0.82rem 1.0rem;
}
.card-title-primary {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.32rem;
    height: 2.64rem;
    margin: 0 0 0.16rem 0;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.card-title-secondary {
    font-size: 0.76rem;
    color: #94A3B8;
    line-height: 1.1rem;
    height: 1.1rem;
    margin: 0 0 0.44rem 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.card-meta-row {
    font-size: 0.75rem;
    color: #CBD5E1;
    line-height: 1.15rem;
    height: 1.15rem;
    margin-bottom: 0.62rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.meta-dot {
    color: #475569;
    margin: 0 0.32rem;
}

.why-header {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 0.34rem;
}
.tag-row {
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 0.30rem;
    height: 1.60rem;
    overflow: hidden;
    margin-bottom: 0.64rem;
}
.tag-pill-theme, .tag-pill-genre, .tag-pill-neutral {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.12rem 0.46rem;
    border-radius: 999px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 112px;
    flex-shrink: 1;
}
.tag-pill-theme {
    color: #DDD6FE;
    background: rgba(139, 92, 246, 0.18);
    border: 1px solid rgba(139, 92, 246, 0.38);
}
.tag-pill-genre {
    color: #A5F3FC;
    background: rgba(6, 182, 212, 0.15);
    border: 1px solid rgba(6, 182, 212, 0.35);
}
.tag-pill-neutral {
    color: #94A3B8;
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.24);
}
.tag-pill-more {
    font-size: 0.67rem;
    font-weight: 700;
    color: #E2E8F0;
    background: #1E293B;
    border: 1px solid rgba(148, 163, 184, 0.30);
    padding: 0.12rem 0.44rem;
    border-radius: 999px;
    white-space: nowrap;
    flex-shrink: 0;
}

.sim-bars {
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
}
.sim-row {
    display: grid;
    grid-template-columns: 50px 1fr 34px;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.71rem;
}
.sim-label {
    color: #94A3B8;
    font-weight: 600;
}
.sim-track {
    width: 100%;
    height: 6px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
}
.sim-fill-plot {
    height: 100%;
    background: linear-gradient(90deg, #06B6D4, #38BDF8);
    border-radius: 999px;
}
.sim-fill-theme {
    height: 100%;
    background: linear-gradient(90deg, #8B5CF6, #C084FC);
    border-radius: 999px;
}
.sim-fill-genre {
    height: 100%;
    background: linear-gradient(90deg, #06B6D4, #8B5CF6);
    border-radius: 999px;
}
.sim-val {
    text-align: right;
    color: #CBD5E1;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
}

/* Modal Synopsis Scroll Box & Chip Wrap */
.modal-synopsis-box {
    max-height: 225px;
    overflow-y: auto;
    background: #0B0F19;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    font-size: 0.87rem;
    line-height: 1.58;
    color: #E2E8F0;
    margin-bottom: 0.85rem;
}
.modal-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.36rem;
    margin-bottom: 0.75rem;
}
.modal-poster {
    width: 100%;
    max-height: 360px;
    object-fit: cover;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.20);
    margin-bottom: 0.65rem;
}

@media (max-width: 980px) {
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        flex: 1 1 46% !important;
        min-width: 290px !important;
    }
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


# --- Session State Callbacks ---
def _close_details_modal() -> None:
    """Clear the active modal state when dismissed or when another control is used."""
    st.session_state["active_modal_id"] = None


def _open_details_modal(mal_id: int) -> None:
    """Open the centered `@st.dialog` modal for `mal_id`."""
    st.session_state["active_modal_id"] = int(mal_id)


def _set_seed_preset(preset_ids: list[int]) -> None:
    """Apply a 1-click Starter Preset and close any open modal."""
    st.session_state["seed_ids"] = list(preset_ids)
    st.session_state["active_modal_id"] = None


def _add_seed_id(mal_id: int) -> None:
    """Append `mal_id` to active `seed_ids` (up to max 3 seeds)."""
    current: list[int] = list(st.session_state.get("seed_ids", []))
    mid = int(mal_id)
    if mid not in current and len(current) < 3:
        current.append(mid)
        st.session_state["seed_ids"] = current
    st.session_state["active_modal_id"] = None


def _remove_seed_id(mal_id: int) -> None:
    """Remove `mal_id` from active `seed_ids`."""
    mid = int(mal_id)
    st.session_state["seed_ids"] = [
        int(x) for x in st.session_state.get("seed_ids", []) if int(x) != mid
    ]
    st.session_state["active_modal_id"] = None


def _clear_search_input() -> None:
    """Clear the instant search text input cleanly via `on_click` callback."""
    st.session_state["seed_search_input"] = ""
    st.session_state["active_modal_id"] = None


def _reset_sidebar_filters() -> None:
    """Restore all sidebar controls to clean defaults."""
    st.session_state["ctrl_top_k"] = 9
    st.session_state["ctrl_quality_weight"] = DEFAULT_QUALITY_WEIGHT
    st.session_state["ctrl_exclude_franchise"] = True
    st.session_state["ctrl_prefer_entrypoint"] = True
    st.session_state["ctrl_include_nsfw"] = False
    st.session_state["ctrl_inc_genres"] = []
    st.session_state["ctrl_exc_genres"] = []
    st.session_state["ctrl_demographics"] = []
    st.session_state["ctrl_types"] = []
    st.session_state["ctrl_enable_year"] = False
    st.session_state["ctrl_enable_max_ep"] = False
    st.session_state["active_modal_id"] = None


def _mark_jikan_requested(mal_id: int) -> None:
    """Record that live Jikan details were requested for `mal_id` inside the open modal."""
    fetched: set[int] = set(st.session_state.get("jikan_fetched_ids", set()))
    fetched.add(int(mal_id))
    st.session_state["jikan_fetched_ids"] = fetched


def build_card_html(item: dict[str, Any], rec: AnimeRecommender, rank: int) -> str:
    """Render a zero-indent, fixed-height HTML string for one recommendation card."""
    mal_id = int(item["mal_id"])
    row_idx = rec.mal_id_to_idx[mal_id]

    raw_title = str(item["title"])
    raw_eng = item.get("title_english")
    if raw_eng and str(raw_eng).strip() and str(raw_eng).strip().casefold() != raw_title.casefold():
        primary_title = str(raw_eng).strip()
        secondary_title = raw_title
    else:
        primary_title = raw_title
        secondary_title = "\u00a0"

    img_src = item.get("image_url") or PLACEHOLDER_POSTER_URI
    safe_img = html.escape(str(img_src), quote=True)
    safe_placeholder = html.escape(PLACEHOLDER_POSTER_URI, quote=True)

    fmt_str = html.escape(str(item.get("type") or "Unknown"))
    score_val = item.get("score")
    score_str = f"★ {score_val:.2f}" if score_val is not None else "★ Unrated"
    match_pct = int(item.get("display_match_pct", round(float(item["final_score"]) * 100)))

    yr_val = item.get("year")
    yr_str = str(yr_val) if yr_val is not None else "Classic / TBA"
    ep_val = item.get("episodes")
    ep_str = f"{ep_val} ep" if ep_val == 1 else (f"{ep_val} eps" if ep_val is not None else "? eps")

    studios_list = rec.studios[row_idx]
    studio_str = html.escape(studios_list[0]) if studios_list else "Studio N/A"

    # Single-line capped tag pills (max 3 visible pills + `+N` overflow badge)
    styled_tags: list[tuple[str, str]] = []
    for th in item.get("shared_themes", []):
        styled_tags.append(("tag-pill-theme", str(th)))
    for gn in item.get("shared_genres", []):
        styled_tags.append(("tag-pill-genre", str(gn)))
    if not styled_tags:
        for gn in rec.genres[row_idx]:
            styled_tags.append(("tag-pill-neutral", str(gn)))
        if not styled_tags:
            styled_tags.append(("tag-pill-neutral", "Catalog Match"))

    max_visible = 3
    visible_slice = styled_tags[:max_visible]
    overflow_cnt = len(styled_tags) - len(visible_slice)
    pill_parts = [
        f'<span class="{cls}" title="{html.escape(lbl, quote=True)}">{html.escape(lbl)}</span>'
        for cls, lbl in visible_slice
    ]
    if overflow_cnt > 0:
        pill_parts.append(f'<span class="tag-pill-more">+{overflow_cnt}</span>')
    tags_html = "".join(pill_parts)

    plot_pct = int(round(float(item.get("plot_sim", 0.0)) * 100))
    theme_pct = int(round(float(item.get("theme_sim", 0.0)) * 100))
    genre_pct = int(round(float(item.get("genre_sim", 0.0)) * 100))

    lines = [
        '<div class="anime-card">',
        '<div class="poster-wrap">',
        f'<img class="poster-img" src="{safe_img}" alt="{html.escape(primary_title, quote=True)}" loading="lazy" onerror="this.onerror=null;this.src=\'{safe_placeholder}\';" />',
        '<div class="poster-gradient"></div>',
        '<div class="badge-top-left">',
        f'<span class="badge-fmt">#{rank} • {fmt_str}</span>',
        f'<span class="badge-score">{html.escape(score_str)}</span>',
        "</div>",
        f'<div class="badge-match">{match_pct}% Match</div>',
        "</div>",
        '<div class="card-body">',
        f'<div class="card-title-primary" title="{html.escape(primary_title, quote=True)}">{html.escape(primary_title)}</div>',
        f'<div class="card-title-secondary" title="{html.escape(raw_title, quote=True)}">{html.escape(secondary_title)}</div>',
        '<div class="card-meta-row">',
        f'{html.escape(yr_str)}<span class="meta-dot">•</span>{html.escape(ep_str)}<span class="meta-dot">•</span>{studio_str}',
        "</div>",
        '<div class="why-header">Why It Matched</div>',
        f'<div class="tag-row">{tags_html}</div>',
        '<div class="sim-bars">',
        '<div class="sim-row">',
        '<span class="sim-label">Plot</span>',
        f'<div class="sim-track"><div class="sim-fill-plot" style="width:{min(100, max(2, plot_pct))}%;"></div></div>',
        f'<span class="sim-val">{plot_pct}%</span>',
        "</div>",
        '<div class="sim-row">',
        '<span class="sim-label">Themes</span>',
        f'<div class="sim-track"><div class="sim-fill-theme" style="width:{min(100, max(2, theme_pct))}%;"></div></div>',
        f'<span class="sim-val">{theme_pct}%</span>',
        "</div>",
        '<div class="sim-row">',
        '<span class="sim-label">Genres</span>',
        f'<div class="sim-track"><div class="sim-fill-genre" style="width:{min(100, max(2, genre_pct))}%;"></div></div>',
        f'<span class="sim-val">{genre_pct}%</span>',
        "</div>",
        "</div>",
        "</div>",
        "</div>",
    ]
    return "\n".join(lines)


@st.dialog("Anime Details & Live Status", width="large", on_dismiss=_close_details_modal)
def show_details_modal(item: dict[str, Any], bundle: EngineBundle) -> None:
    """Render a centered 2-column Details, Synopsis & Cached Jikan v4 Trailer modal."""
    mal_id = int(item["mal_id"])
    rec = bundle.recommender
    row_idx = rec.mal_id_to_idx[mal_id]

    raw_title = str(item["title"])
    raw_eng = item.get("title_english")
    primary_title = (
        str(raw_eng).strip()
        if raw_eng and str(raw_eng).strip() and str(raw_eng).strip().casefold() != raw_title.casefold()
        else raw_title
    )

    img_src = item.get("image_url") or PLACEHOLDER_POSTER_URI
    safe_img = html.escape(str(img_src), quote=True)
    safe_placeholder = html.escape(PLACEHOLDER_POSTER_URI, quote=True)

    col_left, col_right = st.columns([1.0, 2.05], gap="medium")

    with col_left:
        st.markdown(
            f'<img class="modal-poster" src="{safe_img}" alt="{html.escape(primary_title, quote=True)}" '
            f'onerror="this.onerror=null;this.src=\'{safe_placeholder}\';" />',
            unsafe_allow_html=True,
        )
        score_val = item.get("score")
        score_str = f"★ {score_val:.2f} / 10" if score_val is not None else "Unrated"
        yr_str = str(item["year"]) if item.get("year") is not None else "Classic / TBA"
        ep_str = str(item["episodes"]) if item.get("episodes") is not None else "Unknown"
        studios_str = ", ".join(rec.studios[row_idx]) if rec.studios[row_idx] else "N/A"
        match_pct = int(item.get("display_match_pct", round(float(item["final_score"]) * 100)))

        st.markdown(
            f"**Match Strength:** `{match_pct}%`  \n"
            f"**Raw Hybrid / Cosine:** `{item['final_score']:.4f}` / `{item['cosine_similarity']:.4f}`  \n"
            f"**MAL Score:** `{score_str}`  \n"
            f"**Format:** `{item.get('type', 'Unknown')}` • **Year:** `{yr_str}`  \n"
            f"**Episodes:** `{ep_str}`  \n"
            f"**Studios:** {studios_str}  \n\n"
            f"[🔗 Open on MyAnimeList ↗](https://myanimelist.net/anime/{mal_id})"
        )

    with col_right:
        st.markdown(f"### {primary_title}")
        if primary_title != raw_title:
            st.caption(f"Romaji: *{raw_title}* • MAL ID `{mal_id}`")
        else:
            st.caption(f"MAL ID `{mal_id}`")

        # Complete genre, theme, and demographic chips
        chip_els: list[str] = []
        for gn in rec.genres[row_idx]:
            chip_els.append(f'<span class="tag-pill-genre" style="max-width:none;">{html.escape(gn)}</span>')
        for th in rec.themes[row_idx]:
            chip_els.append(f'<span class="tag-pill-theme" style="max-width:none;">{html.escape(th)}</span>')
        for dm in rec.demographics[row_idx]:
            chip_els.append(f'<span class="tag-pill-neutral" style="max-width:none;">{html.escape(dm)}</span>')
        if chip_els:
            st.markdown(f'<div class="modal-chip-wrap">{"".join(chip_els)}</div>', unsafe_allow_html=True)

        synopsis = bundle.synopsis_by_id.get(mal_id)
        syn_text = (
            html.escape(synopsis).replace("\n", "<br/>")
            if synopsis
            else "<em>No synopsis text recorded in the local archive for this entry.</em>"
        )
        st.markdown(f'<div class="modal-synopsis-box">{syn_text}</div>', unsafe_allow_html=True)

        st.button(
            "🎬 Fetch Live Trailer & Airing Status (Jikan v4)",
            key=f"modal_jikan_btn_{mal_id}",
            on_click=_mark_jikan_requested,
            args=(mal_id,),
            width="stretch",
        )

        if mal_id in st.session_state.get("jikan_fetched_ids", set()):
            with st.spinner("Querying Jikan v4..."):
                live = fetch_jikan_live_info(mal_id)
            if live.get("ok"):
                rank_txt = f"#{live['rank']}" if live.get("rank") else "Unranked"
                st.info(
                    f"**Status:** {live['status']}  \n"
                    f"**Aired:** {live['aired_string']}  \n"
                    f"**Rating:** {live['rating']} • **Duration:** {live['duration']} • **Rank:** {rank_txt}"
                )
                if live.get("trailer_url"):
                    st.markdown(f"▶ **[Watch Official Trailer on YouTube ↗]({live['trailer_url']})**")
                else:
                    st.caption("No official trailer link listed on Jikan for this title.")
            else:
                st.warning(str(live.get("error", "Jikan v4 unavailable.")))


def render_sidebar(bundle: EngineBundle) -> dict[str, Any]:
    """Render sidebar controls wired 1-to-1 to `AnimeRecommender.recommend()` parameters."""
    with st.sidebar:
        st.markdown("### ⚙ Engine Controls")
        st.caption(
            f"Indexed **{bundle.recommender.n_items:,}** titles across **21** genres • "
            f"Cold load `{bundle.cold_load_ms:.0f} ms`"
        )

        top_k = st.slider(
            "Recommendations Count (`top_k`)",
            min_value=6,
            max_value=24,
            value=9,
            step=3,
            key="ctrl_top_k",
            on_change=_close_details_modal,
        )

        quality_weight = st.slider(
            "Hidden Gems ↔ Mainstream",
            min_value=0.00,
            max_value=0.40,
            value=DEFAULT_QUALITY_WEIGHT,
            step=0.02,
            key="ctrl_quality_weight",
            on_change=_close_details_modal,
            help="0.00 ranks purely by multi-channel content similarity (surfaces deep hidden gems); higher weights blend in Bayesian score/vote quality.",
        )
        if quality_weight <= 0.08:
            mode_note = "🔭 **Mode:** Deep Hidden Gems (Pure Similarity)"
        elif quality_weight <= 0.26:
            mode_note = "⚖ **Mode:** Balanced Hybrid Discovery"
        else:
            mode_note = "🏆 **Mode:** Acclaimed Mainstream Priority"
        st.caption(mode_note)

        st.divider()
        st.markdown("#### Deduplication & Safety")
        exclude_same_franchise = st.toggle(
            "Exclude Same-Franchise Sequels",
            value=True,
            key="ctrl_exclude_franchise",
            on_change=_close_details_modal,
            help="Suppresses sequels/movies/OVAs of your seed anime and deduplicates franchises among recommendations.",
        )
        prefer_entry_point = st.toggle(
            "Prefer Season 1 / Entry Points",
            value=True,
            key="ctrl_prefer_entrypoint",
            on_change=_close_details_modal,
            help="When sequel suppression is active, maps each recommended franchise to its canonical Season 1 / flagship entry point.",
        )
        include_nsfw = st.toggle(
            "Include NSFW (Hentai / Erotica)",
            value=False,
            key="ctrl_include_nsfw",
            on_change=_close_details_modal,
            help="Off by default. Preserves all 21 MAL genres behind an explicit safety toggle.",
        )

        st.divider()
        st.markdown("#### Genre, Demographic & Format Filters")
        include_genres = st.multiselect(
            "Include Genres (must match all)",
            options=bundle.all_genres,
            key="ctrl_inc_genres",
            on_change=_close_details_modal,
        )
        exclude_genres = st.multiselect(
            "Exclude Genres",
            options=bundle.all_genres,
            key="ctrl_exc_genres",
            on_change=_close_details_modal,
        )
        demographics = st.multiselect(
            "Demographics",
            options=bundle.all_demographics,
            key="ctrl_demographics",
            on_change=_close_details_modal,
        )
        anime_types = st.multiselect(
            "Format (TV / Movie / ONA / OVA / Special)",
            options=FORMAT_OPTIONS,
            key="ctrl_types",
            on_change=_close_details_modal,
        )

        st.divider()
        st.markdown("#### Optional Year & Length Bounds")
        st.caption("Unchecked by default so undated classic titles (`59%` of archive) stay eligible.")

        enable_year = st.checkbox(
            "Filter by Release Year",
            value=False,
            key="ctrl_enable_year",
            on_change=_close_details_modal,
        )
        min_year: int | None = None
        max_year: int | None = None
        if enable_year:
            yr_low, yr_high = st.slider(
                "Release Year Range",
                min_value=bundle.min_year,
                max_value=bundle.max_year,
                value=(2000, min(2026, bundle.max_year)),
                key="ctrl_year_range",
                on_change=_close_details_modal,
            )
            min_year = int(yr_low)
            max_year = int(yr_high)

        enable_max_ep = st.checkbox(
            "Limit Max Episodes",
            value=False,
            key="ctrl_enable_max_ep",
            on_change=_close_details_modal,
        )
        max_episodes: int | None = None
        if enable_max_ep:
            max_episodes = int(
                st.slider(
                    "Maximum Episodes",
                    min_value=1,
                    max_value=200,
                    value=26,
                    key="ctrl_max_episodes",
                    on_change=_close_details_modal,
                )
            )

        st.divider()
        st.button(
            "↺ Reset All Filters",
            on_click=_reset_sidebar_filters,
            width="stretch",
        )

    return {
        "top_k": int(top_k),
        "quality_weight": float(quality_weight),
        "exclude_same_franchise": bool(exclude_same_franchise),
        "prefer_entry_point": bool(prefer_entry_point),
        "include_nsfw": bool(include_nsfw),
        "include_genres": include_genres or None,
        "exclude_genres": exclude_genres or None,
        "demographics": demographics or None,
        "anime_types": anime_types or None,
        "max_episodes": max_episodes,
        "min_year": min_year,
        "max_year": max_year,
    }


def main() -> None:
    """Main Streamlit application entrypoint."""
    inject_obsidian_css()
    bundle = load_engine_bundle()
    params = render_sidebar(bundle)

    if "seed_ids" not in st.session_state:
        st.session_state["seed_ids"] = [16498]  # Default showcase: Attack on Titan
    if "seed_search_input" not in st.session_state:
        st.session_state["seed_search_input"] = ""
    if "active_modal_id" not in st.session_state:
        st.session_state["active_modal_id"] = None
    if "jikan_fetched_ids" not in st.session_state:
        st.session_state["jikan_fetched_ids"] = set()

    # NSFW safety sanitization on active `seed_ids`
    allowed_ids = bundle.all_id_set if params["include_nsfw"] else bundle.sfw_id_set
    sanitized_seeds = [
        int(mid) for mid in st.session_state.get("seed_ids", []) if int(mid) in allowed_ids
    ][:3]
    if sanitized_seeds != st.session_state.get("seed_ids", []):
        st.session_state["seed_ids"] = sanitized_seeds

    # Hero section
    st.markdown(
        '<div class="hero-shell">'
        '<div class="hero-eyebrow">CPU-First Multi-Channel Hybrid Recommender</div>'
        '<h1 class="hero-title">AniPulse • All-Genre Anime Discovery</h1>'
        '<p class="hero-sub">'
        "Blend 1 to 3 favorite anime across 19,956 titles (1961–2027). Powered by LSA Plot Semantics (36%), "
        "Damped-IDF Themes (30%), Damped-IDF Genres (22%), Studio/Demographic Context (12%), and Bayesian Quality Ranking."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Starter Presets bar
    st.caption("⚡ **Starter Presets** — click any preset to load instant recommendations or a multi-seed taste blend:")
    preset_cols = st.columns(len(STARTER_PRESETS), gap="small")
    for col, (label, preset_ids, tooltip) in zip(preset_cols, STARTER_PRESETS):
        with col:
            st.button(
                label,
                key=f"preset_{'_'.join(str(x) for x in preset_ids)}",
                help=tooltip,
                on_click=_set_seed_preset,
                args=(preset_ids,),
                width="stretch",
            )

    # Fast Python-side Instant Search (<3 ms, zero 18k-option DOM serialization)
    search_cols = st.columns([5.2, 1.0, 0.9], gap="small", vertical_alignment="bottom")
    with search_cols[0]:
        query_text = st.text_input(
            "Search by English or Romaji title (add up to 3 seeds for taste blending)",
            placeholder="e.g. Attack on Titan, Mashle, Sword Art Online, Jujutsu Kaisen 0, Steins;Gate...",
            key="seed_search_input",
        )
    with search_cols[1]:
        st.button(
            "🔍 Search",
            key="seed_search_submit_btn",
            on_click=_close_details_modal,
            width="stretch",
        )
    with search_cols[2]:
        st.button(
            "✕ Clear",
            key="seed_search_clear_btn",
            on_click=_clear_search_input,
            disabled=not bool(query_text and query_text.strip()),
            width="stretch",
        )

    selected_ids: list[int] = list(st.session_state.get("seed_ids", []))
    selected_set = set(selected_ids)

    if query_text and query_text.strip():
        matches, search_ms = search_catalog_instant(
            bundle,
            query_text,
            include_nsfw=params["include_nsfw"],
            limit=8,
        )
        if matches:
            st.markdown(
                f'<div class="search-tray-hdr">Top {len(matches)} matches for '
                f"<strong>{html.escape(query_text.strip())}</strong> "
                f"(searched {bundle.recommender.n_items:,} titles in {search_ms:.1f} ms):</div>",
                unsafe_allow_html=True,
            )
            tray_cols = st.columns(2, gap="medium")
            for idx_m, hit in enumerate(matches):
                h_id = int(hit["mal_id"])
                already_in = h_id in selected_set
                at_cap = (len(selected_ids) >= 3) and (not already_in)
                sc_badge = f"★ {hit['score']:.2f}" if hit["score"] is not None else "Unrated"
                btn_lbl = "✓ Added" if already_in else ("Max 3" if at_cap else "+ Add")

                with tray_cols[idx_m % 2]:
                    row_c1, row_c2 = st.columns([3.7, 1.15], gap="small")
                    with row_c1:
                        st.markdown(
                            f'<div class="search-hit-meta" title="{html.escape(hit["label"], quote=True)}">'
                            f'{html.escape(hit["label"])} '
                            f'<span class="search-hit-sub">[{html.escape(hit["type"])} • {sc_badge}]</span>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with row_c2:
                        st.button(
                            btn_lbl,
                            key=f"add_seed_btn_{h_id}",
                            on_click=_add_seed_id,
                            args=(h_id,),
                            disabled=already_in or at_cap,
                            width="stretch",
                        )
        else:
            st.caption(f"No titles matched `{query_text.strip()}`. Try an alternate English or Romaji spelling.")

    # Active Seed Removable Pill Chips Row
    if selected_ids:
        st.caption("🎯 **Active Seed Anime** (click any seed pill to remove it):")
        chip_cols = st.columns(max(len(selected_ids), 3), gap="small")
        for idx_s, mid in enumerate(selected_ids):
            lbl = bundle.label_by_id.get(int(mid), f"MAL #{mid}")
            with chip_cols[idx_s]:
                st.button(
                    f"✦ {lbl}   ✕",
                    key=f"remove_seed_btn_{mid}",
                    on_click=_remove_seed_id,
                    args=(int(mid),),
                    width="stretch",
                )
    else:
        # Safeguard 1: Friendly empty-state callout — NEVER call recommend([])
        st.info(
            "✦ **No seed anime selected.** Search for an anime title above and click **+ Add** "
            "(up to 3 titles for taste blending), or click any **Starter Preset** to generate recommendations."
        )
        return

    # Run sub-50ms recommendation query
    t_query = time.perf_counter()
    recommendations = bundle.recommender.recommend(
        selected_ids,
        top_k=params["top_k"],
        quality_weight=params["quality_weight"],
        exclude_same_franchise=params["exclude_same_franchise"],
        prefer_entry_point=params["prefer_entry_point"],
        include_nsfw=params["include_nsfw"],
        include_genres=params["include_genres"],
        exclude_genres=params["exclude_genres"],
        demographics=params["demographics"],
        anime_types=params["anime_types"],
        max_episodes=params["max_episodes"],
        min_year=params["min_year"],
        max_year=params["max_year"],
    )
    query_ms = (time.perf_counter() - t_query) * 1000.0

    # Clear Results Section Header separating seeds from the 3-column card grid
    seed_names_joined = " + ".join(
        html.escape(bundle.short_title_by_id.get(int(mid), str(mid))) for mid in selected_ids
    )
    sequel_note = (
        "Sequels, movies & OVAs from the same franchise are hidden by default"
        if params["exclude_same_franchise"]
        else "Same-franchise sequels & spin-offs are currently included"
    )
    blend_tag = "Taste Blend" if len(selected_ids) > 1 else "Single Seed"

    st.markdown(
        f'<div class="results-section-hdr">'
        f"<div>"
        f'<div class="results-hdr-title">Recommended Because You Liked: <span>{seed_names_joined}</span></div>'
        f'<div class="results-hdr-sub">{sequel_note} • Click "View Details & Trailer" on any card for full synopsis & live Jikan v4 status</div>'
        f"</div>"
        f'<span class="perf-pill">{blend_tag} • {len(recommendations)} results in {query_ms:.1f} ms</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if not recommendations:
        st.warning(
            "No anime matched all active sidebar filters simultaneously. Try relaxing one of the genre, demographic, year, or episode filters."
        )
        return

    # Render uniform 60 FPS 3-column card grid with defense-in-depth `rank + mal_id` button keys
    rec_by_id: dict[int, dict[str, Any]] = {}
    num_cols = 3
    for row_start in range(0, len(recommendations), num_cols):
        row_slice = recommendations[row_start : row_start + num_cols]
        cols = st.columns(num_cols, gap="medium")
        for offset, item in enumerate(row_slice):
            rank = row_start + offset + 1
            mid = int(item["mal_id"])
            rec_by_id[mid] = item
            with cols[offset]:
                st.markdown(
                    build_card_html(item, bundle.recommender, rank),
                    unsafe_allow_html=True,
                )
                st.button(
                    "View Details & Trailer",
                    key=f"details_btn_{rank}_{mid}",
                    on_click=_open_details_modal,
                    args=(mid,),
                    width="stretch",
                )

    # Open centered 2-column @st.dialog modal if requested for an active card
    active_modal_id = st.session_state.get("active_modal_id")
    if active_modal_id is not None:
        if int(active_modal_id) in rec_by_id:
            show_details_modal(rec_by_id[int(active_modal_id)], bundle)
        else:
            st.session_state["active_modal_id"] = None


if __name__ == "__main__":
    main()
