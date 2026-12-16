"""MoeMatch FastAPI Backend (`server.py`).

Serves the pastel 3D glassmorphic web frontend (`static/index.html`) and exposes
low-latency JSON endpoints powered live by `AnimeRecommender.from_artifacts()`
and `data/anime_master.parquet` without modifying any core ML pipeline files.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, AsyncIterator, Iterator, Sequence
import unicodedata

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import requests

from src.data_prep import DEFAULT_OUTPUT_PARQUET, MAL_DEMOGRAPHICS
from src.features import DEFAULT_ARTIFACTS_DIR
from src.recommender import (
    DEFAULT_QUALITY_WEIGHT,
    SEQUEL_MARKER_RE,
    AnimeRecommender,
    calibrate_match_pct,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
TITLE_NATIVE_JSON_PATH = DEFAULT_ARTIFACTS_DIR / "title_native.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "moematch_users.db"

SESSION_COOKIE_NAME = "moematch_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 3600
_PBKDF2_ITERATIONS = 200_000
_FALLBACK_SESSION_SECRET = secrets.token_hex(32)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Candy pastel accent palette matching `anime-layout (1).html`
PASTEL_ACCENTS: dict[str, str] = {
    "Romance": "#ff8fb8",
    "Drama": "#ff8fb8",
    "Slice of Life": "#7fe3d4",
    "Gourmet": "#ffb27a",
    "Comedy": "#ffb27a",
    "Fantasy": "#c79cff",
    "Supernatural": "#c79cff",
    "Mystery": "#b79cff",
    "Suspense": "#b79cff",
    "Sci-Fi": "#8fd3ff",
    "Mecha": "#8fd3ff",
    "Action": "#ff8fb8",
    "Adventure": "#ffdf8e",
    "Sports": "#ffb27a",
    "Music": "#7fe3d4",
    "Horror": "#ff8fb8",
}
FALLBACK_ACCENTS: tuple[str, ...] = ("#ff8fb8", "#c79cff", "#8fd3ff", "#7fe3d4", "#ffb27a", "#ffdf8e")

# The 10 featured chips from `anime-layout (1).html` (`Mecha`, `Isekai`, `Music` map to MAL `themes`)
FEATURED_GENRE_SPECS: list[dict[str, str]] = [
    {"label": "Romance", "mal_token": "Romance", "field": "genres", "emoji": "💗", "from": "#ffe0ec", "to": "#ffc0d8"},
    {"label": "Slice of life", "mal_token": "Slice of Life", "field": "genres", "emoji": "🍵", "from": "#e3fbf3", "to": "#bff0e4"},
    {"label": "Fantasy", "mal_token": "Fantasy", "field": "genres", "emoji": "✨", "from": "#f0e6ff", "to": "#d6c2ff"},
    {"label": "Mecha", "mal_token": "Mecha", "field": "themes", "emoji": "🤖", "from": "#e2f2ff", "to": "#bfe4ff"},
    {"label": "Comedy", "mal_token": "Comedy", "field": "genres", "emoji": "🍡", "from": "#fff2d8", "to": "#ffe0a8"},
    {"label": "Mystery", "mal_token": "Mystery", "field": "genres", "emoji": "🔍", "from": "#eae7ff", "to": "#cdc6ff"},
    {"label": "Sports", "mal_token": "Sports", "field": "genres", "emoji": "⚡", "from": "#fff0d6", "to": "#ffd79b"},
    {"label": "Isekai", "mal_token": "Isekai", "field": "themes", "emoji": "🌀", "from": "#e6f7ff", "to": "#c3ecff"},
    {"label": "Horror", "mal_token": "Horror", "field": "genres", "emoji": "🕯️", "from": "#ffe4e4", "to": "#ffc4c4"},
    {"label": "Music", "mal_token": "Music", "field": "themes", "emoji": "🎧", "from": "#f3e6ff", "to": "#dfc4ff"},
]

EXTRA_GENRE_STYLE_MAP: dict[str, tuple[str, str, str]] = {
    "Action": ("⚔️", "#ffe4ec", "#ffc6d9"),
    "Adventure": ("🧭", "#fff3d9", "#ffe0a6"),
    "Avant Garde": ("🪐", "#ede6ff", "#d4c4ff"),
    "Award Winning": ("🏆", "#fff5d6", "#ffe29a"),
    "Boys Love": ("💌", "#ffe6f2", "#ffc9e3"),
    "Drama": ("🎭", "#efe8ff", "#d7c6ff"),
    "Ecchi": ("🌸", "#ffe3ef", "#ffc2dc"),
    "Erotica": ("🌙", "#f5e3ff", "#dfbfff"),
    "Girls Love": ("🌷", "#ffe6f0", "#ffc8df"),
    "Gourmet": ("🍜", "#fff0dc", "#ffd8aa"),
    "Hentai": ("🔞", "#f5e1ea", "#e4bfd0"),
    "Sci-Fi": ("🚀", "#e2f3ff", "#bee4ff"),
    "Supernatural": ("🔮", "#efe6ff", "#d5c2ff"),
    "Suspense": ("⏳", "#e8e8ff", "#cbcaff"),
}

# Semantic Mood Definitions (8 layout moods -> anchor `mal_id`s + MAL genre/theme boost tokens)
MOOD_DEFINITIONS: dict[str, dict[str, Any]] = {
    "Cozy & soft": {
        "anchors": [34798, 457, 47917],  # Laid-Back Camp, Mushi-Shi, Bocchi the Rock!
        "genres": {"Slice of Life", "Gourmet"},
        "themes": {"Iyashikei", "CGDCT", "Pets"},
    },
    "Cry a little": {
        "anchors": [33352, 23273, 4181],  # Violet Evergarden, Your Lie in April, Clannad: After Story
        "genres": {"Drama", "Romance", "Award Winning"},
        "themes": {"Music", "Love Polygon", "Medical"},
    },
    "Hype me up": {
        "anchors": [2001, 16498, 40748],  # Gurren Lagann, Attack on Titan, Jujutsu Kaisen
        "genres": {"Action"},
        "themes": {"Super Power", "Martial Arts", "Combat Sports", "Mecha", "Gore"},
    },
    "Slow burn": {
        "anchors": [19, 52991, 9253],  # Monster, Frieren, Steins;Gate
        "genres": {"Mystery", "Suspense", "Drama"},
        "themes": {"Psychological", "Historical", "Adult Cast", "Time Travel"},
    },
    "Weird & surreal": {
        "anchors": [339, 227, 1943],  # Serial Experiments Lain, FLCL, Paprika
        "genres": {"Avant Garde", "Sci-Fi", "Supernatural"},
        "themes": {"Psychological", "Parody"},
    },
    "Found family": {
        "anchors": [50265, 1, 52701],  # Spy x Family, Cowboy Bebop, Delicious in Dungeon
        "genres": {"Adventure", "Comedy", "Slice of Life"},
        "themes": {"Childcare", "Adult Cast", "Workplace"},
    },
    "Underdog arc": {
        "anchors": [20583, 263, 34572],  # Haikyu!!, Hajime no Ippo, Black Clover
        "genres": {"Sports", "Action"},
        "themes": {"Team Sports", "Combat Sports", "Martial Arts", "School"},
    },
    "Pure chaos": {
        "anchors": [57334, 10165, 30831],  # Dan Da Dan, Nichijou, KonoSuba
        "genres": {"Comedy"},
        "themes": {"Gag Humor", "Parody", "Delinquents", "Otaku Culture"},
    },
}

FORMAT_SEARCH_BONUS: dict[str, float] = {
    "TV": 0.16,
    "Movie": 0.11,
    "ONA": 0.06,
    "OVA": 0.04,
    "TV Special": 0.01,
    "Special": 0.00,
    "Unknown": -0.05,
}

# Thread-safe Jikan v4 TTL cache & <= 3 req/sec rate limiter (Safeguard 2)
_JIKAN_LOCK = threading.Lock()
_LAST_JIKAN_TS: float = 0.0
_JIKAN_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
JIKAN_TTL_SECONDS = 3600.0


class RecommendRequest(BaseModel):
    """Request payload for `POST /api/recommend`."""

    seed_ids: list[int] = Field(..., min_length=1, max_length=3)
    top_k: int = Field(default=12, ge=1, le=30)
    quality_weight: float = Field(default=DEFAULT_QUALITY_WEIGHT, ge=0.0, le=1.0)
    exclude_same_franchise: bool = True
    prefer_entry_point: bool = True
    include_nsfw: bool = False
    include_genres: list[str] | None = None
    exclude_genres: list[str] | None = None
    demographics: list[str] | None = None
    anime_types: list[str] | None = None
    min_year: int | None = None
    max_year: int | None = None
    max_episodes: int | None = None


class MoodRecommendRequest(BaseModel):
    """Request payload for `POST /api/mood-recommend`."""

    moods: list[str] = Field(..., min_length=1, max_length=8)
    seed_ids: list[int] | None = None
    blend_with_seeds: bool = False
    top_k: int = Field(default=12, ge=1, le=30)
    quality_weight: float = Field(default=DEFAULT_QUALITY_WEIGHT, ge=0.0, le=1.0)
    include_nsfw: bool = False


class AuthRegisterRequest(BaseModel):
    """Request payload for `POST /api/auth/register`."""

    display_name: str = Field(..., min_length=1, max_length=48)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)


class AuthLoginRequest(BaseModel):
    """Request payload for `POST /api/auth/login`."""

    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class UserStatePayload(BaseModel):
    """Request payload for `PUT /api/user/state`."""

    watchlist: list[dict[str, Any]] = Field(default_factory=list)
    recap: dict[str, Any] | None = None
    mood_history: list[str] = Field(default_factory=list)


# --- Lightweight Stdlib SQLite Auth & Signed HttpOnly Cookie Utilities ---
def _get_db_path() -> Path:
    """Resolve user SQLite DB path from `MOEMATCH_DB_PATH` (default `data/moematch_users.db`)."""
    raw = os.environ.get("MOEMATCH_DB_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_DB_PATH


@contextmanager
def _connect_db() -> Iterator[sqlite3.Connection]:
    """Ensure parent directory exists (Safeguard 3), connect to SQLite, ensure tables exist, and close on exit."""
    db_path = _get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_state (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                watchlist_json TEXT NOT NULL,
                recap_json TEXT NOT NULL,
                mood_history_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
        yield conn
    finally:
        conn.close()


def _hash_password(password: str) -> tuple[str, str]:
    """Derive a salted PBKDF2-HMAC-SHA256 password hash `(salt_hex, hash_hex)`."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    """Verify `password` against stored hex salt and hash in constant time."""
    try:
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return hmac.compare_digest(candidate, expected)


def _get_session_secret() -> bytes:
    """Return signing key from `MOEMATCH_SESSION_SECRET` (or ephemeral local dev fallback)."""
    secret = os.environ.get("MOEMATCH_SESSION_SECRET", "").strip() or _FALLBACK_SESSION_SECRET
    return secret.encode("utf-8")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def _sign_session_token(user_id: int) -> str:
    """Create an HMAC-SHA256 signed session token containing `uid` and expiry timestamp."""
    payload = {"uid": int(user_id), "exp": int(time.time()) + SESSION_MAX_AGE_SECONDS}
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _b64url_encode(hmac.new(_get_session_secret(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def _verify_session_token(token: str | None) -> int | None:
    """Verify HMAC signature and expiry of a session token, returning `user_id` or `None`."""
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    body, provided_sig = parts
    expected_sig = _b64url_encode(
        hmac.new(_get_session_secret(), body.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    try:
        data = json.loads(_b64url_decode(body).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return int(data["uid"])
    except Exception:
        return None


def _is_https_request(request: Request) -> bool:
    """Detect HTTPS directly or via reverse-proxy headers (e.g., Render)."""
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https"


def _set_session_cookie(response: Response, request: Request, user_id: int) -> None:
    """Attach signed `HttpOnly` `SameSite=Lax` session cookie."""
    token = _sign_session_token(user_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _make_initials(display_name: str, email: str) -> str:
    """Build a crisp 2-letter avatar monogram from a user's display name or email."""
    words = [w for w in re.split(r"\s+", display_name.strip()) if w]
    if len(words) >= 2:
        return (words[0][0] + words[-1][0]).upper()
    if words and len(words[0]) >= 2:
        return words[0][:2].upper()
    prefix = email.split("@")[0]
    return (prefix[:2] or "MM").upper()


def _serialize_user_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "display_name": str(row["display_name"]),
        "email": str(row["email"]),
        "initials": _make_initials(str(row["display_name"]), str(row["email"])),
    }


def _get_current_user_row(request: Request) -> sqlite3.Row | None:
    """Resolve authenticated user row from signed session cookie, or `None` if guest."""
    uid = _verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))
    if uid is None:
        return None
    with _connect_db() as conn:
        return conn.execute(
            "SELECT id, email, display_name FROM users WHERE id = ?",
            (uid,),
        ).fetchone()


@dataclass
class ServerCatalogState:
    """In-memory singleton state initialized once during FastAPI lifespan."""

    rec: AnimeRecommender
    synopsis_by_id: dict[int, str | None]
    native_title_by_id: dict[int, str]
    search_norm_primary: list[str]
    search_norm_romaji: list[str]
    search_tokens: list[frozenset[str]]
    search_prior: np.ndarray
    pop_prior: np.ndarray
    hero_ids: list[int]
    default_watchlist_ids: list[int]
    starter_presets: list[dict[str, Any]]
    mood_anchors: dict[str, list[int]]
    featured_genres_meta: list[dict[str, Any]]
    all_genres_meta: list[dict[str, Any]]
    random_pool_sfw: list[int]
    random_pool_all: list[int]
    cold_load_ms: float


def _normalize_query(text: str) -> str:
    """ASCII-fold, lowercase, and collapse punctuation for fast title lookup."""
    decomposed = unicodedata.normalize("NFKD", text)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    collapsed = re.sub(r"[^a-z0-9]+", " ", no_marks.lower())
    return re.sub(r"\s+", " ", collapsed).strip()


def _pick_accent(genres: Sequence[str], themes: Sequence[str], mal_id: int) -> str:
    """Pick a deterministic pastel candy hex accent for an anime card."""
    for tok in list(genres) + list(themes):
        if tok in PASTEL_ACCENTS:
            return PASTEL_ACCENTS[tok]
    return FALLBACK_ACCENTS[mal_id % len(FALLBACK_ACCENTS)]


def _make_blurb(synopsis: str | None, genres: Sequence[str], studios: Sequence[str], fmt: str) -> str:
    """Create a clean 1-2 sentence teaser blurb for the 3D Coverflow caption."""
    if synopsis:
        cleaned = re.sub(r"\s+", " ", synopsis).strip()
        if len(cleaned) <= 175:
            return cleaned
        cut = cleaned[:172].rsplit(" ", 1)[0].rstrip(",;:")
        return f"{cut}…"
    g_part = ", ".join(genres[:3]) if genres else fmt
    s_part = f" by {studios[0]}" if studios else ""
    return f"An acclaimed {g_part.lower()} {fmt} production{s_part} from the MyAnimeList archive."


def _validate_id_list(
    candidate_ids: Sequence[int],
    valid_map: dict[int, int],
    fallback_ids: Sequence[int],
    min_count: int,
) -> list[int]:
    """Validate hardcoded `mal_id`s against `mal_id_to_idx`, backfilling safely if needed."""
    out: list[int] = []
    for mid in candidate_ids:
        if int(mid) in valid_map and int(mid) not in out:
            out.append(int(mid))
    if len(out) < min_count:
        for fb in fallback_ids:
            if int(fb) in valid_map and int(fb) not in out:
                out.append(int(fb))
                if len(out) >= min_count:
                    break
    return out


def build_server_state() -> ServerCatalogState:
    """Initialize `AnimeRecommender` and all lookup tables once at server startup."""
    t0 = time.perf_counter()
    rec = AnimeRecommender.from_artifacts(DEFAULT_ARTIFACTS_DIR)

    syn_df = pd.read_parquet(DEFAULT_OUTPUT_PARQUET, columns=["mal_id", "synopsis"])
    synopsis_by_id: dict[int, str | None] = {
        int(mid): (None if pd.isna(syn) else str(syn))
        for mid, syn in zip(syn_df["mal_id"], syn_df["synopsis"])
    }

    native_title_by_id: dict[int, str] = {}
    if TITLE_NATIVE_JSON_PATH.exists():
        try:
            raw_map = json.loads(TITLE_NATIVE_JSON_PATH.read_text(encoding="utf-8"))
            native_title_by_id = {
                int(k): str(v).strip()
                for k, v in raw_map.items()
                if str(v).strip()
            }
        except Exception:
            native_title_by_id = {}

    log_mem = np.log1p(np.nan_to_num(rec.members, nan=0.0))
    max_log_mem = float(np.max(log_mem)) if len(log_mem) > 0 and np.max(log_mem) > 0 else 1.0
    pop_prior = (log_mem / max_log_mem).astype(np.float32)

    search_norm_primary: list[str] = []
    search_norm_romaji: list[str] = []
    search_tokens: list[frozenset[str]] = []
    search_prior = np.zeros(rec.n_items, dtype=np.float32)

    for i in range(rec.n_items):
        t_rom = rec.titles[i]
        t_eng = rec.titles_english[i]
        n_rom = _normalize_query(t_rom)
        n_pri = _normalize_query(t_eng) if t_eng else n_rom
        search_norm_primary.append(n_pri)
        search_norm_romaji.append(n_rom)
        toks = (set(n_pri.split(" ")) | set(n_rom.split(" "))) - {""}
        search_tokens.append(frozenset(toks))

        fmt_bonus = FORMAT_SEARCH_BONUS.get(rec.types[i], 0.0)
        seq_pen = 0.14 if SEQUEL_MARKER_RE.search(t_rom) else 0.0
        search_prior[i] = float(pop_prior[i]) + fmt_bonus - seq_pen

    # Fallback pool of top-popular SFW anime with valid cover images
    pop_order = np.argsort(-np.nan_to_num(rec.members, nan=-1.0), kind="mergesort")
    top_sfw_fallback: list[int] = []
    for idx in pop_order:
        ii = int(idx)
        if (not rec.is_nsfw[ii]) and rec.image_urls[ii]:
            top_sfw_fallback.append(int(rec.mal_ids[ii]))
            if len(top_sfw_fallback) >= 40:
                break

    # Safeguard 1: Validate all hardcoded IDs against `rec.mal_id_to_idx`
    hero_ids = _validate_id_list([52991, 16498, 9253], rec.mal_id_to_idx, top_sfw_fallback, 3)
    default_watchlist_ids = _validate_id_list([52991, 47917, 54492], rec.mal_id_to_idx, top_sfw_fallback, 3)

    raw_presets = [
        {"label": "Attack on Titan", "emoji": "⚔️", "seed_ids": [16498], "subtitle": "Dark survival action"},
        {"label": "Steins;Gate", "emoji": "⏱️", "seed_ids": [9253], "subtitle": "Sci-fi time-travel thriller"},
        {"label": "Bocchi the Rock!", "emoji": "🎸", "seed_ids": [47917], "subtitle": "Cozy band comedy"},
        {"label": "Jujutsu Kaisen", "emoji": "🔮", "seed_ids": [40748], "subtitle": "Supernatural dark action"},
        {"label": "Steins;Gate + Bebop", "emoji": "✦", "seed_ids": [9253, 1], "subtitle": "Sci-fi noir taste blend"},
    ]
    starter_presets: list[dict[str, Any]] = []
    for pr in raw_presets:
        valid_sids = _validate_id_list(pr["seed_ids"], rec.mal_id_to_idx, top_sfw_fallback, 1)
        starter_presets.append({**pr, "seed_ids": valid_sids})

    mood_anchors: dict[str, list[int]] = {}
    for mood_name, m_spec in MOOD_DEFINITIONS.items():
        mood_anchors[mood_name] = _validate_id_list(
            m_spec["anchors"], rec.mal_id_to_idx, top_sfw_fallback, 1
        )

    # Precompute genre & theme counts (SFW and all) for the Browse by Genre bar
    sfw_genre_counts: dict[str, int] = {}
    all_genre_counts: dict[str, int] = {}
    sfw_theme_counts: dict[str, int] = {}
    for i in range(rec.n_items):
        nsfw_flag = bool(rec.is_nsfw[i])
        for g in rec.genres[i]:
            all_genre_counts[g] = all_genre_counts.get(g, 0) + 1
            if not nsfw_flag:
                sfw_genre_counts[g] = sfw_genre_counts.get(g, 0) + 1
        if not nsfw_flag:
            for th in rec.themes[i]:
                sfw_theme_counts[th] = sfw_theme_counts.get(th, 0) + 1

    featured_genres_meta: list[dict[str, Any]] = []
    featured_tokens_seen: set[str] = set()
    for spec in FEATURED_GENRE_SPECS:
        tok = spec["mal_token"]
        fld = spec["field"]
        cnt = sfw_theme_counts.get(tok, 0) if fld == "themes" else sfw_genre_counts.get(tok, 0)
        featured_tokens_seen.add(tok)
        featured_genres_meta.append(
            {
                "label": spec["label"],
                "value": tok,
                "field": fld,
                "emoji": spec["emoji"],
                "from": spec["from"],
                "to": spec["to"],
                "count": cnt,
                "featured": True,
            }
        )

    all_genres_meta = list(featured_genres_meta)
    for g_name in sorted(all_genre_counts.keys()):
        if g_name in featured_tokens_seen:
            continue
        emoji, c_from, c_to = EXTRA_GENRE_STYLE_MAP.get(g_name, ("✦", "#f2ecff", "#dcd0ff"))
        all_genres_meta.append(
            {
                "label": g_name,
                "value": g_name,
                "field": "genres",
                "emoji": emoji,
                "from": c_from,
                "to": c_to,
                "count": sfw_genre_counts.get(g_name, all_genre_counts[g_name]),
                "is_nsfw_genre": g_name in {"Hentai", "Erotica"},
                "featured": False,
            }
        )

    # Precompute random high-rated popular anime pools
    random_pool_sfw: list[int] = []
    random_pool_all: list[int] = []
    seen_rand_fk: set[str] = set()
    for idx in pop_order:
        ii = int(idx)
        sc = rec.scores[ii]
        mem = rec.members[ii]
        if np.isnan(sc) or sc < 7.55 or np.isnan(mem) or mem < 35_000 or not rec.image_urls[ii]:
            continue
        fk = rec.franchise_keys[ii]
        if fk in seen_rand_fk:
            continue
        ep_idx = rec.franchise_entrypoint_all.get(fk, ii)
        if not rec.image_urls[ep_idx]:
            ep_idx = ii
        seen_rand_fk.add(fk)
        random_pool_all.append(ep_idx)
        if not rec.is_nsfw[ep_idx]:
            random_pool_sfw.append(ep_idx)

    cold_ms = (time.perf_counter() - t0) * 1000.0
    return ServerCatalogState(
        rec=rec,
        synopsis_by_id=synopsis_by_id,
        native_title_by_id=native_title_by_id,
        search_norm_primary=search_norm_primary,
        search_norm_romaji=search_norm_romaji,
        search_tokens=search_tokens,
        search_prior=search_prior,
        pop_prior=pop_prior,
        hero_ids=hero_ids,
        default_watchlist_ids=default_watchlist_ids,
        starter_presets=starter_presets,
        mood_anchors=mood_anchors,
        featured_genres_meta=featured_genres_meta,
        all_genres_meta=all_genres_meta,
        random_pool_sfw=random_pool_sfw or [rec.mal_id_to_idx[m] for m in hero_ids],
        random_pool_all=random_pool_all or [rec.mal_id_to_idx[m] for m in hero_ids],
        cold_load_ms=cold_ms,
    )


def serialize_row(
    state: ServerCatalogState,
    row_idx: int,
    *,
    rec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a catalog row index into the frontend's rich poster/modal JSON structure."""
    rec = state.rec
    mid = int(rec.mal_ids[row_idx])
    t_rom = rec.titles[row_idx]
    t_eng = rec.titles_english[row_idx]

    has_distinct_eng = bool(
        t_eng and t_eng.strip() and t_eng.strip().casefold() != t_rom.strip().casefold()
    )
    display_title = t_eng.strip() if has_distinct_eng and t_eng else t_rom.strip()

    # Safeguard 3: Use Japanese native title if available; else Romaji only if distinct from display_title; else ""
    t_nat = state.native_title_by_id.get(mid)
    if t_nat:
        jp_sub = t_nat
    elif has_distinct_eng:
        jp_sub = t_rom.strip()
    else:
        jp_sub = ""

    yr_val = rec.years[row_idx]
    ep_val = rec.episodes[row_idx]
    sc_val = rec.scores[row_idx]
    mem_val = rec.members[row_idx]

    genres = rec.genres[row_idx]
    themes = rec.themes[row_idx]
    demos = rec.demographics[row_idx]
    studios = rec.studios[row_idx]
    fmt = rec.types[row_idx]
    synopsis = state.synopsis_by_id.get(mid)

    combined_tags: list[str] = []
    for tok in list(themes[:2]) + list(genres[:3]):
        if tok not in combined_tags:
            combined_tags.append(tok)
    if not combined_tags:
        combined_tags = [fmt]

    if rec_override is not None:
        final_score = float(rec_override["final_score"])
        match_pct = int(rec_override["display_match_pct"])
        cos_sim = float(rec_override["cosine_similarity"])
        plot_sim = float(rec_override.get("plot_sim", 0.0))
        theme_sim = float(rec_override.get("theme_sim", 0.0))
        genre_sim = float(rec_override.get("genre_sim", 0.0))
        shared_themes = list(rec_override.get("shared_themes", []))
        shared_genres = list(rec_override.get("shared_genres", []))
    else:
        # Calibrate standalone browse/hero quality badge from Bayesian quality + popularity
        b_score = 0.62 * float(rec.bayesian_norm[row_idx]) + 0.20 * float(state.pop_prior[row_idx])
        final_score = round(b_score, 4)
        match_pct = calibrate_match_pct(b_score)
        cos_sim = round(b_score, 4)
        plot_sim = 0.0
        theme_sim = 0.0
        genre_sim = 0.0
        shared_themes = []
        shared_genres = []

    return {
        "mal_id": mid,
        "title": display_title,
        "title_romaji": t_rom,
        "title_english": t_eng,
        "jp_sub": jp_sub,
        "type": fmt,
        "year": None if np.isnan(yr_val) else int(yr_val),
        "episodes": None if np.isnan(ep_val) else int(ep_val),
        "score": None if np.isnan(sc_val) else round(float(sc_val), 2),
        "members": None if np.isnan(mem_val) else int(mem_val),
        "image_url": rec.image_urls[row_idx],
        "genres": genres,
        "themes": themes,
        "demographics": demos,
        "studios": studios,
        "tags": combined_tags[:4],
        "synopsis": synopsis,
        "blurb": _make_blurb(synopsis, genres, studios, fmt),
        "accent": _pick_accent(genres, themes, mid),
        "display_match_pct": match_pct,
        "final_score": round(final_score, 4),
        "cosine_similarity": round(cos_sim, 4),
        "plot_sim": round(plot_sim, 4),
        "theme_sim": round(theme_sim, 4),
        "genre_sim": round(genre_sim, 4),
        "shared_themes": shared_themes,
        "shared_genres": shared_genres,
        "is_nsfw": bool(rec.is_nsfw[row_idx]),
        "franchise_key": rec.franchise_keys[row_idx],
    }


def browse_catalog(
    state: ServerCatalogState,
    *,
    mode: str = "trending",
    value: str | None = None,
    include_nsfw: bool = False,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Return top distinct-franchise anime for Coverflow modes (`trending`, `new_season`, `top_rated`, `genre`)."""
    rec = state.rec
    mode_key = mode.strip().lower()
    val_lower = value.strip().lower() if value else ""

    # Determine whether `value` targets `themes` (e.g. Mecha, Isekai, Music) or `genres`
    target_is_theme = False
    if mode_key == "genre" and val_lower:
        all_theme_lowers = {t.lower() for seq in rec.themes for t in seq}
        all_genre_lowers = {g.lower() for seq in rec.genres for g in seq}
        if val_lower in all_theme_lowers and val_lower not in all_genre_lowers:
            target_is_theme = True

    candidates: list[tuple[float, int]] = []
    for i in range(rec.n_items):
        if (not include_nsfw) and rec.is_nsfw[i]:
            continue
        if not rec.image_urls[i]:
            continue

        yr = rec.years[i]
        if mode_key == "trending":
            if np.isnan(yr) or yr < 2023:
                continue
            rank_score = 0.58 * float(state.pop_prior[i]) + 0.42 * float(rec.bayesian_norm[i])
        elif mode_key == "new_season":
            if np.isnan(yr) or yr < 2025:
                continue
            rank_score = 0.55 * float(state.pop_prior[i]) + 0.45 * float(rec.bayesian_norm[i])
        elif mode_key == "top_rated":
            rank_score = 0.82 * float(rec.bayesian_norm[i]) + 0.18 * float(state.pop_prior[i])
        elif mode_key == "genre" and val_lower:
            if target_is_theme:
                if not any(t.lower() == val_lower for t in rec.themes[i]):
                    continue
            else:
                if not any(g.lower() == val_lower for g in rec.genres[i]):
                    continue
            rank_score = 0.56 * float(rec.bayesian_norm[i]) + 0.44 * float(state.pop_prior[i])
        else:
            rank_score = 0.55 * float(rec.bayesian_norm[i]) + 0.45 * float(state.pop_prior[i])

        candidates.append((rank_score, i))

    candidates.sort(reverse=True)

    ep_map = rec.franchise_entrypoint_all if include_nsfw else rec.franchise_entrypoint_sfw
    seen_fks: set[str] = set()
    seen_ids: set[int] = set()
    selected_rows: list[int] = []

    for _, idx in candidates:
        fk = rec.franchise_keys[idx]
        if fk in seen_fks:
            continue
        seen_fks.add(fk)

        display_idx = idx
        # Map to canonical Season-1 entry point when compatible with active browse mode
        ep_idx = ep_map.get(fk)
        if ep_idx is not None and rec.image_urls[ep_idx]:
            ep_yr = rec.years[ep_idx]
            mode_ok = True
            if mode_key == "trending" and (np.isnan(ep_yr) or ep_yr < 2022):
                mode_ok = False
            elif mode_key == "new_season" and (np.isnan(ep_yr) or ep_yr < 2025):
                mode_ok = False
            elif mode_key == "genre" and val_lower:
                if target_is_theme:
                    mode_ok = any(t.lower() == val_lower for t in rec.themes[ep_idx])
                else:
                    mode_ok = any(g.lower() == val_lower for g in rec.genres[ep_idx])
            if mode_ok:
                display_idx = ep_idx

        mid = int(rec.mal_ids[display_idx])
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        selected_rows.append(display_idx)
        if len(selected_rows) >= limit:
            break

    return [serialize_row(state, r_idx) for r_idx in selected_rows]


def compute_mood_recommendations(
    state: ServerCatalogState,
    req: MoodRecommendRequest,
) -> tuple[list[dict[str, Any]], float]:
    """Rank the 19,956 catalog by blending selected mood anchor vectors + MAL genre/theme boosts."""
    t0 = time.perf_counter()
    rec = state.rec

    valid_moods = [m for m in req.moods if m in MOOD_DEFINITIONS]
    if not valid_moods:
        valid_moods = ["Cozy & soft"]

    anchor_indices: list[int] = []
    target_genres: set[str] = set()
    target_themes: set[str] = set()
    for m_name in valid_moods:
        spec = MOOD_DEFINITIONS[m_name]
        target_genres |= set(spec["genres"])
        target_themes |= set(spec["themes"])
        for aid in state.mood_anchors.get(m_name, []):
            if aid in rec.mal_id_to_idx:
                r_i = rec.mal_id_to_idx[aid]
                if r_i not in anchor_indices:
                    anchor_indices.append(r_i)

    # Safeguard 1: Do NOT exclude internal mood anchors from results; only exclude explicit user `seed_ids` when blending
    excluded_row_set: set[int] = set()
    excluded_fks: set[str] = set()
    user_seed_indices: list[int] = []
    if req.blend_with_seeds and req.seed_ids:
        for sid in req.seed_ids[:3]:
            if int(sid) in rec.mal_id_to_idx:
                s_idx = rec.mal_id_to_idx[int(sid)]
                user_seed_indices.append(s_idx)
                excluded_row_set.add(s_idx)
                excluded_fks.add(rec.franchise_keys[s_idx])

    q_mood_1d, _, has_mood_norm = rec._unit_centroid_sparse(rec.X_combined[anchor_indices])
    if user_seed_indices and has_mood_norm:
        q_seed_1d, _, has_seed_norm = rec._unit_centroid_sparse(rec.X_combined[user_seed_indices])
        if has_seed_norm:
            blended = 0.72 * q_mood_1d + 0.28 * q_seed_1d
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1e-12:
                q_mood_1d = (blended / b_norm).astype(np.float32)

    q_plot_1d, has_plot = rec._unit_centroid_dense(rec.X_plot[anchor_indices])
    q_theme_1d, has_theme = rec._damped_centroid_sparse(rec.X_themes[anchor_indices])
    q_genre_1d, has_genre = rec._damped_centroid_sparse(rec.X_genres[anchor_indices])

    # Score all eligible rows via fast sparse matrix-vector multiplication (~4 ms)
    mask = np.ones(rec.n_items, dtype=bool)
    if not req.include_nsfw:
        mask &= ~rec.is_nsfw
    for ex_idx in excluded_row_set:
        mask[ex_idx] = False

    eligible_idxs = np.flatnonzero(mask)
    raw_cos = np.clip(
        np.asarray(rec.X_combined[eligible_idxs] @ q_mood_1d, dtype=np.float32).ravel(),
        0.0,
        1.0,
    )

    # Add smooth tag alignment bonus for matching the selected moods' target MAL genres/themes
    denom_tags = max(1, min(4, len(target_genres) + len(target_themes)))
    tag_bonus = np.zeros(len(eligible_idxs), dtype=np.float32)
    for pos, r_idx in enumerate(eligible_idxs):
        ii = int(r_idx)
        hits = sum(1 for g in rec.genres[ii] if g in target_genres) + sum(
            1 for t in rec.themes[ii] if t in target_themes
        )
        if hits > 0:
            tag_bonus[pos] = 0.085 * min(1.0, hits / denom_tags)

    effective_sim = np.clip(raw_cos + tag_bonus, 0.0, 1.0)
    qw = float(req.quality_weight)
    b_norms = rec.bayesian_norm[eligible_idxs]
    final_scores = (1.0 - qw) * effective_sim + qw * b_norms

    order = np.lexsort((-effective_sim, -b_norms, -final_scores))
    ep_map = rec.franchise_entrypoint_all if req.include_nsfw else rec.franchise_entrypoint_sfw

    seen_fks: set[str] = set(excluded_fks)
    used_ids: set[int] = set()
    chosen: list[tuple[int, float, float]] = []
    fetch_cap = max(req.top_k, 12)

    for pos in order:
        winner_idx = int(eligible_idxs[pos])
        fk = rec.franchise_keys[winner_idx]
        if fk in seen_fks:
            continue
        seen_fks.add(fk)

        display_idx = ep_map.get(fk, winner_idx)
        if (not req.include_nsfw) and rec.is_nsfw[display_idx]:
            display_idx = winner_idx
        mid = int(rec.mal_ids[display_idx])
        if mid in used_ids:
            continue
        used_ids.add(mid)
        chosen.append((display_idx, float(final_scores[pos]), float(effective_sim[pos])))
        if len(chosen) >= fetch_cap:
            break

    items: list[dict[str, Any]] = []
    for idx, fin_sc, cos_sc in chosen[: req.top_k]:
        p_sim = float(np.clip(np.dot(rec.X_plot[idx], q_plot_1d), 0.0, 1.0)) if has_plot else 0.0
        t_sim = float(np.clip(rec.X_themes[idx].dot(q_theme_1d).item(), 0.0, 1.0)) if has_theme else 0.0
        g_sim = float(np.clip(rec.X_genres[idx].dot(q_genre_1d).item(), 0.0, 1.0)) if has_genre else 0.0
        override = {
            "final_score": fin_sc,
            "display_match_pct": calibrate_match_pct(fin_sc),
            "cosine_similarity": cos_sc,
            "plot_sim": p_sim,
            "theme_sim": t_sim,
            "genre_sim": g_sim,
            "shared_themes": [t for t in rec.themes[idx] if t in target_themes],
            "shared_genres": [g for g in rec.genres[idx] if g in target_genres],
        }
        items.append(serialize_row(state, idx, rec_override=override))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return items, elapsed_ms


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load ML recommender artifacts and initialize SQLite user tables once at startup."""
    application.state.catalog = build_server_state()
    with _connect_db():
        pass
    yield


app = FastAPI(
    title="MoeMatch Hybrid Anime Recommendation API",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_state() -> ServerCatalogState:
    """Retrieve initialized `ServerCatalogState` (lazy-initializing if needed in bare unit tests)."""
    state = getattr(app.state, "catalog", None)
    if state is None:
        state = build_server_state()
        app.state.catalog = state
    return state


@app.get("/", include_in_schema=False)
@app.get("/login", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the pastel 3D glassmorphic MoeMatch single-page web application (including `/login`)."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    """Lightweight cloud health check endpoint for Render / Docker."""
    state = _get_state()
    return {"status": "ok", "catalog_size": state.rec.n_items}


@app.get("/api/auth/me")
def api_auth_me(request: Request) -> dict[str, Any]:
    """Return current authenticated user profile or `authenticated: false` for guests."""
    user_row = _get_current_user_row(request)
    google_enabled = bool(os.environ.get("GOOGLE_CLIENT_ID", "").strip())
    if user_row is None:
        return {"authenticated": False, "user": None, "google_oauth_enabled": google_enabled}
    return {
        "authenticated": True,
        "user": _serialize_user_row(user_row),
        "google_oauth_enabled": google_enabled,
    }


@app.post("/api/auth/register")
def api_auth_register(
    payload: AuthRegisterRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """Register a new MoeMatch account using PBKDF2-HMAC-SHA256 and issue a signed `HttpOnly` cookie."""
    email = payload.email.strip().lower()
    display_name = payload.display_name.strip()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if not display_name:
        raise HTTPException(status_code=400, detail="Display name cannot be empty.")

    salt_hex, hash_hex = _hash_password(payload.password)
    now_iso = datetime.now(timezone.utc).isoformat()

    with _connect_db() as conn:
        try:
            cur = conn.execute(
                """
                INSERT INTO users (email, display_name, password_salt, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (email, display_name, salt_hex, hash_hex, now_iso),
            )
            conn.commit()
            user_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")

        row = conn.execute(
            "SELECT id, email, display_name FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

    _set_session_cookie(response, request, user_id)
    return {"authenticated": True, "user": _serialize_user_row(row)}


@app.post("/api/auth/login")
def api_auth_login(
    payload: AuthLoginRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """Authenticate an existing account and issue a signed `HttpOnly` session cookie."""
    email = payload.email.strip().lower()
    with _connect_db() as conn:
        row = conn.execute(
            "SELECT id, email, display_name, password_salt, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if row is None or not _verify_password(
        payload.password, str(row["password_salt"]), str(row["password_hash"])
    ):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    _set_session_cookie(response, request, int(row["id"]))
    return {"authenticated": True, "user": _serialize_user_row(row)}


@app.post("/api/auth/logout")
def api_auth_logout(response: Response) -> dict[str, Any]:
    """Clear the signed session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.get("/api/user/state")
def api_get_user_state(request: Request) -> dict[str, Any]:
    """Load persisted Watchlist, Weekly Recap, and Mood History for the authenticated user."""
    user_row = _get_current_user_row(request)
    if user_row is None:
        raise HTTPException(status_code=401, detail="Sign in required to access saved user state.")

    with _connect_db() as conn:
        st_row = conn.execute(
            "SELECT watchlist_json, recap_json, mood_history_json FROM user_state WHERE user_id = ?",
            (int(user_row["id"]),),
        ).fetchone()

    if st_row is None:
        return {
            "has_saved_state": False,
            "watchlist": None,
            "recap": None,
            "mood_history": None,
        }

    return {
        "has_saved_state": True,
        "watchlist": json.loads(st_row["watchlist_json"]),
        "recap": json.loads(st_row["recap_json"]),
        "mood_history": json.loads(st_row["mood_history_json"]),
    }


@app.put("/api/user/state")
def api_put_user_state(payload: UserStatePayload, request: Request) -> dict[str, Any]:
    """Persist Watchlist, Weekly Recap, and Mood History for the authenticated user."""
    user_row = _get_current_user_row(request)
    if user_row is None:
        raise HTTPException(status_code=401, detail="Sign in required to save user state.")

    now_iso = datetime.now(timezone.utc).isoformat()
    w_json = json.dumps(payload.watchlist, ensure_ascii=False)
    r_json = json.dumps(payload.recap or {}, ensure_ascii=False)
    m_json = json.dumps(payload.mood_history[:10], ensure_ascii=False)

    with _connect_db() as conn:
        conn.execute(
            """
            INSERT INTO user_state (user_id, watchlist_json, recap_json, mood_history_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                watchlist_json = excluded.watchlist_json,
                recap_json = excluded.recap_json,
                mood_history_json = excluded.mood_history_json,
                updated_at = excluded.updated_at
            """,
            (int(user_row["id"]), w_json, r_json, m_json, now_iso),
        )
        conn.commit()

    return {"ok": True, "watchlist_count": len(payload.watchlist)}


@app.get("/api/bootstrap")
async def api_bootstrap(include_nsfw: bool = False) -> dict[str, Any]:
    """Return initial real catalog payload for Hero Stage, Coverflow, Genres, Picks, Moods, and Watchlist."""
    t0 = time.perf_counter()
    state = _get_state()
    rec = state.rec

    hero_cards = [
        serialize_row(state, rec.mal_id_to_idx[mid]) for mid in state.hero_ids
    ]
    trending_cards = browse_catalog(state, mode="trending", include_nsfw=include_nsfw, limit=8)

    default_seed_id = state.hero_ids[1] if len(state.hero_ids) > 1 else state.hero_ids[0]
    raw_picks = rec.recommend([default_seed_id], top_k=18, include_nsfw=include_nsfw)
    default_picks = [
        serialize_row(state, rec.mal_id_to_idx[int(item["mal_id"])], rec_override=item)
        for item in raw_picks
    ]
    default_seed_detail = serialize_row(state, rec.mal_id_to_idx[default_seed_id])

    # Default watchlist entries used only when browser `localStorage` has none saved yet
    watchlist_defaults: list[dict[str, Any]] = []
    sample_progress = [(7, 58), (5, 42), (10, 42)]
    for pos, wid in enumerate(state.default_watchlist_ids):
        base = serialize_row(state, rec.mal_id_to_idx[wid])
        total_eps = base["episodes"] or 12
        ep_cur = min(total_eps, sample_progress[pos % len(sample_progress)][0])
        pct = int(round((ep_cur / max(1, total_eps)) * 100))
        watchlist_defaults.append(
            {
                "mal_id": base["mal_id"],
                "title": base["title"],
                "watched_eps": ep_cur,
                "total_eps": total_eps,
                "progress": pct,
                "image_url": base["image_url"],
                "accent": base["accent"],
                "genres": base["genres"],
            }
        )

    # Initial 3-card tilted mood stack for default `"Cozy & soft"`
    initial_mood_items, _ = compute_mood_recommendations(
        state,
        MoodRecommendRequest(moods=["Cozy & soft"], top_k=3, include_nsfw=include_nsfw),
    )

    visible_all_genres = [
        g for g in state.all_genres_meta if include_nsfw or not g.get("is_nsfw_genre", False)
    ]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "stats": {
            "total_titles": rec.n_items,
            "genres_count": 21,
            "themes_count": 52,
            "demographics_list": sorted(MAL_DEMOGRAPHICS),
            "cold_load_ms": round(state.cold_load_ms, 1),
            "bootstrap_ms": round(elapsed_ms, 2),
        },
        "hero_stage": hero_cards,
        "trending": trending_cards,
        "default_seeds": [default_seed_detail],
        "default_picks": default_picks,
        "featured_genres": state.featured_genres_meta,
        "all_genres": visible_all_genres,
        "moods": list(MOOD_DEFINITIONS.keys()),
        "initial_mood_stack": initial_mood_items[:3],
        "default_watchlist": watchlist_defaults,
        "starter_presets": state.starter_presets,
    }


@app.get("/api/search")
async def api_search(
    q: str = Query(default="", max_length=120),
    include_nsfw: bool = False,
    limit: int = Query(default=10, ge=1, le=25),
) -> dict[str, Any]:
    """Fast <3 ms Python exact/prefix/substring search across English and Romaji titles."""
    t0 = time.perf_counter()
    state = _get_state()
    rec = state.rec

    norm_q = _normalize_query(q)
    if not norm_q:
        return {"query": q, "latency_ms": 0.0, "results": []}

    q_toks = frozenset(tok for tok in norm_q.split(" ") if tok)
    n_q_toks = len(q_toks)
    q_space = norm_q + " "

    scored: list[tuple[float, int]] = []
    for i in range(rec.n_items):
        if (not include_nsfw) and rec.is_nsfw[i]:
            continue
        p = state.search_norm_primary[i]
        r = state.search_norm_romaji[i]

        if p == norm_q or r == norm_q:
            rel = 1.00
        elif p.startswith(q_space) or r.startswith(q_space):
            rel = 0.91
        elif p.startswith(norm_q) or r.startswith(norm_q):
            rel = 0.85
        elif norm_q in p or norm_q in r:
            rel = 0.74
        else:
            rtoks = state.search_tokens[i]
            if n_q_toks > 0 and q_toks.issubset(rtoks):
                rel = 0.68
            elif n_q_toks >= 2:
                ov = len(q_toks & rtoks)
                rel = 0.50 * (ov / n_q_toks) if ov >= n_q_toks - 1 else 0.0
            else:
                rel = 0.0

        if rel > 0.0:
            scored.append((0.78 * rel + 0.22 * float(state.search_prior[i]), i))

    scored.sort(reverse=True)
    results = [serialize_row(state, idx) for _, idx in scored[:limit]]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"query": q, "latency_ms": round(elapsed_ms, 2), "results": results}


@app.post("/api/recommend")
async def api_recommend(payload: RecommendRequest) -> dict[str, Any]:
    """Generate hybrid multi-channel anime recommendations for 1 to 3 seed `mal_id`s."""
    state = _get_state()
    rec = state.rec

    valid_seeds = [int(sid) for sid in payload.seed_ids if int(sid) in rec.mal_id_to_idx]
    if not valid_seeds:
        raise HTTPException(status_code=400, detail="No valid seed mal_id values provided.")

    t0 = time.perf_counter()
    raw_recs = rec.recommend(
        valid_seeds,
        top_k=payload.top_k,
        quality_weight=payload.quality_weight,
        exclude_same_franchise=payload.exclude_same_franchise,
        prefer_entry_point=payload.prefer_entry_point,
        include_nsfw=payload.include_nsfw,
        include_genres=payload.include_genres,
        exclude_genres=payload.exclude_genres,
        demographics=payload.demographics,
        anime_types=payload.anime_types,
        max_episodes=payload.max_episodes,
        min_year=payload.min_year,
        max_year=payload.max_year,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    seed_details = [serialize_row(state, rec.mal_id_to_idx[sid]) for sid in valid_seeds]
    enriched = [
        serialize_row(state, rec.mal_id_to_idx[int(r["mal_id"])], rec_override=r)
        for r in raw_recs
    ]
    return {
        "seed_details": seed_details,
        "latency_ms": round(elapsed_ms, 2),
        "recommendations": enriched,
    }


@app.post("/api/mood-recommend")
async def api_mood_recommend(payload: MoodRecommendRequest) -> dict[str, Any]:
    """Re-rank the catalog using semantic mood anchor vectors and MAL tag alignment."""
    state = _get_state()
    items, elapsed_ms = compute_mood_recommendations(state, payload)
    return {
        "moods": payload.moods,
        "latency_ms": round(elapsed_ms, 2),
        "mood_stack": items[:3],
        "recommendations": items,
    }


@app.get("/api/browse")
async def api_browse(
    mode: str = Query(default="trending"),
    value: str | None = Query(default=None),
    include_nsfw: bool = False,
    limit: int = Query(default=10, ge=1, le=24),
) -> dict[str, Any]:
    """Browse distinct-franchise anime for Coverflow modes (`trending`, `new_season`, `top_rated`, `genre`)."""
    t0 = time.perf_counter()
    state = _get_state()
    items = browse_catalog(
        state,
        mode=mode,
        value=value,
        include_nsfw=include_nsfw,
        limit=limit,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mode": mode,
        "value": value,
        "latency_ms": round(elapsed_ms, 2),
        "items": items,
    }


@app.get("/api/random")
async def api_random(include_nsfw: bool = False) -> dict[str, Any]:
    """Return a random acclaimed, popular anime from the catalog."""
    state = _get_state()
    pool = state.random_pool_all if include_nsfw else state.random_pool_sfw
    chosen_idx = random.choice(pool)
    return {"anime": serialize_row(state, chosen_idx)}


@app.get("/api/anime/{mal_id}")
async def api_anime_detail(mal_id: int) -> dict[str, Any]:
    """Return full local catalog metadata and cleaned synopsis for `mal_id`."""
    state = _get_state()
    if mal_id not in state.rec.mal_id_to_idx:
        raise HTTPException(status_code=404, detail=f"Anime mal_id={mal_id} not found.")
    return {"anime": serialize_row(state, state.rec.mal_id_to_idx[mal_id])}


@app.get("/api/jikan/{mal_id}")
def api_jikan_proxy(mal_id: int) -> dict[str, Any]:
    """Synchronous threadpool Jikan v4 proxy with 1-hour TTL cache and <=3 req/s rate limit."""
    global _LAST_JIKAN_TS
    now = time.monotonic()

    with _JIKAN_LOCK:
        cached = _JIKAN_CACHE.get(int(mal_id))
        if cached is not None and (now - cached[0]) < JIKAN_TTL_SECONDS:
            return cached[1]

        wait_needed = 0.36 - (time.monotonic() - _LAST_JIKAN_TS)
        if wait_needed > 0:
            time.sleep(wait_needed)
        _LAST_JIKAN_TS = time.monotonic()

    url = f"https://api.jikan.moe/v4/anime/{int(mal_id)}"
    try:
        resp = requests.get(
            url,
            headers={"Accept": "application/json", "User-Agent": "MoeMatch-FastAPI/1.0"},
            timeout=4.5,
        )
        if resp.status_code == 429:
            return {"ok": False, "error": "Jikan v4 rate limit reached (3 req/s). Try again in a moment."}
        if resp.status_code != 200:
            return {"ok": False, "error": f"Jikan v4 returned HTTP {resp.status_code}."}

        data = resp.json().get("data") or {}
        trailer = data.get("trailer") or {}
        aired = data.get("aired") or {}
        trailer_url = trailer.get("url") or trailer.get("embed_url")
        if not trailer_url and trailer.get("youtube_id"):
            trailer_url = f"https://www.youtube.com/watch?v={trailer['youtube_id']}"

        result = {
            "ok": True,
            "mal_id": int(mal_id),
            "status": data.get("status") or "Unknown",
            "aired_string": aired.get("string") or "N/A",
            "rating": data.get("rating") or "N/A",
            "duration": data.get("duration") or "N/A",
            "rank": data.get("rank"),
            "trailer_url": trailer_url,
            "trailer_embed_url": trailer.get("embed_url"),
            "mal_url": data.get("url") or f"https://myanimelist.net/anime/{mal_id}",
        }
        with _JIKAN_LOCK:
            _JIKAN_CACHE[int(mal_id)] = (time.monotonic(), result)
        return result
    except requests.RequestException as exc:
        return {"ok": False, "error": f"Offline or Jikan v4 unreachable ({exc.__class__.__name__})."}
