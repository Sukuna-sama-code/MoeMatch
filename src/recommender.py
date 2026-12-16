"""Hybrid Cosine + Bayesian Anime Recommendation Engine (`src/recommender.py`).

Provides sub-2s cold-start artifact loading, 3-tier fuzzy/prefix title lookup across
romaji and English titles, 1-to-3 seed taste blending, `n_neighbors=150` retrieval
with exact sparse full-mask fallback, `final_score`-first franchise deduplication,
null-safe optional metadata filtering, zero-norm seed vector guards, and per-channel
explainability breakdowns (`plot_sim`, `theme_sim`, `genre_sim`, `shared_themes`,
`shared_genres`).
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import unicodedata

import joblib
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator

try:
    from rapidfuzz import fuzz as _rf_fuzz  # type: ignore[import-not-found]
except ImportError:
    _rf_fuzz = None

from src.data_prep import SUBTITLE_SPLIT_RE
from src.features import DEFAULT_ARTIFACTS_DIR, compute_franchise_entrypoints

INITIAL_NEIGHBORS = 150
DEFAULT_QUALITY_WEIGHT = 0.22
PRIMARY_FORMATS = {"TV": 3, "Movie": 2, "ONA": 1, "OVA": 1, "TV Special": 0, "Special": 0, "Unknown": -1}
SEQUEL_MARKER_RE = re.compile(
    r"\b(?:R2|season\s*[2-9]|[2-9](?:nd|rd|th)\s+season|part\s*[2-9]|cour\s*[2-9]|"
    r"final\s+season|recaps?|picture\s+dramas?|ova|special|II|III|IV)\b",
    re.IGNORECASE,
)

# Shape-preserving monotonic cubic curve calibrating raw hybrid scores to intuitive 50..99% badges
_MATCH_PCT_CURVE = PchipInterpolator(
    np.array([0.00, 0.20, 0.50, 0.65, 0.78, 1.00], dtype=np.float64),
    np.array([50.0, 55.0, 82.0, 93.0, 99.0, 99.0], dtype=np.float64),
)


def calibrate_match_pct(raw_score: float) -> int:
    """Map a raw hybrid `final_score` in `[0, 1]` to a monotonic `50..99` display percentage."""
    clamped = float(np.clip(raw_score, 0.0, 1.0))
    if clamped >= 0.78:
        return 99
    return int(np.clip(round(float(_MATCH_PCT_CURVE(clamped))), 50, 99))


@dataclass(frozen=True)
class SeedMatch:
    """Resolved anime seed metadata returned by title/ID lookup."""

    row_idx: int
    mal_id: int
    title: str
    title_english: str | None
    franchise_key: str
    matched_query: str


def _normalize_search_text(text: str) -> str:
    """ASCII-fold, lowercase, and collapse punctuation/whitespace for title matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    collapsed = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", collapsed).strip()


def _extract_subtitle_root(title: str) -> str | None:
    """Extract normalized prefix before `: `, `? `, `!! `, or ` - ` if >= 3 chars."""
    m = SUBTITLE_SPLIT_RE.search(title)
    if not m:
        return None
    prefix = _normalize_search_text(title[: m.start()])
    return prefix if len(prefix.replace(" ", "")) >= 3 else None


def _char_trigrams(text: str) -> set[str]:
    """Build character 3-grams for typo-tolerant candidate pre-filtering."""
    padded = f"  {text} "
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


class AnimeRecommender:
    """CPU-first hybrid multi-channel anime recommender with franchise deduplication."""

    def __init__(
        self,
        *,
        X_combined: sparse.csr_matrix,
        X_themes: sparse.csr_matrix,
        X_genres: sparse.csr_matrix,
        X_meta: sparse.csr_matrix,
        X_plot: np.ndarray,
        nn_index: Any,
        metadata: dict[str, Any],
    ) -> None:
        """Initialize the recommender from pre-loaded matrices, index, and metadata."""
        self.X_combined = X_combined.tocsr().astype(np.float32, copy=False)
        self.X_themes = X_themes.tocsr().astype(np.float32, copy=False)
        self.X_genres = X_genres.tocsr().astype(np.float32, copy=False)
        self.X_meta = X_meta.tocsr().astype(np.float32, copy=False)
        self.X_plot = np.asarray(X_plot, dtype=np.float32)
        self.nn_index = nn_index
        if hasattr(self.nn_index, "n_jobs"):
            self.nn_index.n_jobs = 1

        self.mal_ids: np.ndarray = np.asarray(metadata["mal_id"], dtype=np.int64)
        self.titles: list[str] = list(metadata["title"])
        self.titles_english: list[str | None] = list(metadata["title_english"])
        self.types: list[str] = list(metadata["type"])
        self.episodes: np.ndarray = np.asarray(metadata["episodes"], dtype=np.float64)
        self.years: np.ndarray = np.asarray(metadata["year"], dtype=np.float64)
        self.scores: np.ndarray = np.asarray(metadata["score"], dtype=np.float64)
        self.members: np.ndarray = np.asarray(metadata["members"], dtype=np.float64)
        self.effective_votes: np.ndarray = np.asarray(metadata["effective_votes"], dtype=np.float64)
        self.genres: list[list[str]] = list(metadata["genres"])
        self.themes: list[list[str]] = list(metadata["themes"])
        self.demographics: list[list[str]] = list(metadata["demographics"])
        self.studios: list[list[str]] = list(metadata["studios"])
        self.image_urls: list[str | None] = list(metadata["image_url"])
        self.is_nsfw: np.ndarray = np.asarray(metadata["is_nsfw"], dtype=bool)
        self.franchise_keys: list[str] = list(metadata["franchise_key"])
        if "franchise_entrypoint_sfw" in metadata and "franchise_entrypoint_all" in metadata:
            self.franchise_entrypoint_sfw: dict[str, int] = dict(metadata["franchise_entrypoint_sfw"])
            self.franchise_entrypoint_all: dict[str, int] = dict(metadata["franchise_entrypoint_all"])
        else:
            _, self.franchise_entrypoint_sfw, self.franchise_entrypoint_all = (
                compute_franchise_entrypoints(
                    titles=self.titles,
                    types=self.types,
                    years=self.years,
                    members=self.members,
                    mal_ids=self.mal_ids,
                    is_nsfw=self.is_nsfw,
                    franchise_keys=self.franchise_keys,
                )
            )
        self.bayesian_norm: np.ndarray = np.asarray(metadata["bayesian_norm"], dtype=np.float32)
        self.bayesian_global_mean_c: float = float(metadata["bayesian_global_mean_c"])
        self.bayesian_prior_votes_m: float = float(metadata["bayesian_prior_votes_m"])

        self.n_items: int = len(self.mal_ids)
        self._genres_lower: list[set[str]] = [{g.lower() for g in seq} for seq in self.genres]
        self._demos_lower: list[set[str]] = [{d.lower() for d in seq} for seq in self.demographics]
        self._types_lower: list[str] = [t.lower() for t in self.types]

        # Precompute popularity tie-break weights in [0, 1]
        log_mem = np.log1p(np.nan_to_num(self.members, nan=0.0))
        max_log_mem = float(np.max(log_mem)) if len(log_mem) > 0 and np.max(log_mem) > 0 else 1.0
        self._pop_prior: np.ndarray = (log_mem / max_log_mem).astype(np.float32)

        self._build_title_lookup_indexes()

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> "AnimeRecommender":
        """Cold-load all saved matrices, NN index, and lookup tables from `artifacts/`."""
        X_combined = sparse.load_npz(artifacts_dir / "X_combined.npz")
        X_themes = sparse.load_npz(artifacts_dir / "X_themes.npz")
        X_genres = sparse.load_npz(artifacts_dir / "X_genres.npz")
        X_meta = sparse.load_npz(artifacts_dir / "X_meta.npz")
        X_plot = np.load(artifacts_dir / "X_plot.npy")
        nn_index = joblib.load(artifacts_dir / "nn_index.joblib")
        metadata = joblib.load(artifacts_dir / "metadata_lookup.joblib")
        return cls(
            X_combined=X_combined,
            X_themes=X_themes,
            X_genres=X_genres,
            X_meta=X_meta,
            X_plot=X_plot,
            nn_index=nn_index,
            metadata=metadata,
        )

    def _build_title_lookup_indexes(self) -> None:
        """Build fast exact, subtitle-root, and token/trigram inverted lookup tables."""
        self.mal_id_to_idx: dict[int, int] = {
            int(mid): idx for idx, mid in enumerate(self.mal_ids)
        }
        self._exact_casefold: dict[str, list[int]] = {}
        self._exact_norm: dict[str, list[int]] = {}
        self._root_prefix: dict[str, list[int]] = {}
        self._token_inverted: dict[str, list[int]] = {}
        self._norm_variants: list[tuple[str, ...]] = []

        for idx in range(self.n_items):
            raw_candidates = [self.titles[idx]]
            eng = self.titles_english[idx]
            if eng:
                raw_candidates.append(eng)

            norm_set: list[str] = []
            tokens_for_row: set[str] = set()
            roots_for_row: set[str] = set()

            for raw in raw_candidates:
                cf = re.sub(r"\s+", " ", raw.strip().casefold())
                if cf:
                    self._exact_casefold.setdefault(cf, []).append(idx)
                nt = _normalize_search_text(raw)
                if nt and nt not in norm_set:
                    norm_set.append(nt)
                    self._exact_norm.setdefault(nt, []).append(idx)
                    for tok in nt.split(" "):
                        if len(tok) >= 2:
                            tokens_for_row.add(tok)
                root = _extract_subtitle_root(raw)
                if root:
                    roots_for_row.add(root)

            for root in roots_for_row:
                self._root_prefix.setdefault(root, []).append(idx)
            for tok in tokens_for_row:
                self._token_inverted.setdefault(tok, []).append(idx)

            self._norm_variants.append(tuple(norm_set))

    def _rank_exact_or_root_candidates(self, indices: Iterable[int], prefer_base_entry: bool = False) -> int:
        """Select the flagship entry among exact or subtitle-root title matches."""
        best_idx = -1
        best_score = -1e9
        for idx in indices:
            fmt_bonus = PRIMARY_FORMATS.get(self.types[idx], 0) * 0.25
            sequel_penalty = 0.0
            if prefer_base_entry and SEQUEL_MARKER_RE.search(self.titles[idx]):
                sequel_penalty = 0.45
            score = float(self._pop_prior[idx]) + fmt_bonus - sequel_penalty
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    def resolve_seed(self, query: int | str) -> SeedMatch:
        """Resolve a `mal_id` integer or romaji/English title query to a catalog `SeedMatch`.

        Resolution order:
            1. Integer `mal_id` lookup.
            2. Case-folded exact string match (preserving punctuation sequels like `K-On!!`).
            3. Alphanumeric-normalized exact match (`"Steins Gate"` -> `"Steins;Gate"`).
            4. Subtitle-root / word-prefix match (`"Code Geass"` -> `"Code Geass: Hangyaku no Lelouch"`).
            5. Numeric string `mal_id` fallback (after checking exact titles like `"86"`).
            6. Token/trigram shortlist + fuzzy string similarity (`rapidfuzz` or `SequenceMatcher`).
        """
        if isinstance(query, (int, np.integer)):
            mid = int(query)
            if mid not in self.mal_id_to_idx:
                raise ValueError(f"Unknown mal_id: {mid}")
            idx = self.mal_id_to_idx[mid]
            return self._make_seed_match(idx, str(mid))

        raw_q = str(query).strip()
        if not raw_q:
            raise ValueError("Seed anime query cannot be empty.")

        cf_q = re.sub(r"\s+", " ", raw_q.casefold())
        if cf_q in self._exact_casefold:
            idx = self._rank_exact_or_root_candidates(self._exact_casefold[cf_q], prefer_base_entry=False)
            return self._make_seed_match(idx, raw_q)

        norm_q = _normalize_search_text(raw_q)
        if norm_q in self._exact_norm:
            idx = self._rank_exact_or_root_candidates(self._exact_norm[norm_q], prefer_base_entry=False)
            return self._make_seed_match(idx, raw_q)

        if norm_q in self._root_prefix:
            idx = self._rank_exact_or_root_candidates(self._root_prefix[norm_q], prefer_base_entry=True)
            return self._make_seed_match(idx, raw_q)

        if raw_q.isdigit() and int(raw_q) in self.mal_id_to_idx:
            idx = self.mal_id_to_idx[int(raw_q)]
            return self._make_seed_match(idx, raw_q)

        # Prefix match across normalized title variants
        if len(norm_q) >= 4:
            prefix_hits: list[int] = []
            prefix_with_space = norm_q + " "
            for idx, variants in enumerate(self._norm_variants):
                if any(v.startswith(prefix_with_space) for v in variants):
                    prefix_hits.append(idx)
            if prefix_hits:
                idx = self._rank_exact_or_root_candidates(prefix_hits, prefer_base_entry=True)
                return self._make_seed_match(idx, raw_q)

        # Fuzzy fallback using token inverted index (with full-scan trigram fallback for heavy typos)
        q_tokens = [t for t in norm_q.split(" ") if len(t) >= 2]
        candidate_counts: dict[int, int] = {}
        for tok in q_tokens:
            for idx in self._token_inverted.get(tok, ()):
                candidate_counts[idx] = candidate_counts.get(idx, 0) + 1

        if len(candidate_counts) >= 1:
            shortlist = sorted(
                candidate_counts.keys(),
                key=lambda i: (candidate_counts[i], float(self._pop_prior[i])),
                reverse=True,
            )[:250]
        else:
            q_tri = _char_trigrams(norm_q)
            scored_tri: list[tuple[float, int]] = []
            for idx, variants in enumerate(self._norm_variants):
                best_ov = 0.0
                for v in variants:
                    if not v:
                        continue
                    v_tri = _char_trigrams(v)
                    ov = len(q_tri & v_tri) / max(1, len(q_tri | v_tri))
                    if ov > best_ov:
                        best_ov = ov
                if best_ov >= 0.18:
                    scored_tri.append((best_ov + 0.05 * float(self._pop_prior[idx]), idx))
            scored_tri.sort(reverse=True)
            shortlist = [idx for _, idx in scored_tri[:250]]

        best_idx = -1
        best_fuzzy_score = -1.0
        best_raw_sim = 0.0
        for idx in shortlist:
            sim = 0.0
            for v in self._norm_variants[idx]:
                if _rf_fuzz is not None:
                    s = float(_rf_fuzz.WRatio(norm_q, v)) / 100.0
                else:
                    s = SequenceMatcher(None, norm_q, v).ratio()
                if s > sim:
                    sim = s
            combined = 0.88 * sim + 0.12 * float(self._pop_prior[idx])
            if combined > best_fuzzy_score:
                best_fuzzy_score = combined
                best_raw_sim = sim
                best_idx = idx

        if best_idx < 0 or best_raw_sim < 0.45:
            raise ValueError(f"Could not resolve anime title matching: {raw_q!r}")

        return self._make_seed_match(best_idx, raw_q)

    def _make_seed_match(self, idx: int, query: str) -> SeedMatch:
        """Create a `SeedMatch` object from a catalog row index."""
        return SeedMatch(
            row_idx=idx,
            mal_id=int(self.mal_ids[idx]),
            title=self.titles[idx],
            title_english=self.titles_english[idx],
            franchise_key=self.franchise_keys[idx],
            matched_query=query,
        )

    def resolve_seeds(self, seeds: int | str | Sequence[int | str]) -> list[SeedMatch]:
        """Resolve 1 to 3 seed titles or `mal_id`s into deduplicated `SeedMatch` objects."""
        if isinstance(seeds, (int, np.integer, str)):
            seed_list: list[int | str] = [seeds]
        else:
            seed_list = list(seeds)

        if len(seed_list) == 0:
            raise ValueError("At least 1 seed anime is required.")
        if len(seed_list) > 3:
            raise ValueError(f"Taste blending supports 1 to 3 seed anime (received {len(seed_list)}).")

        resolved: list[SeedMatch] = []
        seen_rows: set[int] = set()
        for item in seed_list:
            match = self.resolve_seed(item)
            if match.row_idx not in seen_rows:
                seen_rows.add(match.row_idx)
                resolved.append(match)
        return resolved

    def search_titles(self, query: str, limit: int = 10, include_nsfw: bool = False) -> list[dict[str, Any]]:
        """Search anime titles for UI autocomplete, combining prefix/token relevance and popularity."""
        norm_q = _normalize_search_text(query)
        if not norm_q:
            return []
        q_tokens = set(norm_q.split(" "))
        matches: list[tuple[float, int]] = []
        for idx, variants in enumerate(self._norm_variants):
            if not include_nsfw and self.is_nsfw[idx]:
                continue
            best_rel = 0.0
            for v in variants:
                if v == norm_q:
                    rel = 1.0
                elif v.startswith(norm_q):
                    rel = 0.88
                elif norm_q in v:
                    rel = 0.76
                else:
                    v_tokens = set(v.split(" "))
                    overlap = len(q_tokens & v_tokens)
                    rel = 0.65 * (overlap / len(q_tokens)) if overlap > 0 else 0.0
                if rel > best_rel:
                    best_rel = rel
            if best_rel > 0.0:
                score = 0.78 * best_rel + 0.22 * float(self._pop_prior[idx])
                matches.append((score, idx))

        matches.sort(reverse=True)
        return [
            {
                "mal_id": int(self.mal_ids[idx]),
                "title": self.titles[idx],
                "title_english": self.titles_english[idx],
                "type": self.types[idx],
                "year": None if np.isnan(self.years[idx]) else int(self.years[idx]),
                "score": None if np.isnan(self.scores[idx]) else round(float(self.scores[idx]), 2),
                "image_url": self.image_urls[idx],
            }
            for _, idx in matches[:limit]
        ]

    @staticmethod
    def _unit_centroid_dense(matrix_rows: np.ndarray) -> tuple[np.ndarray, bool]:
        """Average dense rows and L2-normalize safely, returning `(unit_vec, has_nonzero_norm)`."""
        centroid = np.mean(matrix_rows, axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            return np.zeros_like(centroid, dtype=np.float32), False
        return (centroid / norm).astype(np.float32), True

    @staticmethod
    def _unit_centroid_sparse(csr_rows: sparse.csr_matrix) -> tuple[np.ndarray, sparse.csr_matrix, bool]:
        """Average sparse rows and L2-normalize safely, returning `(dense_1d, csr_1xD, has_nonzero_norm)`."""
        centroid = np.asarray(csr_rows.mean(axis=0), dtype=np.float32).ravel()
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            zero_1d = np.zeros_like(centroid, dtype=np.float32)
            return zero_1d, sparse.csr_matrix(zero_1d.reshape(1, -1), dtype=np.float32), False
        unit_1d = (centroid / norm).astype(np.float32)
        return unit_1d, sparse.csr_matrix(unit_1d.reshape(1, -1), dtype=np.float32), True

    @staticmethod
    def _damped_centroid_sparse(csr_rows: sparse.csr_matrix) -> tuple[np.ndarray, bool]:
        """Average damped tag rows while preserving mean damped norm (preventing single-tag re-inflation)."""
        centroid = np.asarray(csr_rows.mean(axis=0), dtype=np.float32).ravel()
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            return np.zeros_like(centroid, dtype=np.float32), False
        row_norms = np.sqrt(np.asarray(csr_rows.multiply(csr_rows).sum(axis=1), dtype=np.float32).ravel())
        nonzero_norms = row_norms[row_norms > 1e-12]
        target_norm = float(np.mean(nonzero_norms)) if len(nonzero_norms) > 0 else 1.0
        scaled_1d = (centroid * (min(1.0, target_norm) / norm)).astype(np.float32)
        return scaled_1d, True

    def _row_passes_filters(
        self,
        idx: int,
        *,
        seed_row_set: set[int],
        seed_franchises: set[str],
        exclude_same_franchise: bool,
        include_nsfw: bool,
        req_genres: set[str] | None,
        excl_genres: set[str] | None,
        req_demos: set[str] | None,
        req_types: set[str] | None,
        max_episodes: int | None,
        min_year: int | None,
        max_year: int | None,
    ) -> bool:
        """Check whether single candidate row `idx` passes all active filters (null-safe)."""
        if idx in seed_row_set:
            return False
        if not include_nsfw and self.is_nsfw[idx]:
            return False
        if exclude_same_franchise and self.franchise_keys[idx] in seed_franchises:
            return False
        if req_types is not None and self._types_lower[idx] not in req_types:
            return False
        if req_genres is not None and not req_genres.issubset(self._genres_lower[idx]):
            return False
        if excl_genres is not None and not self._genres_lower[idx].isdisjoint(excl_genres):
            return False
        if req_demos is not None and self._demos_lower[idx].isdisjoint(req_demos):
            return False
        if max_episodes is not None:
            ep = self.episodes[idx]
            if np.isnan(ep) or ep > max_episodes:
                return False
        if min_year is not None:
            yr = self.years[idx]
            if np.isnan(yr) or yr < min_year:
                return False
        if max_year is not None:
            yr = self.years[idx]
            if np.isnan(yr) or yr > max_year:
                return False
        return True

    def _build_full_eligibility_mask(
        self,
        *,
        seed_row_set: set[int],
        seed_franchises: set[str],
        exclude_same_franchise: bool,
        include_nsfw: bool,
        req_genres: set[str] | None,
        excl_genres: set[str] | None,
        req_demos: set[str] | None,
        req_types: set[str] | None,
        max_episodes: int | None,
        min_year: int | None,
        max_year: int | None,
    ) -> np.ndarray:
        """Build a boolean eligibility mask over all `N` anime rows (null-safe for year/episodes)."""
        mask = np.ones(self.n_items, dtype=bool)
        for r_idx in seed_row_set:
            mask[r_idx] = False

        if not include_nsfw:
            mask &= ~self.is_nsfw

        if exclude_same_franchise and seed_franchises:
            mask &= np.fromiter(
                (fk not in seed_franchises for fk in self.franchise_keys),
                dtype=bool,
                count=self.n_items,
            )

        if req_types is not None:
            mask &= np.fromiter(
                (t in req_types for t in self._types_lower),
                dtype=bool,
                count=self.n_items,
            )
        if req_genres is not None:
            mask &= np.fromiter(
                (req_genres.issubset(gset) for gset in self._genres_lower),
                dtype=bool,
                count=self.n_items,
            )
        if excl_genres is not None:
            mask &= np.fromiter(
                (gset.isdisjoint(excl_genres) for gset in self._genres_lower),
                dtype=bool,
                count=self.n_items,
            )
        if req_demos is not None:
            mask &= np.fromiter(
                (not dset.isdisjoint(req_demos) for dset in self._demos_lower),
                dtype=bool,
                count=self.n_items,
            )

        # Refinement 4: Only apply numeric masks when explicitly non-None
        if max_episodes is not None:
            mask &= (~np.isnan(self.episodes)) & (self.episodes <= max_episodes)
        if min_year is not None:
            mask &= (~np.isnan(self.years)) & (self.years >= min_year)
        if max_year is not None:
            mask &= (~np.isnan(self.years)) & (self.years <= max_year)

        return mask

    def _score_sort_and_dedup(
        self,
        cand_indices: np.ndarray,
        cos_sims: np.ndarray,
        *,
        quality_weight: float,
        exclude_same_franchise: bool,
        top_k: int,
    ) -> list[tuple[int, float, float]]:
        """Compute `final_score` BEFORE candidate-to-candidate `franchise_key` deduplication."""
        if len(cand_indices) == 0:
            return []

        b_norms = self.bayesian_norm[cand_indices]
        final_scores = (1.0 - quality_weight) * cos_sims + quality_weight * b_norms

        # Sort descending by final_score, tie-breaking by bayesian_norm then cosine_similarity
        order = np.lexsort((-cos_sims, -b_norms, -final_scores))

        selected: list[tuple[int, float, float]] = []
        seen_mal_ids: set[int] = set()
        seen_franchises: set[str] = set()
        for pos in order:
            idx = int(cand_indices[pos])
            mid = int(self.mal_ids[idx])
            if mid in seen_mal_ids:
                continue
            if exclude_same_franchise:
                fk = self.franchise_keys[idx]
                if fk in seen_franchises:
                    continue
                seen_franchises.add(fk)
            seen_mal_ids.add(mid)
            selected.append((idx, float(final_scores[pos]), float(cos_sims[pos])))
            if len(selected) >= top_k:
                break
        return selected

    def recommend(
        self,
        seeds: int | str | Sequence[int | str],
        *,
        top_k: int = 10,
        quality_weight: float = DEFAULT_QUALITY_WEIGHT,
        exclude_same_franchise: bool = True,
        prefer_entry_point: bool = True,
        include_nsfw: bool = False,
        include_genres: Sequence[str] | None = None,
        exclude_genres: Sequence[str] | None = None,
        demographics: Sequence[str] | None = None,
        anime_types: Sequence[str] | None = None,
        max_episodes: int | None = None,
        min_year: int | None = None,
        max_year: int | None = None,
    ) -> list[dict[str, Any]]:
        """Recommend top-`K` anime for 1 to 3 seed titles/IDs with hybrid ranking & explainability.

        Args:
            seeds: Single anime title/`mal_id` or sequence of 1 to 3 titles/`mal_id`s.
            top_k: Number of recommendations to return.
            quality_weight: Weight in `[0.0, 1.0]` on `bayesian_norm` (`0.18` default; lower = hidden gems).
            exclude_same_franchise: Strip seed sequels and deduplicate candidate franchises.
            prefer_entry_point: Map winning franchises to their canonical Season 1 / flagship entry point
                when that entry point satisfies all active filters.
            include_nsfw: Allow `"Hentai"` and `"Erotica"` entries when `True`.
            include_genres: Optional genres that candidates must all possess.
            exclude_genres: Optional genres that candidates must not possess.
            demographics: Optional allowed demographics (e.g., `["Seinen", "Josei"]`).
            anime_types: Optional allowed formats (e.g., `["TV", "Movie"]`).
            max_episodes: Optional upper bound on episode count (applied only when non-`None`).
            min_year: Optional lower bound on release year (applied only when non-`None`).
            max_year: Optional upper bound on release year (applied only when non-`None`).

        Returns:
            List of structured recommendation dicts with similarity breakdowns.
        """
        if top_k <= 0:
            return []
        if not (0.0 <= quality_weight <= 1.0):
            raise ValueError(f"quality_weight must be between 0.0 and 1.0 (got {quality_weight}).")

        resolved_seeds = self.resolve_seeds(seeds)
        seed_indices = [s.row_idx for s in resolved_seeds]
        seed_row_set = set(seed_indices)
        seed_franchises = {s.franchise_key for s in resolved_seeds}

        req_genres = {g.strip().lower() for g in include_genres if g.strip()} if include_genres else None
        excl_genres = {g.strip().lower() for g in exclude_genres if g.strip()} if exclude_genres else None
        req_demos = {d.strip().lower() for d in demographics if d.strip()} if demographics else None
        req_types = {t.strip().lower() for t in anime_types if t.strip()} if anime_types else None
        req_genres = req_genres if req_genres else None
        excl_genres = excl_genres if excl_genres else None
        req_demos = req_demos if req_demos else None
        req_types = req_types if req_types else None

        # Build unit/damped query centroids with zero-norm guards
        q_comb_1d, q_comb_csr, has_comb_norm = self._unit_centroid_sparse(self.X_combined[seed_indices])
        q_plot_1d, has_plot_norm = self._unit_centroid_dense(self.X_plot[seed_indices])
        q_themes_1d, has_themes_norm = self._damped_centroid_sparse(self.X_themes[seed_indices])
        q_genres_1d, has_genres_norm = self._damped_centroid_sparse(self.X_genres[seed_indices])

        selected: list[tuple[int, float, float]] = []

        # Fast path: initial retrieval of top 150 cosine neighbors
        if has_comb_norm:
            n_fetch = min(max(INITIAL_NEIGHBORS, top_k * 4), self.n_items)
            distances, neighbor_indices = self.nn_index.kneighbors(q_comb_csr, n_neighbors=n_fetch)
            raw_idxs = neighbor_indices.ravel()
            raw_cos = np.clip(1.0 - distances.ravel(), 0.0, 1.0).astype(np.float32)

            keep_positions = [
                pos
                for pos, c_idx in enumerate(raw_idxs)
                if self._row_passes_filters(
                    int(c_idx),
                    seed_row_set=seed_row_set,
                    seed_franchises=seed_franchises,
                    exclude_same_franchise=exclude_same_franchise,
                    include_nsfw=include_nsfw,
                    req_genres=req_genres,
                    excl_genres=excl_genres,
                    req_demos=req_demos,
                    req_types=req_types,
                    max_episodes=max_episodes,
                    min_year=min_year,
                    max_year=max_year,
                )
            ]
            if keep_positions:
                pos_arr = np.asarray(keep_positions, dtype=np.int64)
                selected = self._score_sort_and_dedup(
                    raw_idxs[pos_arr],
                    raw_cos[pos_arr],
                    quality_weight=quality_weight,
                    exclude_same_franchise=exclude_same_franchise,
                    top_k=top_k,
                )

        # Refinement 3 & 4: Exact sparse full-mask fallback whenever remaining < top_k for ANY reason
        if (not has_comb_norm) or (len(selected) < top_k):
            mask = self._build_full_eligibility_mask(
                seed_row_set=seed_row_set,
                seed_franchises=seed_franchises,
                exclude_same_franchise=exclude_same_franchise,
                include_nsfw=include_nsfw,
                req_genres=req_genres,
                excl_genres=excl_genres,
                req_demos=req_demos,
                req_types=req_types,
                max_episodes=max_episodes,
                min_year=min_year,
                max_year=max_year,
            )
            eligible_idxs = np.flatnonzero(mask)
            if len(eligible_idxs) > 0:
                if has_comb_norm:
                    all_cos = np.asarray(self.X_combined[eligible_idxs] @ q_comb_1d, dtype=np.float32).ravel()
                    all_cos = np.clip(all_cos, 0.0, 1.0)
                else:
                    all_cos = np.zeros(len(eligible_idxs), dtype=np.float32)

                selected = self._score_sort_and_dedup(
                    eligible_idxs,
                    all_cos,
                    quality_weight=quality_weight,
                    exclude_same_franchise=exclude_same_franchise,
                    top_k=top_k,
                )

        # Map each winning franchise to its canonical Season 1 / flagship entry point ONLY when
        # `exclude_same_franchise=True` (when sequels are enabled, preserve distinct seasons/movies as-is)
        ep_lookup = self.franchise_entrypoint_all if include_nsfw else self.franchise_entrypoint_sfw
        resolved_selection: list[tuple[int, float, float]] = []
        used_mal_ids: set[int] = set()

        for winner_idx, fin_score, cos_sim in selected:
            display_idx = winner_idx
            if prefer_entry_point and exclude_same_franchise:
                fk = self.franchise_keys[winner_idx]
                ep_idx = ep_lookup.get(fk)
                if (
                    ep_idx is not None
                    and ep_idx != winner_idx
                    and int(self.mal_ids[ep_idx]) not in used_mal_ids
                    and self._row_passes_filters(
                        ep_idx,
                        seed_row_set=seed_row_set,
                        seed_franchises=seed_franchises,
                        exclude_same_franchise=exclude_same_franchise,
                        include_nsfw=include_nsfw,
                        req_genres=req_genres,
                        excl_genres=excl_genres,
                        req_demos=req_demos,
                        req_types=req_types,
                        max_episodes=max_episodes,
                        min_year=min_year,
                        max_year=max_year,
                    )
                ):
                    display_idx = ep_idx

            cand_mal_id = int(self.mal_ids[display_idx])
            if cand_mal_id in used_mal_ids:
                continue
            used_mal_ids.add(cand_mal_id)
            resolved_selection.append((display_idx, fin_score, cos_sim))
            if len(resolved_selection) >= top_k:
                break

        # Build explainability breakdown against the displayed card so UI tags match cleanly
        seed_themes_union = {t for i in seed_indices for t in self.themes[i]}
        seed_genres_union = {g for i in seed_indices for g in self.genres[i]}

        results: list[dict[str, Any]] = []
        for idx, fin_score, cos_sim in resolved_selection:
            plot_sim = (
                float(np.clip(np.dot(self.X_plot[idx], q_plot_1d), 0.0, 1.0))
                if has_plot_norm
                else 0.0
            )
            theme_sim = (
                float(np.clip(self.X_themes[idx].dot(q_themes_1d).item(), 0.0, 1.0))
                if has_themes_norm
                else 0.0
            )
            genre_sim = (
                float(np.clip(self.X_genres[idx].dot(q_genres_1d).item(), 0.0, 1.0))
                if has_genres_norm
                else 0.0
            )

            ep_val = self.episodes[idx]
            yr_val = self.years[idx]
            sc_val = self.scores[idx]

            results.append(
                {
                    "mal_id": int(self.mal_ids[idx]),
                    "title": self.titles[idx],
                    "title_english": self.titles_english[idx],
                    "type": self.types[idx],
                    "episodes": None if np.isnan(ep_val) else int(ep_val),
                    "year": None if np.isnan(yr_val) else int(yr_val),
                    "score": None if np.isnan(sc_val) else round(float(sc_val), 2),
                    "image_url": self.image_urls[idx],
                    "final_score": round(fin_score, 4),
                    "display_match_pct": calibrate_match_pct(fin_score),
                    "cosine_similarity": round(cos_sim, 4),
                    "shared_themes": [t for t in self.themes[idx] if t in seed_themes_union],
                    "shared_genres": [g for g in self.genres[idx] if g in seed_genres_union],
                    "plot_sim": round(plot_sim, 4),
                    "theme_sim": round(theme_sim, 4),
                    "genre_sim": round(genre_sim, 4),
                }
            )

        return results
