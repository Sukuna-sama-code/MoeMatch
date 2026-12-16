"""Multi-Channel Feature Engineering & NearestNeighbors Index Builder (`src/features.py`).

Loads `data/anime_master.parquet`, constructs four L2-normalized feature channels
(`themes`, `genres`, `synopsis` TF-IDF+SVD, and `meta` combining `demographics`,
`studios`, and `decade_bucket`), applies square-root channel weights so inner-product
contributions match exact target weights, L2-normalizes the stacked matrix row-wise,
fits a cosine brute-force `NearestNeighbors` index, computes Bayesian quality priors,
and persists fast-loading artifacts to `artifacts/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASTER_PARQUET = PROJECT_ROOT / "data" / "anime_master.parquet"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Top-level channel weights (sum to 1.00)
CHANNEL_WEIGHTS: dict[str, float] = {
    "themes": 0.30,
    "genres": 0.22,
    "synopsis": 0.36,
    "meta": 0.12,
}

# Sub-block weights inside `X_meta` (sum to 1.00)
META_SUBWEIGHTS: dict[str, float] = {
    "demographics": 0.45,
    "studios": 0.35,
    "decade": 0.20,
}

SVD_COMPONENTS = 300
TFIDF_MAX_FEATURES = 25_000
BAYESIAN_VOTE_PERCENTILE = 60.0
TAG_DAMPING_ALPHA = 0.35

ENTRYPOINT_FORMAT_PRIORITY: dict[str, int] = {
    "TV": 0,
    "ONA": 1,
    "Movie": 2,
    "OVA": 3,
    "TV Special": 4,
    "Special": 4,
    "Unknown": 5,
}

SEQUEL_ENTRYPOINT_RE = re.compile(
    r"(?:"
    r"\b(?:[2-9]|\d{2,})(?:st|nd|rd|th)\s+(?:season|part|cour|stage|series|gig)\b"
    r"|\b(?:second|third|fourth|fifth|sixth|final)\s+(?:season|part|cour|stage|series|combustion|exhaust)\b"
    r"|\bthe\s+final\s+season\b"
    r"|\b(?:season|part|cour|movie|ova|ona|stage|phase|chapter|act)\s*(?:[2-9]|\d{2,})\b"
    r"|\b(?:II|III|IV|V|VI|VII|VIII|IX|X)\b"
    r"|\bR2\b"
    r"|\b(?:recaps?|summary|summaries|digest|picture\s+drama|manner\s+movie|prologue|epilogue)\b"
    r")",
    re.IGNORECASE,
)


def is_sequel_or_derivative_title(title: str) -> bool:
    """Detect explicit sequel, recap, or summary markers in an anime title."""
    return bool(SEQUEL_ENTRYPOINT_RE.search(title))


def compute_franchise_entrypoints(
    titles: Sequence[str],
    types: Sequence[str],
    years: np.ndarray,
    members: np.ndarray,
    mal_ids: np.ndarray,
    is_nsfw: np.ndarray,
    franchise_keys: Sequence[str],
) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    """Precompute canonical entry-point row indices per `franchise_key` (SFW and all-inclusive).

    Sort priority per franchise:
        a) Non-sequel title flag (`False` < `True`)
        b) Format priority: `TV` (0) < `ONA` (1) < `Movie` (2) < `OVA` (3) < `TV Special`/`Special` (4) < `Unknown` (5)
        c) Earliest non-null `year` (`9999` sentinel when null so ties fall back to highest `members`)
        d) Highest `members` (`-members`)
        e) Lowest `mal_id` deterministic tie-breaker
    """
    n_items = len(titles)
    sequel_flags = np.fromiter(
        (is_sequel_or_derivative_title(t) for t in titles),
        dtype=bool,
        count=n_items,
    )

    by_fk_sfw: dict[str, list[int]] = {}
    by_fk_all: dict[str, list[int]] = {}
    for idx in range(n_items):
        fk = franchise_keys[idx]
        by_fk_all.setdefault(fk, []).append(idx)
        if not is_nsfw[idx]:
            by_fk_sfw.setdefault(fk, []).append(idx)

    def _entry_sort_key(idx: int) -> tuple[int, int, int, float, int]:
        seq_rank = 1 if sequel_flags[idx] else 0
        fmt_rank = ENTRYPOINT_FORMAT_PRIORITY.get(types[idx], 5)
        yr_val = years[idx]
        yr_rank = 9999 if np.isnan(yr_val) else int(yr_val)
        mem_val = 0.0 if np.isnan(members[idx]) else float(members[idx])
        return (seq_rank, fmt_rank, yr_rank, -mem_val, int(mal_ids[idx]))

    entrypoint_sfw: dict[str, int] = {
        fk: min(idxs, key=_entry_sort_key) for fk, idxs in by_fk_sfw.items()
    }
    entrypoint_all: dict[str, int] = {
        fk: min(idxs, key=_entry_sort_key) for fk, idxs in by_fk_all.items()
    }
    return sequel_flags, entrypoint_sfw, entrypoint_all


@dataclass(frozen=True)
class FeatureBuildReport:
    """Summary statistics produced when building Phase 2 feature artifacts."""

    num_anime: int
    combined_dim: int
    themes_dim: int
    genres_dim: int
    plot_dim: int
    meta_dim: int
    zero_norm_rows: int
    bayesian_global_mean_c: float
    bayesian_prior_votes_m: float
    build_seconds: float


def year_to_decade_tokens(year_val: object) -> list[str]:
    """Map a release year to a single-element decade bucket list, or `[]` if missing."""
    if year_val is None or pd.isna(year_val):
        return []
    yr = int(year_val)
    if yr < 1980:
        return ["pre_1980"]
    if yr < 1990:
        return ["1980s"]
    if yr < 2000:
        return ["1990s"]
    if yr < 2010:
        return ["2000s"]
    if yr < 2020:
        return ["2010s"]
    return ["2020s"]


def fit_idf_weighted_multilabel(
    token_lists: Iterable[Iterable[str]],
    *,
    damping_alpha: float = 0.0,
) -> tuple[MultiLabelBinarizer, np.ndarray, sparse.csr_matrix]:
    """Fit a `MultiLabelBinarizer`, weight columns by mean-scaled smooth IDF, and L2-normalize rows.

    When `damping_alpha > 0.0`, applies smoothed/damped L2 normalization
    `v / sqrt(||v||^2 + damping_alpha)` after scaling `idf` by `mean(idf)` so a single
    common tag (e.g., `'School'`) cannot score a fake `1.00` match against rich multi-tag shows.

    Args:
        token_lists: Sequence of string token iterables (one per anime).
        damping_alpha: Non-negative L2 damping constant (`0.35` for `themes`/`genres`, `0.0` for unit norm).

    Returns:
        Tuple of `(fitted_mlb, idf_vector_float32, normalized_csr_float32)`.
    """
    normalized_inputs = [list(seq) for seq in token_lists]
    mlb = MultiLabelBinarizer(sparse_output=True)
    binary_csr = mlb.fit_transform(normalized_inputs).astype(np.float32).tocsr()

    n_samples = binary_csr.shape[0]
    if binary_csr.shape[1] == 0:
        idf = np.zeros((0,), dtype=np.float32)
        return mlb, idf, binary_csr

    doc_freq = np.asarray(binary_csr.getnnz(axis=0), dtype=np.float32)
    raw_idf = np.log((1.0 + float(n_samples)) / (1.0 + doc_freq)) + 1.0
    mean_idf = float(np.mean(raw_idf)) if len(raw_idf) > 0 else 1.0
    idf = (raw_idf / max(mean_idf, 1e-6)).astype(np.float32)

    weighted = binary_csr.multiply(idf).tocsr().astype(np.float32)
    if damping_alpha > 0.0:
        sq_norms = np.asarray(weighted.multiply(weighted).sum(axis=1), dtype=np.float32).ravel()
        inv_damped = np.where(
            sq_norms > 0.0,
            1.0 / np.sqrt(sq_norms + np.float32(damping_alpha)),
            0.0,
        ).astype(np.float32)
        damped_csr = weighted.multiply(inv_damped[:, None]).tocsr().astype(np.float32)
        return mlb, idf, damped_csr

    unit_csr = normalize(weighted, norm="l2", axis=1, copy=False).tocsr().astype(np.float32)
    return mlb, idf, unit_csr


def build_synopsis_channel(
    synopses: pd.Series,
    *,
    max_features: int = TFIDF_MAX_FEATURES,
    n_components: int = SVD_COMPONENTS,
    random_state: int = 42,
) -> tuple[TfidfVectorizer, TruncatedSVD, np.ndarray]:
    """Build the 300-D L2-normalized LSA plot channel from anime synopses.

    Missing/blank synopses are explicitly forced to exact zero vectors so numerical
    solver noise never assigns false plot similarity to missing descriptions.
    """
    filled = synopses.fillna("").astype(str)
    empty_mask = (filled.str.strip() == "").to_numpy()

    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=max_features,
        dtype=np.float32,
    )
    X_tfidf = tfidf.fit_transform(filled.tolist())

    effective_components = min(n_components, max(1, min(X_tfidf.shape) - 1))
    svd = TruncatedSVD(n_components=effective_components, random_state=random_state)
    X_svd = svd.fit_transform(X_tfidf).astype(np.float32, copy=False)

    if empty_mask.any():
        X_svd[empty_mask] = 0.0

    X_plot = normalize(X_svd, norm="l2", axis=1, copy=False).astype(np.float32, copy=False)
    return tfidf, svd, X_plot


def compute_bayesian_quality(
    scores: pd.Series,
    effective_votes: pd.Series,
    *,
    vote_percentile: float = BAYESIAN_VOTE_PERCENTILE,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute IMDB/MAL-style Bayesian weighted scores and min-max `[0, 1]` normalizations.

    Formula:
        `W = (v / (v + m)) * R + (m / (v + m)) * C`
    where:
        - `v` = `effective_votes` with nulls filled to `0`
        - `C` = global mean across non-null `score` values
        - `R` = `score` with nulls filled to `C` (neutral prior for unrated titles)
        - `m` = 60th percentile of `v`
    """
    v = pd.to_numeric(effective_votes, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    v = np.maximum(v, 0.0)

    raw_scores = pd.to_numeric(scores, errors="coerce")
    valid_scores = raw_scores.dropna()
    global_mean_c = float(valid_scores.mean()) if len(valid_scores) > 0 else 7.0
    r = raw_scores.fillna(global_mean_c).to_numpy(dtype=np.float64)

    prior_m = float(np.percentile(v, vote_percentile))
    denom = v + prior_m
    # Guard against degenerate all-zero votes in synthetic unit tests
    if prior_m <= 0.0:
        w = np.where(v > 0.0, r, global_mean_c)
    else:
        w = (v / denom) * r + (prior_m / denom) * global_mean_c

    w_min = float(np.min(w))
    w_max = float(np.max(w))
    if w_max > w_min:
        bayesian_norm = ((w - w_min) / (w_max - w_min)).astype(np.float32)
    else:
        bayesian_norm = np.full_like(w, 0.5, dtype=np.float32)

    return w.astype(np.float32), bayesian_norm, global_mean_c, prior_m


def build_feature_artifacts(
    master_parquet_path: Path = DEFAULT_MASTER_PARQUET,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> FeatureBuildReport:
    """Build and persist all Phase 2 feature matrices, transformers, NN index, and lookup tables.

    Args:
        master_parquet_path: Path to `data/anime_master.parquet`.
        artifacts_dir: Directory where `.npz`, `.npy`, and `.joblib` artifacts are written.

    Returns:
        `FeatureBuildReport` detailing matrix dimensions, Bayesian constants, and build runtime.
    """
    t0 = time.perf_counter()
    df = pd.read_parquet(master_parquet_path)
    df = df.reset_index(drop=True)
    n_rows = len(df)

    # 1. Themes channel (weight = 0.30, damped L2 alpha = 0.35 to prevent single-tag inflation)
    mlb_themes, idf_themes, X_themes = fit_idf_weighted_multilabel(
        df["themes"], damping_alpha=TAG_DAMPING_ALPHA
    )

    # 2. Genres channel (weight = 0.22, damped L2 alpha = 0.35)
    mlb_genres, idf_genres, X_genres = fit_idf_weighted_multilabel(
        df["genres"], damping_alpha=TAG_DAMPING_ALPHA
    )

    # 3. Synopsis TF-IDF + SVD(300) channel (weight = 0.36)
    tfidf_vec, svd_model, X_plot = build_synopsis_channel(df["synopsis"])

    # 4. Meta channel: demographics (0.45) + studios (0.35) + decade_bucket (0.20) -> weight = 0.12
    mlb_demo, idf_demo, X_demo = fit_idf_weighted_multilabel(df["demographics"])
    mlb_studios, idf_studios, X_studios = fit_idf_weighted_multilabel(df["studios"])
    decade_lists = [year_to_decade_tokens(y) for y in df["year"]]
    mlb_decade, idf_decade, X_decade = fit_idf_weighted_multilabel(decade_lists)

    X_meta_stacked = sparse.hstack(
        [
            X_demo.multiply(np.float32(np.sqrt(META_SUBWEIGHTS["demographics"]))),
            X_studios.multiply(np.float32(np.sqrt(META_SUBWEIGHTS["studios"]))),
            X_decade.multiply(np.float32(np.sqrt(META_SUBWEIGHTS["decade"]))),
        ],
        format="csr",
        dtype=np.float32,
    )
    X_meta = normalize(X_meta_stacked, norm="l2", axis=1, copy=False).tocsr().astype(np.float32)

    # 5. Scale each unit-norm channel block by sqrt(channel_weight), hstack, and row-L2-normalize
    X_plot_csr = sparse.csr_matrix(X_plot, dtype=np.float32)
    X_combined_raw = sparse.hstack(
        [
            X_themes.multiply(np.float32(np.sqrt(CHANNEL_WEIGHTS["themes"]))),
            X_genres.multiply(np.float32(np.sqrt(CHANNEL_WEIGHTS["genres"]))),
            X_plot_csr.multiply(np.float32(np.sqrt(CHANNEL_WEIGHTS["synopsis"]))),
            X_meta.multiply(np.float32(np.sqrt(CHANNEL_WEIGHTS["meta"]))),
        ],
        format="csr",
        dtype=np.float32,
    )
    X_combined = normalize(X_combined_raw, norm="l2", axis=1, copy=False).tocsr().astype(np.float32)

    row_norms = np.asarray(X_combined.multiply(X_combined).sum(axis=1)).ravel()
    zero_norm_rows = int(np.sum(row_norms <= 1e-12))

    # 6. Fit CPU brute-force cosine NearestNeighbors index (n_jobs=1 avoids ~45ms Windows thread dispatch per single-row query)
    nn_index = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1)
    nn_index.fit(X_combined)

    # 7. Compute Bayesian quality scores & canonical franchise entry points
    bayesian_raw, bayesian_norm, global_c, prior_m = compute_bayesian_quality(
        df["score"], df["effective_votes"]
    )

    titles_list = df["title"].astype(str).tolist()
    types_list = df["type"].astype(str).tolist()
    years_arr = df["year"].to_numpy(dtype=np.float64, na_value=np.nan)
    members_arr = df["members"].to_numpy(dtype=np.float64, na_value=np.nan)
    mal_ids_arr = df["mal_id"].to_numpy(dtype=np.int64)
    is_nsfw_arr = df["is_nsfw"].to_numpy(dtype=bool)
    fks_list = df["franchise_key"].astype(str).tolist()

    sequel_flags, entrypoint_sfw, entrypoint_all = compute_franchise_entrypoints(
        titles=titles_list,
        types=types_list,
        years=years_arr,
        members=members_arr,
        mal_ids=mal_ids_arr,
        is_nsfw=is_nsfw_arr,
        franchise_keys=fks_list,
    )

    # 8. Persist uncompressed artifacts for < 2.0s cold-start inference
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(artifacts_dir / "X_combined.npz", X_combined, compressed=False)
    sparse.save_npz(artifacts_dir / "X_themes.npz", X_themes, compressed=False)
    sparse.save_npz(artifacts_dir / "X_genres.npz", X_genres, compressed=False)
    sparse.save_npz(artifacts_dir / "X_meta.npz", X_meta, compressed=False)
    np.save(artifacts_dir / "X_plot.npy", X_plot)

    joblib.dump(nn_index, artifacts_dir / "nn_index.joblib", compress=0)
    joblib.dump(
        {
            "channel_weights": CHANNEL_WEIGHTS,
            "meta_subweights": META_SUBWEIGHTS,
            "mlb_themes": mlb_themes,
            "idf_themes": idf_themes,
            "mlb_genres": mlb_genres,
            "idf_genres": idf_genres,
            "tfidf_synopsis": tfidf_vec,
            "svd_synopsis": svd_model,
            "mlb_demographics": mlb_demo,
            "idf_demographics": idf_demo,
            "mlb_studios": mlb_studios,
            "idf_studios": idf_studios,
            "mlb_decade": mlb_decade,
            "idf_decade": idf_decade,
        },
        artifacts_dir / "transformers.joblib",
        compress=0,
    )

    metadata_bundle = {
        "mal_id": mal_ids_arr,
        "title": titles_list,
        "title_english": [None if pd.isna(v) else str(v) for v in df["title_english"]],
        "type": types_list,
        "episodes": df["episodes"].to_numpy(dtype=np.float64, na_value=np.nan),
        "year": years_arr,
        "score": df["score"].to_numpy(dtype=np.float64, na_value=np.nan),
        "scored_by": df["scored_by"].to_numpy(dtype=np.float64, na_value=np.nan),
        "members": members_arr,
        "effective_votes": df["effective_votes"].to_numpy(dtype=np.float64, na_value=np.nan),
        "genres": [list(x) for x in df["genres"]],
        "themes": [list(x) for x in df["themes"]],
        "demographics": [list(x) for x in df["demographics"]],
        "studios": [list(x) for x in df["studios"]],
        "image_url": [None if pd.isna(v) else str(v) for v in df["image_url"]],
        "is_nsfw": is_nsfw_arr,
        "franchise_key": fks_list,
        "is_sequel_title": sequel_flags,
        "franchise_entrypoint_sfw": entrypoint_sfw,
        "franchise_entrypoint_all": entrypoint_all,
        "bayesian_score": bayesian_raw,
        "bayesian_norm": bayesian_norm,
        "bayesian_global_mean_c": global_c,
        "bayesian_prior_votes_m": prior_m,
    }
    joblib.dump(metadata_bundle, artifacts_dir / "metadata_lookup.joblib", compress=0)

    elapsed = time.perf_counter() - t0
    return FeatureBuildReport(
        num_anime=n_rows,
        combined_dim=int(X_combined.shape[1]),
        themes_dim=int(X_themes.shape[1]),
        genres_dim=int(X_genres.shape[1]),
        plot_dim=int(X_plot.shape[1]),
        meta_dim=int(X_meta.shape[1]),
        zero_norm_rows=zero_norm_rows,
        bayesian_global_mean_c=global_c,
        bayesian_prior_votes_m=prior_m,
        build_seconds=elapsed,
    )


def print_feature_report(report: FeatureBuildReport) -> None:
    """Print a clean summary of the constructed multi-channel feature space."""
    print("=" * 88)
    print("PHASE 2 FEATURE ENGINEERING SUMMARY (`artifacts/`)")
    print("=" * 88)
    print(f"  Catalog size (rows)                   : {report.num_anime:,}")
    print(f"  Combined feature dimension            : {report.combined_dim:,} (float32 CSR)")
    print(f"    - Themes block (w=0.30)             : {report.themes_dim:,} dims")
    print(f"    - Genres block (w=0.22)             : {report.genres_dim:,} dims")
    print(f"    - Plot TF-IDF->SVD block (w=0.36)   : {report.plot_dim:,} dims")
    print(f"    - Meta block (w=0.12; 0.45/0.35/0.20): {report.meta_dim:,} dims")
    print(f"  Zero-norm rows (all channels missing) : {report.zero_norm_rows:,}")
    print(f"  Bayesian global mean score (C)        : {report.bayesian_global_mean_c:.4f}")
    print(f"  Bayesian 60th-pct vote prior (m)      : {report.bayesian_prior_votes_m:,.1f}")
    print(f"  Total offline artifact build time     : {report.build_seconds:.2f} s")


def main() -> None:
    """CLI entrypoint to build and save all Phase 2 feature artifacts."""
    report = build_feature_artifacts()
    print_feature_report(report)


if __name__ == "__main__":
    main()
