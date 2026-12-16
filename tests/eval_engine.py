"""Automated Verification & Benchmark Suite (`tests/eval_engine.py`).

Preserves all 6 Phase 1 unified master dataset invariant tests and adds Phase 2
hybrid ML recommendation engine tests covering:
- Cold-start artifact load time (< 2.0 s) & exact inner-product channel weights
- Single-seed & multi-seed query latency (< 100 ms)
- 3-tier title lookup (exact, subtitle-root prefix like "Code Geass", numeric "86", typos)
- Zero duplicate titles, zero `is_nsfw` leaks by default, and zero same-franchise sequel spam
  across 6 diverse benchmark seeds
- Null-safe optional filters, full-mask sparse fallback, and zero-norm seed vector guard
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (  # noqa: E402
    CANONICAL_COLUMNS,
    DEFAULT_OUTPUT_PARQUET,
    MAL_DEMOGRAPHICS,
    NOISE_TYPES,
    NSFW_GENRES,
    extract_franchise_key,
    parse_multi_value,
)
from src.features import CHANNEL_WEIGHTS, DEFAULT_ARTIFACTS_DIR  # noqa: E402
from src.recommender import AnimeRecommender, calibrate_match_pct  # noqa: E402

REQUIRED_RESULT_FIELDS: set[str] = {
    "mal_id",
    "title",
    "title_english",
    "type",
    "episodes",
    "year",
    "score",
    "image_url",
    "final_score",
    "display_match_pct",
    "cosine_similarity",
    "shared_themes",
    "shared_genres",
    "plot_sim",
    "theme_sim",
    "genre_sim",
}

BENCHMARK_SEEDS: list[tuple[str, Any]] = [
    ("1. Dark Action / Fantasy", "Attack on Titan"),
    ("2. Sci-Fi Psychological Thriller", "Steins;Gate"),
    ("3. Romance / Drama", "Your Lie in April"),
    ("4. Slice of Life / Comedy", "Bocchi the Rock!"),
    ("5. Classic / Mecha (Prefix Lookup)", "Code Geass"),
    ("6. Multi-Seed Blend (Sci-Fi Thriller + Classic Space Noir)", ["Steins;Gate", "Cowboy Bebop"]),
]


class TestMasterDatasetInvariants(unittest.TestCase):
    """Phase 1 end-to-end verification checks for `data/anime_master.parquet` and `src/data_prep.py`."""

    df: pd.DataFrame
    load_seconds: float

    @classmethod
    def setUpClass(cls) -> None:
        assert DEFAULT_OUTPUT_PARQUET.exists(), (
            f"Missing master parquet artifact at {DEFAULT_OUTPUT_PARQUET}. Run `python src/data_prep.py` first."
        )
        t0 = time.perf_counter()
        cls.df = pd.read_parquet(DEFAULT_OUTPUT_PARQUET)
        cls.load_seconds = time.perf_counter() - t0

    def test_01_fast_parquet_load_and_canonical_schema(self) -> None:
        """Parquet loads in < 2.0s and matches the exact 18 canonical columns."""
        self.assertLess(
            self.load_seconds,
            2.0,
            f"Parquet load took {self.load_seconds:.3f}s (must be < 2.0s per Rule #5).",
        )
        self.assertEqual(list(self.df.columns), CANONICAL_COLUMNS)
        self.assertEqual(len(self.df), 19_956)
        self.assertEqual(str(self.df["mal_id"].dtype), "int64")
        self.assertEqual(str(self.df["is_nsfw"].dtype), "bool")

    def test_02_unique_ids_and_merge_priority_with_backfill(self) -> None:
        """Primary keys are 100% unique, 2026 updates win, 2025 backfills, and symbol sequels stay distinct."""
        self.assertFalse(self.df["mal_id"].isna().any())
        self.assertTrue(self.df["mal_id"].is_unique)

        by_id = self.df.set_index("mal_id")

        # Attack on Titan (16498): 2026 fields prioritized + tags split cleanly into themes vs demographics
        aot = by_id.loc[16498]
        self.assertEqual(aot["title_english"], "Attack on Titan")
        self.assertGreater(int(aot["scored_by"]), 3_000_000)
        self.assertEqual(list(aot["demographics"]), ["Shounen"])
        self.assertNotIn("Shounen", list(aot["themes"]))
        self.assertIn("Military", list(aot["themes"]))

        # Cardcaptor Sakura (232): broken partial scrape in 2025 repaired via 2026
        ccs = by_id.loc[232]
        self.assertEqual(ccs["type"], "TV")
        self.assertGreater(len(ccs["genres"]), 0)
        self.assertGreater(int(ccs["members"]), 100_000)
        self.assertTrue(str(ccs["image_url"]).startswith("https://cdn.myanimelist.net/images/"))

        # Symbol-differentiated sequels (`Gintama` 918 vs `Gintama'` 9969 vs `Gintama°` 28977) remain distinct rows
        for gid in (918, 9969, 28977):
            self.assertIn(gid, by_id.index)

    def test_03_multi_value_parser_and_placeholder_scrubbing(self) -> None:
        """Multi-value parser handles commas, pipes, and stringified Python lists and scrubs placeholders."""
        self.assertEqual(
            parse_multi_value("Action, sci-fi,  SLICE OF LIFE , add some"),
            ["Action", "Sci-Fi", "Slice of Life"],
        )
        self.assertEqual(
            parse_multi_value("Gore|Military|cgdct|Unknown|None found"),
            ["Gore", "Military", "CGDCT"],
        )
        self.assertEqual(
            parse_multi_value("['Action', '  sci-fi ', 'Action', 'add some']"),
            ["Action", "Sci-Fi"],
        )

        forbidden = {"add some", "none found", "unknown", ""}
        for col in ("genres", "themes", "demographics", "studios"):
            for seq in self.df[col]:
                self.assertIsInstance(seq, (list, np.ndarray))
                lowered = {str(x).lower().strip() for x in seq}
                self.assertTrue(
                    lowered.isdisjoint(forbidden),
                    f"Forbidden placeholder leaked into `{col}`: {lowered & forbidden}",
                )

        # Zero MAL boilerplate synopses or `[Written by MAL Rewrite]` tags remaining
        non_null_syn = self.df["synopsis"].dropna().astype(str)
        self.assertEqual(
            int(non_null_syn.str.contains("No synopsis information has been added", case=False).sum()),
            0,
        )
        self.assertEqual(
            int(non_null_syn.str.contains(r"\[Written by MAL Rewrite\]", case=False, regex=True).sum()),
            0,
        )

    def test_04_all_genres_and_demographics_preserved_and_noise_removed(self) -> None:
        """All 21 MAL genres and 5 demographics are preserved; Music/PV/CM noise is removed; `is_nsfw` is exact."""
        observed_genres = {g for seq in self.df["genres"] for g in seq}
        observed_demos = {d for seq in self.df["demographics"] for d in seq}
        self.assertEqual(len(observed_genres), 21)
        self.assertEqual(observed_demos, MAL_DEMOGRAPHICS)

        # Ensure no demographics leaked into themes
        observed_themes = {t for seq in self.df["themes"] for t in seq}
        self.assertTrue(observed_themes.isdisjoint(MAL_DEMOGRAPHICS))

        # Ensure Music, PV, CM noise entries are filtered out
        observed_types = set(self.df["type"].unique())
        self.assertTrue(observed_types.isdisjoint(NOISE_TYPES))

        # Verify `is_nsfw` matches ("Hentai" or "Erotica" in genres) across 100% of rows
        expected_nsfw = [any(g in NSFW_GENRES for g in seq) for seq in self.df["genres"]]
        self.assertEqual(self.df["is_nsfw"].tolist(), expected_nsfw)
        self.assertGreater(int(self.df["is_nsfw"].sum()), 1_500)

    def test_05_effective_votes_bayesian_imputation(self) -> None:
        """`effective_votes` equals `scored_by` when known and imputes 2025-only rows cleanly."""
        known_mask = self.df["scored_by"].notna()
        pd.testing.assert_series_equal(
            self.df.loc[known_mask, "effective_votes"].astype("int64"),
            self.df.loc[known_mask, "scored_by"].astype("int64"),
            check_names=False,
        )

        # Coverage across the 19,956 catalog must exceed 98%
        non_null_rate = float(self.df["effective_votes"].notna().mean())
        self.assertGreater(non_null_rate, 0.98)

        # Imputed values must be non-negative and roughly ~0.45 * members on 2025-only rows
        imputed_mask = self.df["scored_by"].isna() & self.df["effective_votes"].notna()
        self.assertGreater(int(imputed_mask.sum()), 14_000)
        ratios = (
            self.df.loc[imputed_mask, "effective_votes"].astype(float)
            / self.df.loc[imputed_mask & (self.df["members"] > 100), "members"].astype(float)
        ).dropna()
        self.assertTrue(((ratios > 0.40) & (ratios < 0.50)).all())

    def test_06_franchise_key_sequel_normalization(self) -> None:
        """`franchise_key` strips `R2`, `Cour N`, `Season N`, `Part N`, `II/III`, movies, OVAs, and subtitles safely."""
        cases = {
            "Code Geass: Hangyaku no Lelouch": "code geass",
            "Code Geass: Hangyaku no Lelouch R2": "code geass",
            "Hangyaku no Lelouch R2": "hangyaku no lelouch",
            "Bleach: Sennen Kessen-hen": "bleach",
            "Bleach Cour 2": "bleach",
            "Dungeon Meshi 2nd Cour": "dungeon meshi",
            "Shingeki no Kyojin: The Final Season Part 2": "shingeki no kyojin",
            "Re:Zero kara Hajimeru Isekai Seikatsu 2nd Season Part 2": "re zero kara hajimeru isekai seikatsu",
            "Re:Zero kara Hajimeru Isekai Seikatsu - Memory Snow": "re zero kara hajimeru isekai seikatsu",
            "Kaguya-sama wa Kokurasetai? Tensai-tachi no Renai Zunousen OVA": "kaguya sama wa kokurasetai",
            "Mushoku Tensei II: Isekai Ittara Honki Dasu Part 2": "mushoku tensei",
            "Mob Psycho 100": "mob psycho 100",
            "Mob Psycho 100 II": "mob psycho 100",
            "Mob Psycho 100 III": "mob psycho 100",
            "Psycho-Pass 2": "psycho pass",
            "Steins;Gate 0": "steins gate",
            "No. 6": "no 6",
            "86 Part 2": "86",
            "[Oshi no Ko] 3rd Season": "oshi no ko",
            "K-On!": "k on",
            "K-On!: Live House!": "k on",
            "K-On!!: Keikaku!": "k on",
            "Aa! Megami-sama!": "aa megami sama",
            "Jujutsu Kaisen 2nd Season Recaps": "jujutsu kaisen",
            "Gintama'": "gintama",
            "Gintama°": "gintama",
        }
        for raw_title, expected_key in cases.items():
            self.assertEqual(
                extract_franchise_key(raw_title),
                expected_key,
                f"Failed franchise_key extraction for {raw_title!r}",
            )

        self.assertFalse(self.df["franchise_key"].isna().any())
        self.assertTrue((self.df["franchise_key"].str.len() >= 1).all())


class TestHybridRecommenderEngine(unittest.TestCase):
    """Phase 2 ML verification checks for `src/features.py` and `src/recommender.py`."""

    rec: AnimeRecommender
    cold_load_seconds: float

    @classmethod
    def setUpClass(cls) -> None:
        required_files = [
            "X_combined.npz",
            "X_themes.npz",
            "X_genres.npz",
            "X_meta.npz",
            "X_plot.npy",
            "nn_index.joblib",
            "transformers.joblib",
            "metadata_lookup.joblib",
        ]
        for fname in required_files:
            fpath = DEFAULT_ARTIFACTS_DIR / fname
            assert fpath.exists(), f"Missing artifact {fpath}. Run `python src/features.py` first."

        t0 = time.perf_counter()
        cls.rec = AnimeRecommender.from_artifacts(DEFAULT_ARTIFACTS_DIR)
        cls.cold_load_seconds = time.perf_counter() - t0

    def test_07_cold_load_under_2s_and_channel_weight_algebra(self) -> None:
        """Artifacts cold-load in < 2.0s and stacked dot product equals exact weighted channel sum."""
        self.assertLess(
            self.cold_load_seconds,
            2.0,
            f"Cold-start artifact load took {self.cold_load_seconds:.3f}s (must be < 2.0s).",
        )
        self.assertEqual(self.rec.n_items, 19_956)

        # Verify exact sqrt(w_c) inner-product identity (accounting for damped tag row norms)
        i = self.rec.mal_id_to_idx[16498]
        j = self.rec.mal_id_to_idx[5114]
        cos_comb = float(self.rec.X_combined[i].dot(self.rec.X_combined[j].T)[0, 0])
        s_theme = float(self.rec.X_themes[i].dot(self.rec.X_themes[j].T)[0, 0])
        s_genre = float(self.rec.X_genres[i].dot(self.rec.X_genres[j].T)[0, 0])
        s_plot = float(np.dot(self.rec.X_plot[i], self.rec.X_plot[j]))
        s_meta = float(self.rec.X_meta[i].dot(self.rec.X_meta[j].T)[0, 0])
        raw_dot = (
            CHANNEL_WEIGHTS["themes"] * s_theme
            + CHANNEL_WEIGHTS["genres"] * s_genre
            + CHANNEL_WEIGHTS["synopsis"] * s_plot
            + CHANNEL_WEIGHTS["meta"] * s_meta
        )

        def _pre_l2_norm(k: int) -> float:
            nt = float(self.rec.X_themes[k].multiply(self.rec.X_themes[k]).sum())
            ng = float(self.rec.X_genres[k].multiply(self.rec.X_genres[k]).sum())
            np_sq = float(np.dot(self.rec.X_plot[k], self.rec.X_plot[k]))
            nm = float(self.rec.X_meta[k].multiply(self.rec.X_meta[k]).sum())
            return float(
                np.sqrt(
                    CHANNEL_WEIGHTS["themes"] * nt
                    + CHANNEL_WEIGHTS["genres"] * ng
                    + CHANNEL_WEIGHTS["synopsis"] * np_sq
                    + CHANNEL_WEIGHTS["meta"] * nm
                )
            )

        expected = raw_dot / (_pre_l2_norm(i) * _pre_l2_norm(j))
        self.assertAlmostEqual(cos_comb, expected, places=4)

    def test_08_title_lookup_exact_prefix_numeric_and_fuzzy(self) -> None:
        """3-tier resolver handles English titles, subtitle prefixes ('Code Geass'), '86', and typos."""
        self.assertEqual(self.rec.resolve_seed("Attack on Titan").mal_id, 16498)
        self.assertEqual(self.rec.resolve_seed("Steins;Gate").mal_id, 9253)
        self.assertEqual(self.rec.resolve_seed("Your Lie in April").mal_id, 23273)
        self.assertEqual(self.rec.resolve_seed("Fruits Basket").mal_id, 120)
        self.assertEqual(self.rec.resolve_seed("Bocchi the Rock!").mal_id, 47917)
        self.assertEqual(self.rec.resolve_seed("Cowboy Bebop").mal_id, 1)
        # Subtitle-root prefix resolution
        self.assertEqual(self.rec.resolve_seed("Code Geass").mal_id, 1575)
        # Numeric title "86" must resolve to "86" (41457), not mal_id=86
        self.assertEqual(self.rec.resolve_seed("86").mal_id, 41457)
        # Typo-tolerant fuzzy lookups
        self.assertEqual(self.rec.resolve_seed("Steins Gate").mal_id, 9253)
        self.assertEqual(self.rec.resolve_seed("Bochi the Rock").mal_id, 47917)

    def test_09_six_benchmark_seeds_latency_dedup_and_nsfw_safety(self) -> None:
        """All 6 benchmark seeds execute in < 100 ms with zero duplicates, zero NSFW leaks, and zero sequel spam."""
        extra_checks = list(BENCHMARK_SEEDS) + [
            ("Extra Classic Check", "Cowboy Bebop"),
            ("Extra Shojo Romance Check", "Fruits Basket"),
        ]
        for label, seed_query in extra_checks:
            resolved = self.rec.resolve_seeds(seed_query)
            seed_ids = {s.mal_id for s in resolved}
            seed_fks = {s.franchise_key for s in resolved}

            t0 = time.perf_counter()
            recs = self.rec.recommend(seed_query, top_k=10)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            self.assertLess(
                elapsed_ms,
                100.0,
                f"Query {label} ({seed_query!r}) took {elapsed_ms:.1f} ms (must be < 100 ms).",
            )
            self.assertEqual(len(recs), 10, f"Expected 10 recommendations for {seed_query!r}")

            returned_ids = [r["mal_id"] for r in recs]
            returned_titles = [r["title"] for r in recs]
            returned_fks = [
                self.rec.franchise_keys[self.rec.mal_id_to_idx[r["mal_id"]]] for r in recs
            ]

            # Schema check
            for r in recs:
                self.assertEqual(set(r.keys()), REQUIRED_RESULT_FIELDS)
                self.assertGreaterEqual(r["final_score"], 0.0)
                self.assertLessEqual(r["final_score"], 1.0001)

            # Zero self-matches & zero duplicate IDs or titles
            self.assertTrue(seed_ids.isdisjoint(returned_ids))
            self.assertEqual(len(set(returned_ids)), 10)
            self.assertEqual(len(set(returned_titles)), 10)

            # Zero NSFW leaks by default
            for mid in returned_ids:
                self.assertFalse(
                    bool(self.rec.is_nsfw[self.rec.mal_id_to_idx[mid]]),
                    f"NSFW leak in default recommendations for {seed_query!r}: mal_id={mid}",
                )

            # Zero same-franchise sequel spam (vs seed AND candidate-to-candidate)
            self.assertTrue(
                seed_fks.isdisjoint(returned_fks),
                f"Seed franchise leaked into top 10 for {seed_query!r}: {seed_fks & set(returned_fks)}",
            )
            self.assertEqual(
                len(set(returned_fks)),
                10,
                f"Duplicate franchise keys among top 10 recommendations for {seed_query!r}: {returned_fks}",
            )

    def test_10_filters_null_safety_full_mask_fallback_and_zero_norm_guard(self) -> None:
        """Optional filters are null-safe, trigger full-mask fallback under < 100 ms, and guard zero-norm vectors."""
        # 1. Strict niche filter triggering full-mask sparse fallback (`X_combined[mask] @ q.T`)
        t0 = time.perf_counter()
        filtered = self.rec.recommend(
            "Your Lie in April",
            top_k=10,
            include_genres=["Romance"],
            exclude_genres=["Horror"],
            demographics=["Josei"],
            anime_types=["TV"],
            max_episodes=13,
            min_year=2005,
            max_year=2025,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 100.0)
        self.assertGreater(len(filtered), 0)
        for r in filtered:
            idx = self.rec.mal_id_to_idx[r["mal_id"]]
            self.assertIn("Romance", self.rec.genres[idx])
            self.assertNotIn("Horror", self.rec.genres[idx])
            self.assertIn("Josei", self.rec.demographics[idx])
            self.assertEqual(r["type"], "TV")
            self.assertIsNotNone(r["episodes"])
            self.assertLessEqual(int(r["episodes"]), 13)
            self.assertIsNotNone(r["year"])
            self.assertTrue(2005 <= int(r["year"]) <= 2025)

        # 2. Default unfiltered query must NOT block null-year rows (Movie/OVA classics from 2025 catalog)
        movie_recs = self.rec.recommend("Cowboy Bebop: Tengoku no Tobira", top_k=25, anime_types=["Movie"])
        self.assertEqual(len(movie_recs), 25)
        self.assertTrue(
            any(r["year"] is None for r in movie_recs),
            "Null-year rows were unexpectedly dropped when min_year and max_year were both None!",
        )

        # 3. Zero-norm seed vector guard: test on an actual all-zero feature row in the catalog
        row_norms = np.asarray(self.rec.X_combined.multiply(self.rec.X_combined).sum(axis=1)).ravel()
        zero_rows = np.flatnonzero(row_norms <= 1e-12)
        self.assertGreater(len(zero_rows), 0)
        zero_seed_id = int(self.rec.mal_ids[zero_rows[0]])
        fallback_recs = self.rec.recommend(zero_seed_id, top_k=5)
        self.assertEqual(len(fallback_recs), 5)
        for r in fallback_recs:
            self.assertEqual(r["cosine_similarity"], 0.0)
            self.assertFalse(np.isnan(r["final_score"]))

    def test_11_prefer_entry_point_cures_sequel_survivorship_bias(self) -> None:
        """`prefer_entry_point=True` maps winning franchises to Season 1 / flagship TV entry points."""
        # 1. Steins;Gate -> Re:Zero Season 1 (31240, TV 2016) instead of 2nd Season (39587)
        sg_recs = self.rec.recommend("Steins;Gate", top_k=5, prefer_entry_point=True)
        self.assertEqual(sg_recs[0]["mal_id"], 31240)
        self.assertEqual(sg_recs[0]["title"], "Re:Zero kara Hajimeru Isekai Seikatsu")
        self.assertEqual(sg_recs[0]["type"], "TV")

        sg_raw = self.rec.recommend("Steins;Gate", top_k=5, prefer_entry_point=False)
        self.assertEqual(sg_raw[0]["mal_id"], 39587)

        # 2. Bocchi the Rock! -> K-On! main TV series (5680, TV 2009) instead of Live House! Special (6862)
        bocchi_recs = self.rec.recommend("Bocchi the Rock!", top_k=5, prefer_entry_point=True)
        self.assertEqual(bocchi_recs[0]["mal_id"], 5680)
        self.assertEqual(bocchi_recs[0]["title"], "K-On!")
        self.assertEqual(bocchi_recs[0]["type"], "TV")
        bocchi_ids = [r["mal_id"] for r in bocchi_recs]
        self.assertIn(33573, bocchi_ids)  # BanG Dream! Season 1 TV (2017) instead of 3rd Season

        # 3. Filter-aware fallback: Attack on Titan -> Kabaneri TV (28623) by default, Movie (33519) when anime_types=["Movie"]
        aot_default = self.rec.recommend("Attack on Titan", top_k=5, prefer_entry_point=True)
        self.assertEqual(aot_default[0]["mal_id"], 28623)
        self.assertEqual(aot_default[0]["type"], "TV")

        aot_movies = self.rec.recommend(
            "Attack on Titan",
            top_k=5,
            prefer_entry_point=True,
            anime_types=["Movie"],
        )
        self.assertTrue(all(r["type"] == "Movie" for r in aot_movies))
        self.assertEqual(aot_movies[0]["mal_id"], 33519)

    def test_12_no_duplicate_ids_when_sequels_enabled(self) -> None:
        """`exclude_same_franchise=False` + `prefer_entry_point=True` never duplicates `mal_id`s, damps 1-tag inflation, and calibrates `display_match_pct`."""
        # 1. Exact live-testing crash reproducer: Jujutsu Kaisen 0 + Adventure + sequels enabled
        jjk_adv = self.rec.recommend(
            "Jujutsu Kaisen 0",
            top_k=15,
            exclude_same_franchise=False,
            prefer_entry_point=True,
            include_genres=["Adventure"],
        )
        self.assertEqual(len(jjk_adv), 15)
        adv_ids = [r["mal_id"] for r in jjk_adv]
        self.assertEqual(len(adv_ids), len(set(adv_ids)), f"Duplicate mal_ids returned: {adv_ids}")

        # Verify distinct franchise seasons are preserved (not collapsed onto 1 ID) across multi-season seeds
        for query in ("Jujutsu Kaisen 0", "Attack on Titan", "Hunter x Hunter"):
            recs_seq = self.rec.recommend(
                query,
                top_k=15,
                exclude_same_franchise=False,
                prefer_entry_point=True,
            )
            ids_seq = [r["mal_id"] for r in recs_seq]
            self.assertEqual(len(ids_seq), len(set(ids_seq)))

        # 2. Single-tag damping sanity check: Jujutsu Kaisen 0 (1 theme: ['School']) cannot score 1.00 theme_sim
        jjk_default = self.rec.recommend("Jujutsu Kaisen 0", top_k=10)
        self.assertTrue(all(r["theme_sim"] < 0.75 for r in jjk_default))
        # Plural "Jujutsu Kaisen 2nd Season Recaps" (56243) must NOT leak when exclude_same_franchise=True
        self.assertNotIn(56243, [r["mal_id"] for r in jjk_default])

        # 3. Calibrated `display_match_pct` anchors & monotonicity
        self.assertEqual(calibrate_match_pct(0.00), 50)
        self.assertEqual(calibrate_match_pct(0.20), 55)
        self.assertEqual(calibrate_match_pct(0.50), 82)
        self.assertEqual(calibrate_match_pct(0.65), 93)
        self.assertEqual(calibrate_match_pct(0.78), 99)
        self.assertEqual(calibrate_match_pct(0.95), 99)
        pcts = [r["display_match_pct"] for r in jjk_default]
        self.assertTrue(all(50 <= p <= 99 for p in pcts))
        self.assertEqual(pcts, sorted(pcts, reverse=True))


def print_six_seed_benchmark(rec: AnimeRecommender, cold_load_seconds: float) -> None:
    """Print the Top 5 recommendations and per-channel similarity breakdowns across all 6 seeds."""
    print("\n" + "=" * 104)
    print(f"PHASE 2 BENCHMARK & EXPLAINABILITY REPORT (Cold-Load: {cold_load_seconds * 1000:.1f} ms)")
    print("=" * 104)

    for label, seed_query in BENCHMARK_SEEDS:
        t0 = time.perf_counter()
        resolved = rec.resolve_seeds(seed_query)
        top5 = rec.recommend(seed_query, top_k=5)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        resolved_desc = " + ".join(
            f"{s.title}" + (f" ({s.title_english})" if s.title_english and s.title_english != s.title else "")
            + f" [id={s.mal_id}]"
            for s in resolved
        )
        print(f"\n>>> {label}")
        print(f"    Resolved Seed(s) : {resolved_desc}")
        print(f"    Query Latency    : {latency_ms:.2f} ms")
        for rank, item in enumerate(top5, start=1):
            eng_part = (
                f" / {item['title_english']}"
                if item["title_english"] and item["title_english"] != item["title"]
                else ""
            )
            yr_str = str(item["year"]) if item["year"] is not None else "N/A"
            sc_str = f"{item['score']:.2f}" if item["score"] is not None else "N/A"
            print(
                f"    {rank}. {item['title']}{eng_part} "
                f"[{item['type']}, {yr_str}, MAL {sc_str}]"
            )
            print(
                f"       final={item['final_score']:.4f} | cos={item['cosine_similarity']:.4f} "
                f"(plot={item['plot_sim']:.3f}, theme={item['theme_sim']:.3f}, genre={item['genre_sim']:.3f}) "
                f"| themes={item['shared_themes']} | genres={item['shared_genres']}"
            )


def run_suite() -> int:
    """Run all Phase 1 and Phase 2 verification tests and print the 6-seed benchmark report."""
    print("=" * 104)
    print("RUNNING PHASE 1 + PHASE 2 VERIFICATION SUITE (`tests/eval_engine.py`)")
    print("=" * 104)
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestMasterDatasetInvariants),
            loader.loadTestsFromTestCase(TestHybridRecommenderEngine),
        ]
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    print(
        f"\nALL {result.testsRun} VERIFICATION CHECKS PASSED "
        f"(Parquet load: {TestMasterDatasetInvariants.load_seconds * 1000:.1f} ms | "
        f"Recommender cold load: {TestHybridRecommenderEngine.cold_load_seconds * 1000:.1f} ms)."
    )
    print_six_seed_benchmark(
        TestHybridRecommenderEngine.rec,
        TestHybridRecommenderEngine.cold_load_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_suite())
