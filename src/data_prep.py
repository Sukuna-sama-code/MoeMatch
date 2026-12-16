"""Unified Master Dataset pipeline (`src/data_prep.py`).

Harmonizes `dataset_2025/mal_anime.csv` and `dataset_2026/anime_dataset.csv` into
`data/anime_master.parquet` with canonical schema, 2026-priority merging with
2025 backfilling, clean multi-value list fields, Bayesian `effective_votes`,
instant `is_nsfw` flagging, noise format removal, and `franchise_key` extraction.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_2025 = PROJECT_ROOT / "dataset_2025" / "mal_anime.csv"
DEFAULT_CSV_2026 = PROJECT_ROOT / "dataset_2026" / "anime_dataset.csv"
DEFAULT_OUTPUT_PARQUET = PROJECT_ROOT / "data" / "anime_master.parquet"

CANONICAL_COLUMNS: list[str] = [
    "mal_id",
    "title",
    "title_english",
    "type",
    "episodes",
    "year",
    "score",
    "scored_by",
    "members",
    "effective_votes",
    "genres",
    "themes",
    "demographics",
    "studios",
    "synopsis",
    "image_url",
    "is_nsfw",
    "franchise_key",
]

MAL_DEMOGRAPHICS: set[str] = {"Josei", "Kids", "Seinen", "Shoujo", "Shounen"}
NSFW_GENRES: set[str] = {"Hentai", "Erotica"}
NOISE_TYPES: set[str] = {"Music", "PV", "CM"}
VALID_TYPES: dict[str, str] = {
    "tv": "TV",
    "movie": "Movie",
    "ova": "OVA",
    "ona": "ONA",
    "tv special": "TV Special",
    "special": "Special",
    "music": "Music",
    "pv": "PV",
    "cm": "CM",
    "unknown": "Unknown",
}

PLACEHOLDER_TOKENS: set[str] = {
    "",
    "unknown",
    "none",
    "none found",
    "add some",
    "n/a",
    "na",
    "?",
    "[]",
    "nan",
    "null",
}

# Canonical casing lookup for official MAL genres, themes, demographics, and special tokens
KNOWN_CANONICAL_CASING: dict[str, str] = {
    tok.lower(): tok
    for tok in [
        # 21 MAL Genres
        "Action",
        "Adventure",
        "Avant Garde",
        "Award Winning",
        "Boys Love",
        "Comedy",
        "Drama",
        "Ecchi",
        "Erotica",
        "Fantasy",
        "Girls Love",
        "Gourmet",
        "Hentai",
        "Horror",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Slice of Life",
        "Sports",
        "Supernatural",
        "Suspense",
        # 5 MAL Demographics
        "Josei",
        "Kids",
        "Seinen",
        "Shoujo",
        "Shounen",
        # 52 MAL Themes
        "Adult Cast",
        "Anthropomorphic",
        "CGDCT",
        "Childcare",
        "Combat Sports",
        "Crossdressing",
        "Delinquents",
        "Detective",
        "Educational",
        "Gag Humor",
        "Gore",
        "Harem",
        "High Stakes Game",
        "Historical",
        "Idols (Female)",
        "Idols (Male)",
        "Isekai",
        "Iyashikei",
        "Love Polygon",
        "Love Status Quo",
        "Magical Sex Shift",
        "Mahou Shoujo",
        "Martial Arts",
        "Mecha",
        "Medical",
        "Military",
        "Music",
        "Mythology",
        "Organized Crime",
        "Otaku Culture",
        "Parody",
        "Performing Arts",
        "Pets",
        "Psychological",
        "Racing",
        "Reincarnation",
        "Reverse Harem",
        "Samurai",
        "School",
        "Showbiz",
        "Space",
        "Strategy Game",
        "Super Power",
        "Survival",
        "Team Sports",
        "Time Travel",
        "Urban Fantasy",
        "Vampire",
        "Video Game",
        "Villainess",
        "Visual Arts",
        "Workplace",
        # Common stylized studio names
        "ufotable",
        "J.C.Staff",
        "A-1 Pictures",
        " Wit Studio".strip(),
        "MAPPA",
        "OLM",
        "TMS Entertainment",
        "AIC",
        "GONZO",
        "SHAFT",
        " Production I.G".strip(),
        " Bones".strip(),
        " Madhouse".strip(),
        "CloverWorks",
        "CoMix Wave Films",
        "P.A. Works",
    ]
}

BOILERPLATE_SYNOPSIS_RE = re.compile(
    r"^\s*(?:no synopsis information has been added|no description available|unknown\s*$)",
    re.IGNORECASE,
)
MAL_REWRITE_TAG_RE = re.compile(r"\s*\[Written by MAL Rewrite\]\s*", re.IGNORECASE)
PREMIERED_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Franchise normalization regexes
PAREN_TAG_RE = re.compile(
    r"\s*[\(\[]\s*(?:TV|Movie|OVA|ONA|Special|TV Special|Music|PV|CM|19\d{2}|20\d{2})\s*[\)\]]\s*",
    re.IGNORECASE,
)
SUBTITLE_SPLIT_RE = re.compile(r"(?:[:?]|\s+-|!{2,})\s+")
SEQUEL_SUFFIX_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\s+\b(?:the\s+)?final\s+season(?:\s+(?:part|cour)\s*\d+)?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s+\b(?:season|part|cour|stage|phase|chapter|arc|act)\s*\d+\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s+\b\d+(?:st|nd|rd|th)\s+(?:season|part|cour|stage|series)\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s+\b(?:second|third|fourth|fifth|sixth|final)\s+(?:season|stage|series|part|cour)\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"\s+\bR2\s*$", re.IGNORECASE),
    re.compile(
        r"\s+\b(?:the\s+)?(?:movie|ova|ona|tv\s+special|specials?|recaps?|summaries|summary|picture\s+dramas?|prologue|epilogue)(?:\s*\d+)?\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"\s+\b(?:II|III|IV|V|VI|VII|VIII|IX|X)\s*$"),
]
TRAILING_DIGIT_RE = re.compile(r"^(?P<prefix>.+?)\s+(?P<digit>[02-9])\s*$")
PROTECTED_DIGIT_PREFIX_ENDINGS = (
    "no",
    "vol",
    "ep",
    "episode",
    "level",
    "lv",
    "type",
    "zero",
    "plus",
    "minus",
    "apollo",
    "area",
    "room",
    "route",
    "tokyo",
    "district",
)


@dataclass(frozen=True)
class MergeReport:
    """Summary metrics produced by the unified master dataset build."""

    rows_2025_raw: int
    rows_2026_raw: int
    overlap_mal_id: int
    overlap_title_fallback: int
    only_2025: int
    only_2026: int
    noise_removed: int
    total_unique_anime: int
    median_vote_to_member_ratio: float
    backfilled_votes_count: int


def _canonicalize_token(token: str, preserve_studio_case: bool = False) -> str:
    """Normalize whitespace and apply canonical casing to a single tag or studio token."""
    cleaned = re.sub(r"\s+", " ", token).strip().strip("\"'")
    low = cleaned.lower()
    if low in PLACEHOLDER_TOKENS:
        return ""
    if low in KNOWN_CANONICAL_CASING:
        return KNOWN_CANONICAL_CASING[low]
    if preserve_studio_case and any(ch.isupper() for ch in cleaned[1:]):
        return cleaned
    if cleaned.islower() or cleaned.isupper():
        if len(cleaned) <= 3 and cleaned.isupper():
            return cleaned
        return " ".join(
            w.capitalize() if w.lower() not in {"of", "no", "to", "wa", "in", "on", "the", "and"} or idx == 0 else w.lower()
            for idx, w in enumerate(cleaned.split(" "))
        )
    return cleaned


def parse_multi_value(
    raw: object,
    *,
    preserve_studio_case: bool = False,
) -> list[str]:
    """Parse multi-value fields cleanly across pipes, commas, lists, or stringified Python lists.

    Args:
        raw: Input scalar, list, pipe-separated string, comma-separated string,
            or stringified Python list (e.g., `"['Action', 'Sci-Fi']"`).
        preserve_studio_case: Preserve mixed-case studio stylizations when unknown.

    Returns:
        Deduplicated list of canonical, non-empty strings.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, set, np.ndarray)):
        raw_items: Iterable[object] = raw
    else:
        text = str(raw).strip()
        if text.lower() in PLACEHOLDER_TOKENS:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple, set)):
                    raw_items = parsed
                else:
                    raw_items = [text]
            except (ValueError, SyntaxError):
                inner = text[1:-1]
                raw_items = inner.split("|") if "|" in inner else inner.split(",")
        elif "|" in text:
            raw_items = text.split("|")
        else:
            raw_items = text.split(",")

    seen_lower: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        canon = _canonicalize_token(str(item), preserve_studio_case=preserve_studio_case)
        if not canon:
            continue
        key = canon.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            result.append(canon)
    return result


def split_tags_and_demographics(tags: Iterable[str]) -> tuple[list[str], list[str]]:
    """Separate combined 2026 `tags` tokens into `(themes, demographics)`."""
    themes: list[str] = []
    demographics: list[str] = []
    for tok in tags:
        if tok in MAL_DEMOGRAPHICS:
            if tok not in demographics:
                demographics.append(tok)
        else:
            if tok not in themes:
                themes.append(tok)
    return themes, demographics


def clean_synopsis(raw: object) -> str | None:
    """Clean a raw description, returning None for nulls or MAL boilerplate placeholders."""
    if raw is None or pd.isna(raw):
        return None
    text = str(raw).strip()
    if not text or BOILERPLATE_SYNOPSIS_RE.search(text):
        return None
    text = MAL_REWRITE_TAG_RE.sub(" ", text).strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\r\n?", "\n", text).strip()
    return text if text else None


def clean_image_url(raw: object) -> str | None:
    """Normalize MAL cover image URLs onto the direct `cdn.myanimelist.net` CDN."""
    if raw is None or pd.isna(raw):
        return None
    url = str(raw).strip()
    if not url or url.lower() in PLACEHOLDER_TOKENS:
        return None
    if url.startswith("https://myanimelist.net/images/"):
        url = url.replace("https://myanimelist.net/images/", "https://cdn.myanimelist.net/images/", 1)
    elif url.startswith("http://myanimelist.net/images/"):
        url = url.replace("http://myanimelist.net/images/", "https://cdn.myanimelist.net/images/", 1)
    return url


def normalize_anime_type(raw: object) -> str:
    """Standardize raw format/Type strings into canonical format labels."""
    if raw is None or pd.isna(raw):
        return "Unknown"
    key = re.sub(r"\s+", " ", str(raw)).strip().lower()
    return VALID_TYPES.get(key, "Unknown")


def _ascii_alnum_collapse(text: str) -> str:
    """Fold Unicode accents to ASCII, lowercase, and collapse non-alphanumeric chars."""
    decomposed = unicodedata.normalize("NFKD", text)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = no_marks.lower()
    collapsed = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", collapsed).strip()


def _alnum_count(text: str) -> int:
    """Count ASCII alphanumeric characters in a candidate franchise prefix."""
    return len(re.sub(r"[^A-Za-z0-9]", "", text))


def extract_franchise_key(title: object) -> str:
    """Extract a normalized base `franchise_key` from an anime title for sequel suppression.

    Strips parenthetical format/year tags, subtitle delimiters (`: `, `? `, `!! `, ` - `)
    when preceded by a substantive root prefix, and iterative sequel markers including
    `Season N`, `Nth Season`, `Part N`, `Cour N`, `Final Season`, `R2`, `Movie N`,
    `OVA`/`ONA`, Roman numerals (`II`–`X`), and sequel digits.

    Args:
        title: Raw romaji or canonical anime title.

    Returns:
        Non-empty lowercase alphanumeric franchise key.
    """
    if title is None or pd.isna(title):
        return "unknown"
    raw_str = str(title).strip()
    if not raw_str:
        return "unknown"

    full_fallback = _ascii_alnum_collapse(raw_str)
    if not full_fallback:
        return raw_str.lower()

    working = PAREN_TAG_RE.sub(" ", raw_str)
    working = working.replace("[", " ").replace("]", " ")
    working = re.sub(r"\s+", " ", working).strip()

    # Split off subtitle after `: `, `? `, `!! `, or ` - ` if root prefix has >= 2 alnum chars (excluding bare "Re")
    sub_match = SUBTITLE_SPLIT_RE.search(working)
    if sub_match:
        candidate_prefix = working[: sub_match.start()].strip()
        if _alnum_count(candidate_prefix) >= 2 and _ascii_alnum_collapse(candidate_prefix) not in {"re"}:
            working = candidate_prefix

    # Iteratively strip sequel/format suffixes until stable
    changed = True
    while changed:
        changed = False
        for pattern in SEQUEL_SUFFIX_PATTERNS:
            m = pattern.search(working)
            if m:
                candidate = working[: m.start()].strip(" -:!?.")
                # Require >= 4 alnum chars before Roman numerals, >= 2 for explicit sequel words
                min_len = 4 if "II|III" in pattern.pattern else 2
                if _alnum_count(candidate) >= min_len:
                    working = candidate
                    changed = True
                    break

        if not changed:
            m_digit = TRAILING_DIGIT_RE.match(working)
            if m_digit:
                prefix = m_digit.group("prefix").strip(" -:!?.")
                norm_prefix = _ascii_alnum_collapse(prefix)
                last_word = norm_prefix.split(" ")[-1] if norm_prefix else ""
                if (
                    _alnum_count(prefix) >= 5
                    and last_word not in PROTECTED_DIGIT_PREFIX_ENDINGS
                    and not last_word.isdigit()
                ):
                    working = prefix
                    changed = True

    key = _ascii_alnum_collapse(working)
    if len(key.replace(" ", "")) < 2:
        return full_fallback
    return key


def _parse_clean_int_series(series: pd.Series, strip_commas: bool = False) -> pd.Series:
    """Convert a string or float series to nullable Pandas `Int64`, coercing invalid values."""
    work = series.copy()
    if strip_commas:
        work = work.astype("string").str.replace(",", "", regex=False)
    numeric = pd.to_numeric(work, errors="coerce")
    numeric = numeric.where(numeric > 0) if series.name in {"episodes"} else numeric
    return numeric.round().astype("Int64")


def _extract_year_2025(df25: pd.DataFrame) -> pd.Series:
    """Extract release year from `Released_Year`, falling back to `Premiered` regex."""
    yr = pd.to_numeric(df25["Released_Year"], errors="coerce")
    missing_mask = yr.isna() & df25["Premiered"].notna()
    if missing_mask.any():
        extracted = (
            df25.loc[missing_mask, "Premiered"]
            .astype(str)
            .str.extract(PREMIERED_YEAR_RE, expand=False)
        )
        yr.loc[missing_mask] = pd.to_numeric(extracted, errors="coerce")
    return yr.round().astype("Int64")


def standardize_2025(df25_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize the raw 2025 MAL DataFrame into canonical columns."""
    df = df25_raw.drop_duplicates(subset=["myanimelist_id"], keep="first").copy()
    out = pd.DataFrame(index=df.index)
    out["mal_id"] = pd.to_numeric(df["myanimelist_id"], errors="coerce").astype("Int64")
    out["title"] = df["title"].astype("string").str.strip()
    out["title_english"] = pd.Series(pd.NA, index=df.index, dtype="string")
    out["type"] = df["Type"].map(normalize_anime_type).astype("string")
    ep_num = pd.to_numeric(df["Episodes"], errors="coerce")
    out["episodes"] = ep_num.where(ep_num > 0).round().astype("Int64")
    out["year"] = _extract_year_2025(df)
    out["score"] = pd.to_numeric(df["Score"], errors="coerce").astype("float64")
    out["scored_by"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    out["members"] = _parse_clean_int_series(df["Members"], strip_commas=True)
    out["genres"] = [parse_multi_value(v) for v in df["Genres"]]
    out["themes"] = [parse_multi_value(v) for v in df["Themes"]]
    out["demographics"] = [
        [tok for tok in parse_multi_value(v) if tok in MAL_DEMOGRAPHICS]
        for v in df["Demographic"]
    ]
    out["studios"] = [
        parse_multi_value(v, preserve_studio_case=True) for v in df["Studios"]
    ]
    out["synopsis"] = pd.Series([clean_synopsis(v) for v in df["description"]], index=df.index, dtype="string")
    out["image_url"] = pd.Series([clean_image_url(v) for v in df["image"]], index=df.index, dtype="string")
    return out


def standardize_2026(df26_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize the raw 2026 Anime DataFrame into canonical columns."""
    df = df26_raw.drop_duplicates(subset=["mal_id"], keep="first").copy()
    out = pd.DataFrame(index=df.index)
    out["mal_id"] = pd.to_numeric(df["mal_id"], errors="coerce").astype("Int64")
    out["title"] = df["title_romaji"].astype("string").str.strip()
    eng = df["title_english"].astype("string").str.strip()
    out["title_english"] = eng.where(eng.notna() & (eng != ""), pd.NA)
    out["type"] = df["format"].map(normalize_anime_type).astype("string")

    ep_num = pd.to_numeric(df["episodes"], errors="coerce")
    out["episodes"] = ep_num.where(ep_num > 0).round().astype("Int64")

    yr_start = pd.to_numeric(df["start_year"], errors="coerce")
    yr_season = pd.to_numeric(df["season_year"], errors="coerce")
    out["year"] = yr_start.fillna(yr_season).round().astype("Int64")

    out["score"] = pd.to_numeric(df["score"], errors="coerce").astype("float64")
    sb_num = pd.to_numeric(df["scored_by"], errors="coerce")
    out["scored_by"] = sb_num.where(sb_num >= 0).round().astype("Int64")
    out["members"] = _parse_clean_int_series(df["members"], strip_commas=False)

    out["genres"] = [parse_multi_value(v) for v in df["genres"]]

    themes_list: list[list[str]] = []
    demos_list: list[list[str]] = []
    for raw_tags in df["tags"]:
        parsed_tags = parse_multi_value(raw_tags)
        th, dm = split_tags_and_demographics(parsed_tags)
        themes_list.append(th)
        demos_list.append(dm)
    out["themes"] = themes_list
    out["demographics"] = demos_list

    out["studios"] = [
        parse_multi_value(v, preserve_studio_case=True) for v in df["studios"]
    ]
    out["synopsis"] = pd.Series([clean_synopsis(v) for v in df["description"]], index=df.index, dtype="string")
    out["image_url"] = pd.Series([clean_image_url(v) for v in df["cover_image"]], index=df.index, dtype="string")
    return out


def _coalesce_record_pair(rec26: dict[str, object], rec25: dict[str, object]) -> dict[str, object]:
    """Merge an overlapping 2026 and 2025 record, prioritizing 2026 and backfilling from 2025."""
    merged: dict[str, object] = {}
    merged["mal_id"] = rec26["mal_id"] if pd.notna(rec26["mal_id"]) else rec25["mal_id"]

    for scalar_col in ("title", "title_english", "episodes", "year", "score", "scored_by", "members", "synopsis", "image_url"):
        val26 = rec26[scalar_col]
        val25 = rec25[scalar_col]
        merged[scalar_col] = val26 if pd.notna(val26) and val26 != "" else val25

    # Type: prioritize 2026 unless 2026 is "Unknown" and 2025 has a concrete format
    t26 = str(rec26["type"])
    t25 = str(rec25["type"])
    merged["type"] = t26 if t26 != "Unknown" else t25

    # Multi-value lists: prioritize 2026 when non-empty, backfill from 2025 when empty
    for list_col in ("genres", "themes", "demographics", "studios"):
        lst26 = rec26[list_col]
        lst25 = rec25[list_col]
        merged[list_col] = lst26 if lst26 else lst25

    return merged


def _exact_fallback_title_key(rec: dict[str, object]) -> tuple[str, str, object] | None:
    """Build a strict fallback join key `(casefolded_title, type, year)` that preserves sequel punctuation."""
    raw_title = rec.get("title")
    if raw_title is None or pd.isna(raw_title):
        return None
    norm_exact = re.sub(r"\s+", " ", str(raw_title).strip().casefold())
    if not norm_exact:
        return None
    rec_type = str(rec.get("type", "Unknown"))
    rec_year = int(rec["year"]) if pd.notna(rec.get("year")) else None
    return (norm_exact, rec_type, rec_year)


def build_master_dataset(
    csv_2025_path: Path = DEFAULT_CSV_2025,
    csv_2026_path: Path = DEFAULT_CSV_2026,
    output_parquet_path: Path | None = DEFAULT_OUTPUT_PARQUET,
    *,
    drop_noise_types: bool = True,
) -> tuple[pd.DataFrame, MergeReport]:
    """Build the unified anime master dataset from the 2025 and 2026 CSVs.

    Args:
        csv_2025_path: Path to `mal_anime.csv`.
        csv_2026_path: Path to `anime_dataset.csv`.
        output_parquet_path: Destination `.parquet` path (or None to skip disk write).
        drop_noise_types: Whether to drop pure promo/MV entries (`Music`, `PV`, `CM`).

    Returns:
        Tuple of `(master_dataframe, merge_report)`.
    """
    df25_raw = pd.read_csv(csv_2025_path, low_memory=False)
    df26_raw = pd.read_csv(csv_2026_path, low_memory=False)

    s25 = standardize_2025(df25_raw)
    s26 = standardize_2026(df26_raw)

    recs_25 = s25.to_dict("records")
    recs_26 = s26.to_dict("records")

    by_id_25: dict[int, dict[str, object]] = {}
    no_id_25: list[dict[str, object]] = []
    for r in recs_25:
        if pd.notna(r["mal_id"]):
            by_id_25[int(r["mal_id"])] = r
        else:
            no_id_25.append(r)

    by_id_26: dict[int, dict[str, object]] = {}
    no_id_26: list[dict[str, object]] = []
    for r in recs_26:
        if pd.notna(r["mal_id"]):
            by_id_26[int(r["mal_id"])] = r
        else:
            no_id_26.append(r)

    overlap_ids = sorted(set(by_id_26.keys()) & set(by_id_25.keys()))
    only_26_ids = sorted(set(by_id_26.keys()) - set(by_id_25.keys()))
    only_25_ids = sorted(set(by_id_25.keys()) - set(by_id_26.keys()))

    # Compute median `scored_by / members` ratio across the 4,942 overlapping rows
    ratios: list[float] = []
    for mid in overlap_ids:
        r26 = by_id_26[mid]
        r25 = by_id_25[mid]
        sb = r26["scored_by"]
        mem = r26["members"] if pd.notna(r26["members"]) else r25["members"]
        if pd.notna(sb) and pd.notna(mem) and int(mem) > 0:
            ratios.append(float(sb) / float(mem))
    median_ratio = float(np.median(ratios)) if ratios else 0.5

    merged_records: list[dict[str, object]] = []
    for mid in overlap_ids:
        rec = _coalesce_record_pair(by_id_26[mid], by_id_25[mid])
        rec["_source_group"] = "overlap"
        merged_records.append(rec)

    # Normalized-title fallback across unmatched 2026-only / no-ID rows and 2025-only / no-ID rows
    unmatched_25_pool = [by_id_25[mid] for mid in only_25_ids] + no_id_25
    fallback_index_25: dict[tuple[str, str, object], dict[str, object]] = {}
    for r25 in unmatched_25_pool:
        fkey = _exact_fallback_title_key(r25)
        if fkey is not None and fkey not in fallback_index_25:
            fallback_index_25[fkey] = r25

    matched_25_obj_ids: set[int] = set()
    title_fallback_matches = 0
    unmatched_26_pool = [by_id_26[mid] for mid in only_26_ids] + no_id_26

    for r26 in unmatched_26_pool:
        fkey = _exact_fallback_title_key(r26)
        if fkey is not None and fkey in fallback_index_25:
            r25_match = fallback_index_25.pop(fkey)
            matched_25_obj_ids.add(id(r25_match))
            rec = _coalesce_record_pair(r26, r25_match)
            rec["_source_group"] = "overlap_fallback"
            merged_records.append(rec)
            title_fallback_matches += 1
        else:
            rec = dict(r26)
            rec["_source_group"] = "only_2026"
            merged_records.append(rec)

    remaining_25_count = 0
    for r25 in unmatched_25_pool:
        if id(r25) not in matched_25_obj_ids:
            rec = dict(r25)
            rec["_source_group"] = "only_2025"
            merged_records.append(rec)
            remaining_25_count += 1

    master = pd.DataFrame(merged_records)

    # Assign missing synthetic negative IDs only if a no-ID fallback row ever appeared
    if master["mal_id"].isna().any():
        missing_idx = master.index[master["mal_id"].isna()]
        for offset, idx in enumerate(missing_idx, start=1):
            master.at[idx, "mal_id"] = -offset
    master["mal_id"] = master["mal_id"].astype("int64")

    # Optional noise format removal (`Music`, `PV`, `CM`)
    pre_filter_count = len(master)
    if drop_noise_types:
        master = master[~master["type"].isin(NOISE_TYPES)].copy()
    noise_removed = pre_filter_count - len(master)

    # Sort deterministically by mal_id
    master.sort_values("mal_id", inplace=True, kind="mergesort")
    master.reset_index(drop=True, inplace=True)

    # Enforce strict nullable scalar dtypes
    master["title"] = master["title"].astype("string")
    master["title_english"] = master["title_english"].astype("string")
    master["type"] = master["type"].astype("string")
    master["episodes"] = pd.to_numeric(master["episodes"], errors="coerce").astype("Int64")
    master["year"] = pd.to_numeric(master["year"], errors="coerce").astype("Int64")
    master["score"] = pd.to_numeric(master["score"], errors="coerce").astype("float64")
    master["scored_by"] = pd.to_numeric(master["scored_by"], errors="coerce").astype("Int64")
    master["members"] = pd.to_numeric(master["members"], errors="coerce").astype("Int64")
    master["synopsis"] = master["synopsis"].astype("string")
    master["image_url"] = master["image_url"].astype("string")

    # Addition 1: `effective_votes` (`Int64`) using median(scored_by / members) on 2025-only rows
    effective_votes = master["scored_by"].copy()
    fill_mask = (
        (master["_source_group"] == "only_2025")
        & master["scored_by"].isna()
        & master["members"].notna()
    )
    backfilled_votes_count = int(fill_mask.sum())
    if backfilled_votes_count > 0:
        estimated = (master.loc[fill_mask, "members"].astype("float64") * median_ratio).round()
        effective_votes.loc[fill_mask] = estimated.astype("Int64")
    master["effective_votes"] = effective_votes.astype("Int64")

    # Addition 2: `is_nsfw` (`bool`) — True if "Hentai" or "Erotica" in genres
    master["is_nsfw"] = pd.Series(
        [any(g in NSFW_GENRES for g in glist) for glist in master["genres"]],
        index=master.index,
        dtype="bool",
    )

    # Addition 3 & Step 2.5: `franchise_key` (`string`) including `R2` and `Cour \d+`
    master["franchise_key"] = master["title"].map(extract_franchise_key).astype("string")

    master = master[CANONICAL_COLUMNS].copy()

    if output_parquet_path is not None:
        save_master_parquet(master, output_parquet_path)

    report = MergeReport(
        rows_2025_raw=len(df25_raw),
        rows_2026_raw=len(df26_raw),
        overlap_mal_id=len(overlap_ids),
        overlap_title_fallback=title_fallback_matches,
        only_2025=remaining_25_count,
        only_2026=len(unmatched_26_pool) - title_fallback_matches,
        noise_removed=noise_removed,
        total_unique_anime=len(master),
        median_vote_to_member_ratio=median_ratio,
        backfilled_votes_count=backfilled_votes_count,
    )
    return master, report


def save_master_parquet(df: pd.DataFrame, output_path: Path) -> None:
    """Serialize the canonical master DataFrame to Parquet with native Arrow list<string> types."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrow_schema = pa.schema(
        [
            pa.field("mal_id", pa.int64(), nullable=False),
            pa.field("title", pa.string(), nullable=False),
            pa.field("title_english", pa.string(), nullable=True),
            pa.field("type", pa.string(), nullable=False),
            pa.field("episodes", pa.int64(), nullable=True),
            pa.field("year", pa.int64(), nullable=True),
            pa.field("score", pa.float64(), nullable=True),
            pa.field("scored_by", pa.int64(), nullable=True),
            pa.field("members", pa.int64(), nullable=True),
            pa.field("effective_votes", pa.int64(), nullable=True),
            pa.field("genres", pa.list_(pa.string()), nullable=False),
            pa.field("themes", pa.list_(pa.string()), nullable=False),
            pa.field("demographics", pa.list_(pa.string()), nullable=False),
            pa.field("studios", pa.list_(pa.string()), nullable=False),
            pa.field("synopsis", pa.string(), nullable=True),
            pa.field("image_url", pa.string(), nullable=True),
            pa.field("is_nsfw", pa.bool_(), nullable=False),
            pa.field("franchise_key", pa.string(), nullable=False),
        ]
    )
    table = pa.Table.from_pandas(df, schema=arrow_schema, preserve_index=False)
    pq.write_table(table, output_path, compression="snappy")


def print_verification_report(df: pd.DataFrame, report: MergeReport) -> None:
    """Print the Step 2 verification summary report covering merge stats, genres, and null rates."""
    total = len(df)
    print("=" * 88)
    print("UNIFIED MASTER DATASET SUMMARY REPORT (`data/anime_master.parquet`)")
    print("=" * 88)
    print(f"  Raw 2025 rows                         : {report.rows_2025_raw:,}")
    print(f"  Raw 2026 rows                         : {report.rows_2026_raw:,}")
    print(f"  Overlap resolved on `mal_id`          : {report.overlap_mal_id:,}")
    print(f"  Overlap resolved on title fallback    : {report.overlap_title_fallback:,}")
    print(f"  2025-only records retained            : {report.only_2025:,}")
    print(f"  2026-only records (pre-noise filter)  : {report.only_2026:,}")
    print(f"  Noise entries removed (Music/PV/CM)   : {report.noise_removed:,}")
    print(f"  FINAL UNIQUE ANIME COUNT              : {report.total_unique_anime:,}")
    print(f"  Median `scored_by / members` ratio    : {report.median_vote_to_member_ratio:.6f}")
    print(f"  2025-only `effective_votes` imputed   : {report.backfilled_votes_count:,}")
    print(f"  NSFW-flagged titles (`is_nsfw=True`)  : {int(df['is_nsfw'].sum()):,} ({df['is_nsfw'].mean() * 100:.2f}%)")
    print(f"  Unique `franchise_key` clusters       : {df['franchise_key'].nunique():,}")

    print("\n--- TYPE DISTRIBUTION ---")
    for fmt, cnt in df["type"].value_counts(dropna=False).items():
        print(f"  {str(fmt):<14}: {cnt:>6,} ({cnt / total * 100:5.2f}%)")

    print("\n--- NULL / EMPTY RATES ACROSS CANONICAL FIELDS ---")
    scalar_fields = [
        "title",
        "title_english",
        "type",
        "episodes",
        "year",
        "score",
        "scored_by",
        "members",
        "effective_votes",
        "synopsis",
        "image_url",
        "franchise_key",
    ]
    for col in scalar_fields:
        null_cnt = int(df[col].isna().sum())
        print(f"  {col:<18} null : {null_cnt:>6,} / {total:,} ({null_cnt / total * 100:5.2f}%)")

    for list_col in ("genres", "themes", "demographics", "studios"):
        empty_cnt = int(sum(1 for x in df[list_col] if len(x) == 0))
        print(f"  {list_col:<18} empty: {empty_cnt:>6,} / {total:,} ({empty_cnt / total * 100:5.2f}%)")

    print("\n--- GENRE DISTRIBUTION (ALL 21 GENRES PRESERVED) ---")
    genre_counts: dict[str, int] = {}
    for glist in df["genres"]:
        for g in glist:
            genre_counts[g] = genre_counts.get(g, 0) + 1
    for idx, (genre, cnt) in enumerate(sorted(genre_counts.items(), key=lambda kv: (-kv[1], kv[0])), start=1):
        print(f"  {idx:>2}. {genre:<16}: {cnt:>6,} ({cnt / total * 100:5.2f}%)")

    print("\n--- DEMOGRAPHIC DISTRIBUTION (ALL 5 DEMOGRAPHICS PRESERVED) ---")
    demo_counts: dict[str, int] = {}
    for dlist in df["demographics"]:
        for d in dlist:
            demo_counts[d] = demo_counts.get(d, 0) + 1
    for demo, cnt in sorted(demo_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  - {demo:<16}: {cnt:>6,} ({cnt / total * 100:5.2f}%)")

    print("\n--- SAMPLE FRANCHISE KEY CLUSTERS ---")
    sample_franchises = [
        "shingeki no kyojin",
        "code geass",
        "re zero kara hajimeru isekai seikatsu",
        "kaguya sama wa kokurasetai",
        "mushoku tensei",
        "mob psycho 100",
        "gintama",
    ]
    for fk in sample_franchises:
        sub = df[df["franchise_key"] == fk]
        sample_titles = sub["title"].head(4).tolist()
        print(f"  [{fk}] ({len(sub)} entries): {sample_titles}")


def main() -> None:
    """CLI entrypoint to build `data/anime_master.parquet` and print verification summary."""
    master_df, report = build_master_dataset()
    print_verification_report(master_df, report)


if __name__ == "__main__":
    main()
