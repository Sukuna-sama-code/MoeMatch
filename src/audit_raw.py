"""Step 1 Raw Data Audit for 2025 and 2026 Anime CSV datasets.

Prints exact column names, dtypes, row counts, null/placeholder percentages,
sample values for key recommendation fields, and overlap counts on `mal_id`
and normalized titles.
"""

from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_2025 = PROJECT_ROOT / "dataset_2025" / "mal_anime.csv"
DEFAULT_CSV_2026 = PROJECT_ROOT / "dataset_2026" / "anime_dataset.csv"

PLACEHOLDER_TOKENS = {"", "unknown", "none", "none found", "add some", "n/a", "?", "[]", "nan"}
BOILERPLATE_SYNOPSIS_RE = re.compile(
    r"no synopsis information has been added|no description available|add a synopsis\s*here",
    re.IGNORECASE,
)


def normalize_title_for_audit(value: object) -> str:
    """Normalize an anime title to lowercase alphanumeric words for overlap auditing."""
    if pd.isna(value):
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(value).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def summarize_dataframe_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column schema audit table with dtypes, null %, and placeholder counts."""
    total_rows = len(df)
    rows: list[dict[str, object]] = []
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        null_pct = (null_cnt / total_rows * 100.0) if total_rows else 0.0
        non_null_str = df[col].dropna().astype(str).str.strip()
        placeholder_cnt = int(non_null_str.str.lower().isin(PLACEHOLDER_TOKENS).sum())
        if col == "description":
            placeholder_cnt += int(non_null_str.str.contains(BOILERPLATE_SYNOPSIS_RE).sum())

        valid_samples = non_null_str[
            ~non_null_str.str.lower().isin(PLACEHOLDER_TOKENS)
            & ~non_null_str.str.contains(BOILERPLATE_SYNOPSIS_RE)
        ].head(2)
        sample_str = " | ".join(
            (val[:48] + "..." if len(val) > 48 else val) for val in valid_samples.tolist()
        )
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "nulls": null_cnt,
                "null_%": f"{null_pct:.2f}%",
                "placeholders": placeholder_cnt,
                "sample_values": sample_str,
            }
        )
    return pd.DataFrame(rows)


def print_field_samples_2025(df25: pd.DataFrame) -> None:
    """Print targeted field samples for the 2025 MAL dataset."""
    field_map = {
        "genres (Genres)": "Genres",
        "themes (Themes)": "Themes",
        "studios (Studios)": "Studios",
        "demographic (Demographic)": "Demographic",
        "synopsis (description)": "description",
        "score (Score)": "Score",
        "members (Members)": "Members",
        "episodes (Episodes)": "Episodes",
        "type (Type)": "Type",
        "year (Released_Year)": "Released_Year",
        "image_url (image)": "image",
    }
    print("\n[2025 Targeted Field Samples]")
    for label, col in field_map.items():
        vals = df25[col].dropna().astype(str).head(3).tolist()
        preview = [v[:70] + ("..." if len(v) > 70 else "") for v in vals]
        print(f"  - {label:<26}: {preview}")


def print_field_samples_2026(df26: pd.DataFrame) -> None:
    """Print targeted field samples for the 2026 Anime dataset."""
    field_map = {
        "genres (genres)": "genres",
        "themes/tags (tags)": "tags",
        "studios (studios)": "studios",
        "demographic (in tags)": "tags",
        "synopsis (description)": "description",
        "score (score)": "score",
        "votes (scored_by)": "scored_by",
        "members (members)": "members",
        "episodes (episodes)": "episodes",
        "type (format)": "format",
        "year (start_year)": "start_year",
        "image_url (cover_image)": "cover_image",
    }
    print("\n[2026 Targeted Field Samples]")
    for label, col in field_map.items():
        vals = df26[col].dropna().astype(str).head(3).tolist()
        preview = [v[:70] + ("..." if len(v) > 70 else "") for v in vals]
        print(f"  - {label:<26}: {preview}")


def run_audit(
    csv_2025_path: Path = DEFAULT_CSV_2025,
    csv_2026_path: Path = DEFAULT_CSV_2026,
) -> dict[str, int]:
    """Execute the full Step 1 Data Audit across both raw CSV files."""
    df25 = pd.read_csv(csv_2025_path, low_memory=False)
    df26 = pd.read_csv(csv_2026_path, low_memory=False)

    print("=" * 96)
    print(f"2025 DATASET: {csv_2025_path.name} | Rows: {len(df25):,} | Columns: {df25.shape[1]}")
    print("=" * 96)
    print(summarize_dataframe_schema(df25).to_string(index=False))
    print_field_samples_2025(df25)

    print("\n" + "=" * 96)
    print(f"2026 DATASET: {csv_2026_path.name} | Rows: {len(df26):,} | Columns: {df26.shape[1]}")
    print("=" * 96)
    print(summarize_dataframe_schema(df26).to_string(index=False))
    print_field_samples_2026(df26)

    ids_25 = set(df25["myanimelist_id"].dropna().astype(int))
    ids_26 = set(df26["mal_id"].dropna().astype(int))
    overlap_ids = ids_25 & ids_26
    only_25 = ids_25 - ids_26
    only_26 = ids_26 - ids_25

    df25_only_titles = set(
        df25[df25["myanimelist_id"].isin(only_25)]["title"].map(normalize_title_for_audit)
    ) - {""}
    df26_only = df26[df26["mal_id"].isin(only_26)]
    fallback_title_overlap = int(
        (
            df26_only["title_romaji"].map(normalize_title_for_audit).isin(df25_only_titles)
            | df26_only["title_english"].map(normalize_title_for_audit).isin(df25_only_titles)
        ).sum()
    )

    print("\n" + "=" * 96)
    print("OVERLAP SUMMARY")
    print("=" * 96)
    print(f"  2025 unique mal_id count                 : {len(ids_25):,}")
    print(f"  2026 unique mal_id count                 : {len(ids_26):,}")
    print(f"  Exact overlap on mal_id                  : {len(overlap_ids):,}")
    print(f"  2025-only mal_id count                   : {len(only_25):,}")
    print(f"  2026-only mal_id count                   : {len(only_26):,}")
    print(f"  Total union on mal_id                    : {len(ids_25 | ids_26):,}")
    print(f"  Non-ID-matched normalized-title overlaps : {fallback_title_overlap:,}")

    return {
        "rows_2025": len(df25),
        "rows_2026": len(df26),
        "overlap_mal_id": len(overlap_ids),
        "only_2025": len(only_25),
        "only_2026": len(only_26),
        "fallback_title_overlap": fallback_title_overlap,
    }


if __name__ == "__main__":
    run_audit()
