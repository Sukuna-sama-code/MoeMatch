"""Export `{mal_id: title_native}` from `dataset_2026/anime_dataset.csv` into `artifacts/title_native.json`.

Eliminates any runtime dependency on the raw CSV files when deploying `server.py`
to Render or Docker containers.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_2026_PATH = PROJECT_ROOT / "dataset_2026" / "anime_dataset.csv"
OUT_JSON_PATH = PROJECT_ROOT / "artifacts" / "title_native.json"


def export_title_native(
    csv_path: Path = CSV_2026_PATH,
    out_path: Path = OUT_JSON_PATH,
) -> dict[str, str]:
    """Read `mal_id` and `title_native` from the 2026 CSV and save compact UTF-8 JSON."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Source CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, usecols=["mal_id", "title_native"])
    mapping: dict[str, str] = {}
    for mid, t_nat in zip(df["mal_id"], df["title_native"]):
        if pd.notna(mid) and pd.notna(t_nat):
            cleaned = str(t_nat).strip()
            if cleaned:
                mapping[str(int(mid))] = cleaned

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(mapping, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return mapping


def main() -> None:
    """CLI entrypoint to generate `artifacts/title_native.json`."""
    mapping = export_title_native()
    size_kb = OUT_JSON_PATH.stat().st_size / 1024.0
    print(f"Exported {len(mapping):,} Japanese native titles to {OUT_JSON_PATH} ({size_kb:.1f} KB).")


if __name__ == "__main__":
    main()
