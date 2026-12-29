"""Matched-pair banding comparison used by the feedback draft.

The older contrast compared unbanded mean CV MedAE on 24 pairs (6.768 s) with
the band [800, 1000) mean on 18 pairs (2.838 s). The feedback draft compares
the same 18 pairs: unbanded mean versus the band mean.

Also records the full-population men's 800→1500 line promoted by the feedback
draft, and the flat band formulas that draft omits.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BAND_CSV = PROJECT / "time_models" / "point_bands_time_models" / "best_time_models_by_point_band.csv"
FULL_REPORT = PROJECT / "time_models" / "cross_event_time_models_report.txt"
OUT = HERE / "matched_banding_comparison.txt"

KEYS = ("gender", "event_group", "from_event", "to_event")


def load_rows() -> list[dict]:
    with BAND_CSV.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pair_key(row: dict) -> tuple[str, str, str, str]:
    return tuple(row[key] for key in KEYS)  # type: ignore[return-value]


def main() -> None:
    if not BAND_CSV.exists():
        raise SystemExit(f"Missing {BAND_CSV}. Run the point-band analysis first.")
    rows = load_rows()
    width = [row for row in rows if row["band_width"] == "200"]
    unbanded = {pair_key(row): row for row in width if row["band"] == "all"}
    banded = {pair_key(row): row for row in width if row["band"] == "800-1000"}
    matched = sorted(set(unbanded) & set(banded))
    if len(matched) != 18:
        raise SystemExit(f"Expected 18 matched pairs, found {len(matched)}")

    unbanded_mean = sum(float(unbanded[key]["best_cv_median_abs"]) for key in matched) / len(matched)
    banded_mean = sum(float(banded[key]["best_cv_median_abs"]) for key in matched) / len(matched)
    unbanded_all = sum(float(row["best_cv_median_abs"]) for row in unbanded.values()) / len(unbanded)

    flat = []
    for key in (("Men", "Distance", "800m", "1500m"), ("Men", "Distance", "1500m", "800m")):
        row = banded.get(key)
        if row:
            flat.append(
                f"  {key[2]}→{key[3]}: {row['params_summary']}  "
                f"n={row['n_athlete_seasons']}  CV {float(row['best_cv_median_abs']):.3f}s"
            )

    full_line = ""
    if FULL_REPORT.exists():
        for line in FULL_REPORT.read_text(encoding="utf-8").splitlines():
            if "1500m = 27.594 + 1.856" in line:
                full_line = line.strip()
                break

    lines = [
        "MATCHED BANDING COMPARISON",
        "Width-200 bands. Band [800, 1000). Same 18 outdoor sprint and distance pairs.",
        "",
        f"Unbanded mean CV MedAE, all {len(unbanded)} pairs: {unbanded_all:.3f}s",
        f"Unbanded mean CV MedAE, matched 18 pairs: {unbanded_mean:.3f}s",
        f"Band [800, 1000) mean CV MedAE, matched 18 pairs: {banded_mean:.3f}s",
        "",
        "Feedback draft: matched unbanded 4.64s → band 2.84s.",
        "The older 6.768s → 2.838s contrast used 24 unbanded pairs and 18 band pairs.",
        "",
        "Full-population men's 800→1500 line retained by the feedback draft:",
        f"  {full_line or '1500m = 27.594 + 1.856 × 800m'}",
        "",
        "Men's band [800, 1000) 800↔1500 fits omitted from the feedback-draft band table:",
        *flat,
        "",
        "Matched pairs",
    ]
    for key in matched:
        lines.append(
            f"  {key[0]} {key[2]}→{key[3]}: "
            f"unbanded {float(unbanded[key]['best_cv_median_abs']):.3f}s, "
            f"band {float(banded[key]['best_cv_median_abs']):.3f}s"
        )
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
