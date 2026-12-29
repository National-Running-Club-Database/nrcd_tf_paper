"""Copeland score bar charts by World Athletics point band.

Recreates the paper's indoor and outdoor Copeland charts, separately for
athletes whose discipline-best WA falls in:
  350–550, 550–750, 750–950

Band rule (half-open, last band closed):
  [350, 550), [550, 750), [750, 950]

An athlete is placed in one band by the highest WA among that discipline's
events, using the athlete's best mark in each event across 2024–2026.
A head-to-head comparison uses only athletes in the band who have a best
mark in both events. Event A beats event B when more of those athletes have
a higher WA in A than in B. Copeland score = number of other events beaten.

Outdoor distance uses corrected steeplechase WA scores.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
SEASONS = ("2024", "2025", "2026")

BANDS = (
    ("350-550", 350, 550, False),
    ("550-750", 550, 750, False),
    ("750-950", 750, 950, True),
)

# Colors follow the published Copeland figures.
SPECS = [
    {
        "season": "outdoor",
        "discipline": "distance",
        "gender": "Men",
        "title": "Outdoor distance — Men",
        "events": ["1500", "5k", "800", "Steeple"],
        "event_ids": {11: "1500", 17: "5k", 9: "800", 20: "Steeple"},
        "paths": [
            PROJECT
            / "new_steeplechase_data"
            / "distance_relays_findings"
            / f"Relays_Distance_Men_Outdoor_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {
            "1500": "#4CAF50",
            "5k": "#A65D2E",
            "800": "#2E75B6",
            "Steeple": "#D0D0D0",
        },
        "order": ["1500", "5k", "800", "Steeple"],
        "ymax": 4.2,
    },
    {
        "season": "outdoor",
        "discipline": "distance",
        "gender": "Women",
        "title": "Outdoor distance — Women",
        "events": ["5k", "1500", "800", "Steeple"],
        "event_ids": {11: "1500", 17: "5k", 9: "800", 20: "Steeple"},
        "paths": [
            PROJECT
            / "new_steeplechase_data"
            / "distance_relays_findings"
            / f"Relays_Distance_Women_Outdoor_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {
            "5k": "#4CAF50",
            "1500": "#A65D2E",
            "800": "#2E75B6",
            "Steeple": "#D0D0D0",
        },
        "order": ["5k", "1500", "800", "Steeple"],
        "ymax": 4.2,
    },
    {
        "season": "outdoor",
        "discipline": "sprints",
        "gender": "Men",
        "title": "Outdoor sprints — Men",
        "events": ["100", "200", "400"],
        "event_ids": {3: "100", 4: "200", 6: "400"},
        "paths": [
            PROJECT
            / "non_relays_findings"
            / "sprints_events_counting"
            / f"Sprinters_Men_Outdoor_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {"100": "#E31C23", "200": "#F28C28", "400": "#D9D9D9"},
        "order": ["100", "200", "400"],
        "ymax": 3.2,
    },
    {
        "season": "outdoor",
        "discipline": "sprints",
        "gender": "Women",
        "title": "Outdoor sprints — Women",
        "events": ["100", "400", "200"],
        "event_ids": {3: "100", 4: "200", 6: "400"},
        "paths": [
            PROJECT
            / "non_relays_findings"
            / "sprints_events_counting"
            / f"Sprinters_Women_Outdoor_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {"100": "#E31C23", "400": "#9B59B6", "200": "#D9D9D9"},
        "order": ["100", "400", "200"],
        "ymax": 3.2,
    },
    {
        "season": "indoor",
        "discipline": "distance",
        "gender": "Men",
        "title": "Indoor distance — Men",
        "events": ["3k", "5k", "800", "Mile"],
        "event_ids": {14: "3k", 17: "5k", 9: "800", 13: "Mile"},
        "paths": [
            PROJECT
            / "indoor_analysis"
            / "indoor_distance"
            / f"Indoor_Relays_Distance_Men_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {
            "3k": "#A65D2E",
            "5k": "#2E8B57",
            "800": "#2E75B6",
            "Mile": "#6BBF59",
        },
        "order": ["3k", "5k", "800", "Mile"],
        "ymax": 3.2,
    },
    {
        "season": "indoor",
        "discipline": "distance",
        "gender": "Women",
        "title": "Indoor distance — Women",
        "events": ["5k", "3k", "800", "Mile"],
        "event_ids": {14: "3k", 17: "5k", 9: "800", 13: "Mile"},
        "paths": [
            PROJECT
            / "indoor_analysis"
            / "indoor_distance"
            / f"Indoor_Relays_Distance_Women_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {
            "5k": "#2E8B57",
            "3k": "#A65D2E",
            "800": "#2E75B6",
            "Mile": "#D0D0D0",
        },
        "order": ["5k", "3k", "800", "Mile"],
        "ymax": 4.2,
    },
    {
        "season": "indoor",
        "discipline": "sprints",
        "gender": "Men",
        "title": "Indoor sprints — Men",
        "events": ["60", "200", "400"],
        "event_ids": {2: "60", 4: "200", 6: "400"},
        "paths": [
            PROJECT
            / "indoor_analysis"
            / "indoor_sprints"
            / f"Indoor_Relays_Sprints_Men_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {"60": "#E31C23", "200": "#F28C28", "400": "#D9D9D9"},
        "order": ["60", "200", "400"],
        "ymax": 3.2,
    },
    {
        "season": "indoor",
        "discipline": "sprints",
        "gender": "Women",
        "title": "Indoor sprints — Women",
        "events": ["60", "400", "200"],
        "event_ids": {2: "60", 4: "200", 6: "400"},
        "paths": [
            PROJECT
            / "indoor_analysis"
            / "indoor_sprints"
            / f"Indoor_Relays_Sprints_Women_{year}_Data.csv"
            for year in SEASONS
        ],
        "colors": {"60": "#E31C23", "400": "#9B59B6", "200": "#D9D9D9"},
        "order": ["60", "400", "200"],
        "ymax": 3.2,
    },
]


def points_col(gender: str) -> str:
    return (
        "World_Athletics_Points_Men"
        if gender == "Men"
        else "World_Athletics_Points_Women"
    )


def in_band(score: float, lo: int, hi: int, closed_hi: bool) -> bool:
    if score < lo:
        return False
    return score <= hi if closed_hi else score < hi


def load_athlete_bests(spec: dict) -> dict[str, dict[str, float]]:
    col = points_col(spec["gender"])
    best: dict[str, dict[str, float]] = defaultdict(dict)
    for path in spec["paths"]:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                try:
                    eid = int(float(row["running_event_id"]))
                except (TypeError, ValueError):
                    continue
                if eid not in spec["event_ids"]:
                    continue
                try:
                    pts = float(row.get(col) or "")
                except (TypeError, ValueError):
                    continue
                if pts != pts or pts <= 0:
                    continue
                aid = (row.get("athlete_id") or "").strip()
                if not aid or aid.lower() == "nan":
                    continue
                event = spec["event_ids"][eid]
                prev = best[aid].get(event)
                if prev is None or pts > prev:
                    best[aid][event] = pts
    return dict(best)


def filter_band(
    bests: dict[str, dict[str, float]], lo: int, hi: int, closed_hi: bool
) -> dict[str, dict[str, float]]:
    kept = {}
    for aid, marks in bests.items():
        if not marks:
            continue
        if in_band(max(marks.values()), lo, hi, closed_hi):
            kept[aid] = marks
    return kept


def pairwise(bests: dict[str, dict[str, float]], events: list[str]) -> list[dict]:
    rows = []
    for i, a in enumerate(events):
        for b in events[i + 1 :]:
            wins_a = wins_b = ties = 0
            for marks in bests.values():
                if a not in marks or b not in marks:
                    continue
                if marks[a] > marks[b]:
                    wins_a += 1
                elif marks[b] > marks[a]:
                    wins_b += 1
                else:
                    ties += 1
            if wins_a > wins_b:
                winner = a
            elif wins_b > wins_a:
                winner = b
            else:
                winner = ""
            rows.append(
                {
                    "event_a": a,
                    "event_b": b,
                    "wins_a": wins_a,
                    "wins_b": wins_b,
                    "ties": ties,
                    "n_both": wins_a + wins_b + ties,
                    "winner": winner,
                }
            )
    return rows


def copeland(events: list[str], pairs: list[dict]) -> tuple[dict[str, int], dict[str, list[str]]]:
    beats = {event: [] for event in events}
    for row in pairs:
        if row["winner"] == row["event_a"]:
            beats[row["event_a"]].append(row["event_b"])
        elif row["winner"] == row["event_b"]:
            beats[row["event_b"]].append(row["event_a"])
    scores = {event: len(beats[event]) for event in events}
    return scores, beats


def sort_events(spec: dict, scores: dict[str, int]) -> list[str]:
    rank = {event: i for i, event in enumerate(spec["order"])}
    return sorted(spec["events"], key=lambda event: (-scores[event], rank[event]))


def beat_label(beats: list[str], order: list[str]) -> str:
    if not beats:
        return "—"
    rank = {event: i for i, event in enumerate(order)}
    return ", ".join(sorted(beats, key=lambda event: rank.get(event, 99)))


def draw_panel(
    ax,
    spec: dict,
    scores: dict[str, int],
    beats: dict[str, list[str]],
    band_label: str,
    n_athletes: int,
    *,
    compact: bool = False,
) -> None:
    events = sort_events(spec, scores)
    xs = list(range(len(events)))
    heights = [scores[event] for event in events]
    colors = [spec["colors"][event] for event in events]
    bars = ax.bar(xs, heights, color=colors, edgecolor="black", linewidth=0.6, width=0.72)
    label_size = 8 if compact else 9
    score_size = 10 if compact else 11
    for bar, event, height in zip(bars, events, heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.08,
            str(height),
            ha="center",
            va="bottom",
            fontsize=score_size,
            fontweight="bold",
        )
    labels = []
    for event in events:
        beaten = beat_label(beats[event], spec["order"])
        if compact and len(beats[event]) >= 3:
            labels.append(f"{event}\n(beats:\n{beaten})")
        else:
            labels.append(f"{event}\n(beats: {beaten})")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=label_size)
    ax.set_ylabel("Copeland score", fontsize=9 if compact else 10)
    ax.set_ylim(0, spec["ymax"])
    ax.set_title(
        f"{spec['title']} (2024–2026)\nWA {band_label}  ·  n={n_athletes}",
        fontsize=10 if compact else 11,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8 if compact else 9)
    ax.margins(x=0.08)


def save_single(path: Path, spec: dict, scores, beats, band_label: str, n_athletes: int) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=160)
    draw_panel(ax, spec, scores, beats, band_label, n_athletes)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    pair_rows = []
    score_rows = []
    summary = [
        "COPELAND SCORES BY WA POINT BAND",
        "Seasons: 2024–2026, pooled athlete bests.",
        "Band membership: highest WA among the discipline events on the chart.",
        "Bands: [350, 550), [550, 750), [750, 950].",
        "Outdoor distance uses corrected steeplechase WA scores.",
        "A beats B when more dual-event athletes in the band have higher WA in A.",
        "",
    ]

    for band_label, lo, hi, closed_hi in BANDS:
        band_dir = ROOT / f"band_{band_label}"
        band_dir.mkdir(parents=True, exist_ok=True)
        summary.append(f"## Band {band_label}")

        season_specs = {"outdoor": [], "indoor": []}
        for spec in SPECS:
            bests = filter_band(load_athlete_bests(spec), lo, hi, closed_hi)
            pairs = pairwise(bests, spec["events"])
            scores, beats = copeland(spec["events"], pairs)
            n_athletes = len(bests)
            season_specs[spec["season"]].append((spec, scores, beats, n_athletes))

            fname = f"copeland_{spec['season']}_{spec['discipline']}_{spec['gender'].lower()}.png"
            save_single(band_dir / fname, spec, scores, beats, band_label, n_athletes)

            summary.append(
                f"  {spec['title']}: n={n_athletes} athletes in band"
            )
            for event in sort_events(spec, scores):
                summary.append(
                    f"    {event}: Copeland {scores[event]} "
                    f"(beats {beat_label(beats[event], spec['order'])})"
                )
                score_rows.append(
                    {
                        "band": band_label,
                        "season": spec["season"],
                        "discipline": spec["discipline"],
                        "gender": spec["gender"],
                        "event": event,
                        "copeland": scores[event],
                        "beats": beat_label(beats[event], spec["order"]),
                        "n_athletes_in_band": n_athletes,
                    }
                )
            for row in pairs:
                pair_rows.append(
                    {
                        "band": band_label,
                        "season": spec["season"],
                        "discipline": spec["discipline"],
                        "gender": spec["gender"],
                        **row,
                        "n_athletes_in_band": n_athletes,
                    }
                )
                flag = "" if row["n_both"] >= 10 else "  [low n]"
                summary.append(
                    f"    {row['event_a']} vs {row['event_b']}: "
                    f"{row['wins_a']}-{row['wins_b']} (ties {row['ties']}, "
                    f"n={row['n_both']}){flag}"
                )
            summary.append("")

        for season, panels in season_specs.items():
            fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=150)
            for ax, (spec, scores, beats, n_athletes) in zip(axes.ravel(), panels):
                draw_panel(
                    ax, spec, scores, beats, band_label, n_athletes, compact=True
                )
            fig.suptitle(
                f"{season.capitalize()} Copeland scores — WA {band_label}",
                fontsize=14,
                y=0.995,
            )
            fig.tight_layout(h_pad=2.4, w_pad=2.2)
            fig.savefig(
                band_dir / f"copeland_{season}_band_{band_label}.png",
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(fig)

    pair_path = ROOT / "copeland_pairwise_by_band.csv"
    with pair_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)

    score_path = ROOT / "copeland_scores_by_band.csv"
    with score_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)

    (ROOT / "copeland_by_band_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print(f"Wrote charts under {ROOT}")
    print(f"Wrote {pair_path.name}, {score_path.name}, copeland_by_band_summary.txt")


if __name__ == "__main__":
    main()
