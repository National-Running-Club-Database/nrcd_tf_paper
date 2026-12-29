"""Redraw the appendix Copeland charts from pairwise best-event files.

An event beats another when more dual-event athletes have a higher WA best
in the first event. Copeland score is the number of other events beaten.

Outdoor distance charts use the archived individual-event pairwise files in
non_relays_findings/distance_events_counting. Those counts match the published
beat lists and use the older, uncorrected steeplechase WA scores. The distance
pairwise generator is no longer in that folder; the surviving individual-event
pairwise files are the source for those two charts.

Outdoor sprints use the individual-event pairwise files written by the sprint
pairwise scripts. Indoor charts use the individual-event pairwise files from
indoor_analysis/analyze_indoor_rq1a.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
FIG_DIR = ROOT / "figures"

PAIRING_RE = re.compile(r"^(.+?) vs\. (.+?) \((\d+) athletes (?:ran )?in both\):\s*$")
COUNTS_RE = re.compile(r"^(.+?) best event: (\d+)\s+vs\.\s+(.+?) best event: (\d+)\s*$")

LABELS = {
    "100m": "100",
    "200m": "200",
    "400m": "400",
    "60m": "60",
    "800m": "800",
    "1500m": "1500",
    "3000m": "3k",
    "5000m": "5k",
    "Mile": "Mile",
    "3000m Steeplechase": "Steeple",
}

CHARTS = [
    {
        "filename": "copeland_outdoor_distance_men.png",
        "title": "Outdoor distance — Men (2024–2026)",
        "path": PROJECT
        / "non_relays_findings"
        / "distance_events_counting"
        / "pairwise_best_event_counts_men_2024_2026.txt",
        "order": ["1500", "5k", "800", "Steeple"],
        "colors": {"1500": "#4CAF50", "5k": "#A65D2E", "800": "#2E75B6", "Steeple": "#D0D0D0"},
        "ymax": 4.2,
    },
    {
        "filename": "copeland_outdoor_distance_women.png",
        "title": "Outdoor distance — Women (2024–2026)",
        "path": PROJECT
        / "non_relays_findings"
        / "distance_events_counting"
        / "pairwise_best_event_counts_women_2024_2026.txt",
        "order": ["5k", "1500", "800", "Steeple"],
        "colors": {"5k": "#A65D2E", "1500": "#4CAF50", "800": "#2E75B6", "Steeple": "#D0D0D0"},
        "ymax": 4.2,
    },
    {
        "filename": "copeland_outdoor_sprints_men.png",
        "title": "Outdoor sprints — Men (2024–2026)",
        "path": PROJECT
        / "non_relays_findings"
        / "sprints_events_counting"
        / "pairwise_best_event_counts_men_2024_2026.txt",
        "order": ["100", "200", "400"],
        "colors": {"100": "#E31C23", "200": "#F28C28", "400": "#D9D9D9"},
        "ymax": 3.2,
    },
    {
        "filename": "copeland_outdoor_sprints_women.png",
        "title": "Outdoor sprints — Women (2024–2026)",
        "path": PROJECT
        / "non_relays_findings"
        / "sprints_events_counting"
        / "pairwise_best_event_counts_women_2024_2026.txt",
        "order": ["100", "400", "200"],
        "colors": {"100": "#E31C23", "400": "#9B59B6", "200": "#D9D9D9"},
        "ymax": 3.2,
    },
    {
        "filename": "copeland_indoor_distance_men.png",
        "title": "Indoor distance — Men (2024–2026)",
        "path": PROJECT
        / "indoor_analysis"
        / "rq1a_best_event"
        / "distance"
        / "pairwise_best_event_counts_men_2024_2026_individual.txt",
        "order": ["3k", "5k", "800", "Mile"],
        "colors": {"3k": "#A65D2E", "5k": "#2E8B57", "800": "#2E75B6", "Mile": "#6BBF59"},
        "ymax": 3.2,
    },
    {
        "filename": "copeland_indoor_distance_women.png",
        "title": "Indoor distance — Women (2024–2026)",
        "path": PROJECT
        / "indoor_analysis"
        / "rq1a_best_event"
        / "distance"
        / "pairwise_best_event_counts_women_2024_2026_individual.txt",
        "order": ["5k", "3k", "800", "Mile"],
        "colors": {"5k": "#2E8B57", "3k": "#A65D2E", "800": "#2E75B6", "Mile": "#D0D0D0"},
        "ymax": 4.2,
    },
    {
        "filename": "copeland_indoor_sprints_men.png",
        "title": "Indoor sprints — Men (2024–2026)",
        "path": PROJECT
        / "indoor_analysis"
        / "rq1a_best_event"
        / "sprints"
        / "pairwise_best_event_counts_men_2024_2026_individual.txt",
        "order": ["60", "200", "400"],
        "colors": {"60": "#E31C23", "200": "#F28C28", "400": "#D9D9D9"},
        "ymax": 3.2,
    },
    {
        "filename": "copeland_indoor_sprints_women.png",
        "title": "Indoor sprints — Women (2024–2026)",
        "path": PROJECT
        / "indoor_analysis"
        / "rq1a_best_event"
        / "sprints"
        / "pairwise_best_event_counts_women_2024_2026_individual.txt",
        "order": ["60", "400", "200"],
        "colors": {"60": "#E31C23", "400": "#9B59B6", "200": "#D9D9D9"},
        "ymax": 3.2,
    },
]


def short_name(event: str) -> str:
    return LABELS.get(event, event)


def parse_pairwise(path: Path) -> list[tuple[str, str, int, int]]:
    if not path.exists():
        raise FileNotFoundError(path)
    lines = path.read_text().splitlines()
    pairings: list[tuple[str, str, int, int]] = []
    i = 0
    while i < len(lines):
        match = PAIRING_RE.match(lines[i].strip())
        if not match:
            i += 1
            continue
        ev_a, ev_b = short_name(match.group(1)), short_name(match.group(2))
        i += 1
        if i >= len(lines):
            break
        counts = COUNTS_RE.match(lines[i].strip())
        if counts:
            pairings.append((ev_a, ev_b, int(counts.group(2)), int(counts.group(4))))
        i += 1
    return pairings


def copeland(events: list[str], pairings: list[tuple[str, str, int, int]]) -> tuple[dict[str, int], dict[str, list[str]]]:
    beats = {event: [] for event in events}
    for ev_a, ev_b, count_a, count_b in pairings:
        if ev_a not in beats or ev_b not in beats:
            continue
        if count_a > count_b:
            beats[ev_a].append(ev_b)
        elif count_b > count_a:
            beats[ev_b].append(ev_a)
    scores = {event: len(beats[event]) for event in events}
    return scores, beats


def sort_events(spec: dict, scores: dict[str, int]) -> list[str]:
    rank = {event: i for i, event in enumerate(spec["order"])}
    return sorted(spec["order"], key=lambda event: (-scores[event], rank[event]))


def beat_label(beats: list[str], order: list[str]) -> str:
    if not beats:
        return "—"
    rank = {event: i for i, event in enumerate(order)}
    return ", ".join(sorted(beats, key=lambda event: rank.get(event, 99)))


def draw_chart(spec: dict, scores: dict[str, int], beats: dict[str, list[str]]) -> None:
    events = sort_events(spec, scores)
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=160)
    xs = list(range(len(events)))
    heights = [scores[event] for event in events]
    colors = [spec["colors"][event] for event in events]
    bars = ax.bar(xs, heights, color=colors, edgecolor="black", linewidth=0.6, width=0.72)
    for bar, height in zip(bars, heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.08,
            str(height),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    labels = [f"{event}\n(beats: {beat_label(beats[event], spec['order'])})" for event in events]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Copeland score")
    ax.set_ylim(0, spec["ymax"])
    ax.set_title(spec["title"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = FIG_DIR / spec["filename"]
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out.relative_to(PROJECT)}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = [
        "APPENDIX COPELAND SCORES",
        "Seasons 2024–2026. Individual events only.",
        "Copeland score = number of other events beaten head-to-head on WA best-event identity.",
        "Outdoor distance uses the archived uncorrected steeplechase pairwise files.",
        "",
    ]
    for spec in CHARTS:
        pairings = parse_pairwise(spec["path"])
        events = list(spec["order"])
        scores, beats = copeland(events, pairings)
        draw_chart(spec, scores, beats)
        summary.append(spec["title"])
        for event in sort_events(spec, scores):
            summary.append(
                f"  {event}: Copeland {scores[event]} (beats {beat_label(beats[event], spec['order'])})"
            )
        summary.append("")
    summary_path = ROOT / "appendix_copeland_summary.txt"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    print(f"Wrote {summary_path.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
