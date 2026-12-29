"""Order-statistic checks for the race-volume association.

The published outcome is season-max WA minus first-date WA. More results raise
that maximum even when marks are exchangeable, so this script recomputes the
feedback-draft checks on the same within-athlete panel:

- shuffle result order and refit the season-max slope
- last-result WA minus first-date WA
- same-event jump minus the shuffled expectation, relays excluded

Panel: athlete-season-event-group rows with at least two results, restricted to
athlete×event-group units observed in at least two seasons. Fixed effects match
the published model: athlete×event-group, first-date WA, and season.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "number_of_events_question"))
sys.path.insert(0, str(PROJECT / "causal_analysis"))
sys.path.insert(0, str(PROJECT))

from analyze_point_jump_by_competition_count import (  # noqa: E402
    EVENT_GROUPS,
    STANDARD_RELAY_IDS,
    event_allowed_in_group,
    load_combined_dataset,
)
from analyze_causal_competition_volume import fe_regression, panel_unit_id  # noqa: E402

OUT = HERE / "volume_order_statistic_checks.txt"
SHUFFLE_DRAWS = 20
EXCESS_DRAWS = 100
BOOTSTRAP_DRAWS = 500
SEED = 42


def panel(rows: list[dict]) -> list[dict]:
    units: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        units[panel_unit_id(row)].append(row)
    keep = {unit for unit, items in units.items() if len(items) >= 2}
    return [row for row in rows if panel_unit_id(row) in keep]


def grouped_rows(results, *, same_event: bool, include_relays: bool) -> list[dict]:
    grouped: dict[tuple, list] = defaultdict(list)
    for result in results:
        if not include_relays and result.running_event_id in STANDARD_RELAY_IDS:
            continue
        if same_event:
            key = (result.athlete_id, result.gender, result.season, result.event_name)
            grouped[key].append(result)
            continue
        for group in EVENT_GROUPS:
            if event_allowed_in_group(result.running_event_id, group, result.gender):
                key = (result.athlete_id, result.gender, result.season, group)
                grouped[key].append(result)

    rows = []
    for (athlete_id, gender, season, label), items in grouped.items():
        unique = {item.result_id: item for item in items}
        ordered = sorted(unique.values(), key=lambda r: (r.start_date, r.meet_id, r.result_id))
        if len(ordered) < 2:
            continue
        first_date = ordered[0].start_date
        first_wa = max(item.wa_points for item in ordered if item.start_date == first_date)
        max_wa = max(item.wa_points for item in ordered)
        rows.append(
            {
                "athlete_id": athlete_id,
                "gender": gender,
                "season": season,
                "event_group": label,
                "result_count": len(ordered),
                "first_wa": first_wa,
                "point_jump": max_wa - first_wa,
                "last_minus_first": ordered[-1].wa_points - first_wa,
                "marks": [item.wa_points for item in ordered],
                "dates": [item.start_date for item in ordered],
            }
        )
    return rows


def fit(rows: list[dict]) -> float:
    result = fe_regression(rows, include_first_wa=True, include_season_fe=True)
    return float(result["beta"][1])


def bootstrap(rows: list[dict], rng: np.random.Generator) -> tuple[float, float, float]:
    units: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        units[panel_unit_id(row)].append(row)
    keys = list(units)
    betas = []
    for _ in range(BOOTSTRAP_DRAWS):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        sample = [row for key in sampled for row in units[key]]
        betas.append(fit(sample))
    arr = np.asarray(betas)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def shuffled_first_date(marks: list[float], dates: list[str], rng: np.random.Generator) -> tuple[float, float]:
    """Return (first-date WA, season-max jump) after shuffling marks across dates."""
    shuffled = list(marks)
    rng.shuffle(shuffled)
    first_date = dates[0]
    first_wa = max(mark for mark, date in zip(shuffled, dates) if date == first_date)
    return first_wa, max(shuffled) - first_wa


def main() -> None:
    print("Loading outdoor results...")
    _, results = load_combined_dataset()
    group_rows = grouped_rows(results, same_event=False, include_relays=True)
    group_panel = panel(group_rows)
    published = fit(group_panel)

    rng = np.random.default_rng(SEED)
    shuffle_betas = []
    for _ in range(SHUFFLE_DRAWS):
        shuffled_rows = []
        for row in group_panel:
            first_wa, jump = shuffled_first_date(row["marks"], row["dates"], rng)
            shuffled_rows.append({**row, "first_wa": first_wa, "point_jump": jump})
        shuffle_betas.append(fit(shuffled_rows))
    shuffle_beta = float(np.mean(shuffle_betas))

    last_rows = [{**row, "point_jump": row["last_minus_first"]} for row in group_panel]
    last_beta = fit(last_rows)
    last_mean, last_lo, last_hi = bootstrap(last_rows, np.random.default_rng(SEED))

    event_rows = panel(grouped_rows(results, same_event=True, include_relays=False))
    excess_rows = []
    for row in event_rows:
        expectations = [
            shuffled_first_date(row["marks"], row["dates"], rng)[1] for _ in range(EXCESS_DRAWS)
        ]
        excess_rows.append({**row, "point_jump": row["point_jump"] - float(np.mean(expectations))})
    excess_beta = fit(excess_rows)
    excess_mean, excess_lo, excess_hi = bootstrap(excess_rows, np.random.default_rng(SEED + 1))

    multi = [row for row in group_rows if row["result_count"] >= 2]
    mean_n2 = float(np.mean([row["point_jump"] for row in multi if row["result_count"] == 2]))
    mean_n5 = float(np.mean([row["point_jump"] for row in multi if row["result_count"] == 5]))
    athletes = len({row["athlete_id"] for row in group_panel})

    lines = [
        "RACE-VOLUME ORDER-STATISTIC CHECKS",
        "Outcome family: outdoor 2024–2026, relay-inclusive event groups unless noted.",
        "Panel: ≥2 results and ≥2 seasons per athlete×event-group.",
        "Model: athlete×event-group FE, first-date WA, season FE.",
        f"Bootstrap: {BOOTSTRAP_DRAWS} cluster draws.",
        "",
        f"Published season-max FE slope: {published:.3f} WA per result",
        f"Panel rows: {len(group_panel)}; units: {len({panel_unit_id(r) for r in group_panel})}; athletes: {athletes}",
        f"Shuffle result order, mean FE slope over {SHUFFLE_DRAWS} shuffles: {shuffle_beta:.3f}",
        f"Last result − first-date WA: {last_beta:.3f}  bootstrap mean {last_mean:.3f} [{last_lo:.3f}, {last_hi:.3f}]",
        (
            "Same-event jump − shuffled expectation, relays excluded: "
            f"{excess_beta:.3f}  bootstrap mean {excess_mean:.3f} [{excess_lo:.3f}, {excess_hi:.3f}]"
        ),
        f"Same-event panel rows: {len(event_rows)}",
        f"Mean season-max jump at 2 results: {mean_n2:.1f}",
        f"Mean season-max jump at 5 results: {mean_n5:.1f}",
        "",
        "Feedback draft reference values: shuffle ≈ +10.1; last−first +1.67 [−3.0, +6.3];",
        "same-event excess +6.3 [1.8, 10.8]; mean jump ≈ 22 at n=2 and ≈ 63 at n=5.",
        "Those draft figures were one-off recalculations. This script is the replication source.",
        "",
    ]
    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
