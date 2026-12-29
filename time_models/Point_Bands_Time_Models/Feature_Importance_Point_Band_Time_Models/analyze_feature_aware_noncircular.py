"""Feature-aware point-band models with non-circular multi-event eligibility.

Addresses circular-prediction feedback: multi-event WA routing features may
only be used when the athlete has competed in ≥2 events of the event group in
a season that does not require the prediction target mark.

Eligibility (outdoor A→B predictions, paper setting):
  1. Prefer indoor multi-event (≥2 events in group): features from indoor marks.
     Indoor WA(to) is allowed because it is not the outdoor target mark.
  2. Else outdoor multi-event with the target excluded: need ≥2 outdoor events
     after dropping to_event (typically ≥3 outdoor events including to).
     Features never use outdoor WA(to).
  3. Otherwise: pooled formula only (no multi-event routing).

Also fixes CV fit_best so binned_ratio / knn_median are usable.

Outputs written under this folder.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = Path(__file__).resolve().parent
TIME_MODELS_ROOT = PROJECT_ROOT / "time_models"
MODEL_SEARCH_ROOT = TIME_MODELS_ROOT / "model_search"
SPEC_ROOT = TIME_MODELS_ROOT / "specialized_time_models"
INDOOR_ROOT = PROJECT_ROOT / "indoor_analysis"
RELAYS_ROOT = PROJECT_ROOT / "relays_findings"

sys.path.insert(0, str(RELAYS_ROOT))
sys.path.insert(0, str(TIME_MODELS_ROOT))
sys.path.insert(0, str(MODEL_SEARCH_ROOT))
sys.path.insert(0, str(SPEC_ROOT))

from relay_rq1_data import (  # noqa: E402
    STANDARD_RELAY_IDS,
    is_in_season,
    parse_performance,
    points_col,
    season_rows,
)
from compare_time_model_candidates import (  # noqa: E402
    CV_FOLDS,
    CV_SEED,
    evaluate_pair,
    fit_binned_ratio,
    fit_knn,
    fit_linear,
    fit_log_linear,
    fit_median_ratio,
    fit_quadratic,
    fit_ratio_linear,
    fit_robust_trimmed,
    format_params,
    metrics,
    pred_binned_ratio,
    pred_knn,
    pred_linear,
    pred_log_linear,
    pred_median_ratio,
    pred_quadratic,
    pred_ratio_linear,
)
from analyze_specialization_time_models import specialization_label  # noqa: E402

MIN_COHORT_N = 12
MIN_REPORT_N = 20
SPREAD_THRESHOLD = 50.0
EPS = 0.01
STEEPLE_ID = 20

TARGET_BANDS = ((750, 950), (800, 1000), (850, 1050))

OUTDOOR_GROUPS = {
    "Sprints": ("sprinters_relays_findings", "Sprinters", {"100m": 3, "200m": 4, "400m": 6}),
    "Distance": ("distance_relays_findings", "Distance", {"800m": 9, "1500m": 11, "5000m": 17}),
}
OUTDOOR_ORDER = {
    "Sprints": ["100m", "200m", "400m"],
    "Distance": ["800m", "1500m", "5000m"],
}
# Indoor events that can supply multi-event features for the outdoor groups.
INDOOR_GROUPS = {
    "Sprints": ("indoor_sprints", "Sprints", {"60m": 2, "200m": 4, "400m": 6}),
    "Distance": ("indoor_distance", "Distance", {"800m": 9, "Mile": 13, "3000m": 14, "5000m": 17}),
}

COMBO_STRATEGIES = (
    "pooled",
    "bal_spec",
    "best_event",
    "best_is_from",
    "pair_wa_gap_50",
    "from_stronger_wa",
    "bal_x_best_event",
)

FIT_PRED: dict[str, tuple[Callable | None, Callable | None]] = {
    "linear_ols": (fit_linear, pred_linear),
    "robust_trimmed_linear": (fit_robust_trimmed, pred_linear),
    "median_ratio": (fit_median_ratio, pred_median_ratio),
    "log_linear": (fit_log_linear, pred_log_linear),
    "ratio_linear": (fit_ratio_linear, pred_ratio_linear),
    "quadratic": (fit_quadratic, pred_quadratic),
    "binned_ratio": (fit_binned_ratio, pred_binned_ratio),
    "knn_median": (fit_knn, pred_knn),
}


@dataclass
class SeasonMarks:
    """Best mark per event for one athlete-season (one season type)."""

    key: str  # aid|year
    gender: str
    event_group: str
    season_type: str  # outdoor | indoor
    event_times: dict[str, float] = field(default_factory=dict)
    event_wa: dict[str, float] = field(default_factory=dict)
    result_was: list[float] = field(default_factory=list)

    @property
    def n_events(self) -> int:
        return len(self.event_times)


def in_band(result_was: list[float], lo: int, hi: int) -> bool:
    return any(lo <= w < hi for w in result_was)


def load_outdoor_marks(
    folder: str, prefix: str, gender: str, event_name_to_id: dict[str, int]
) -> dict[str, SeasonMarks]:
    id_to_name = {eid: name for name, eid in event_name_to_id.items()}
    allowed = set(event_name_to_id.values())
    pcol = points_col(gender)
    season_results: dict[str, dict[str, tuple[str, float, float]]] = defaultdict(dict)

    for year in ("2024", "2025", "2026"):
        for row in season_rows(folder, prefix, gender, year):
            date_str = (row.get("start_date") or "").strip()
            if date_str and not is_in_season(date_str):
                continue
            try:
                event_id = int(row["running_event_id"])
            except (TypeError, ValueError):
                continue
            if event_id in STANDARD_RELAY_IDS or event_id == STEEPLE_ID:
                continue
            if event_id not in allowed:
                continue
            wa = float(row.get(pcol) or 0)
            if wa <= 0:
                continue
            aid = (row.get("athlete_id") or "").strip()
            if not aid:
                continue
            t = parse_performance(row["result_time"], event_id)
            if math.isinf(t) or t <= 0:
                continue
            result_id = (row.get("result_id") or "").strip()
            if not result_id:
                continue
            key = f"{aid}|{year}"
            season_results[key][result_id] = (id_to_name[event_id], t, wa)

    out: dict[str, SeasonMarks] = {}
    for key, results in season_results.items():
        sm = SeasonMarks(key=key, gender=gender, event_group="", season_type="outdoor")
        for event_name, t, wa in results.values():
            sm.result_was.append(wa)
            if event_name not in sm.event_times or t < sm.event_times[event_name]:
                sm.event_times[event_name] = t
                sm.event_wa[event_name] = wa
        if sm.event_times:
            out[key] = sm
    return out


def indoor_csv(folder: str, group: str, gender: str, year: str) -> Path:
    return INDOOR_ROOT / folder / f"Indoor_Relays_{group}_{gender}_{year}_Data.csv"


def load_indoor_marks(
    folder: str, group: str, gender: str, event_name_to_id: dict[str, int]
) -> dict[str, SeasonMarks]:
    id_to_name = {eid: name for name, eid in event_name_to_id.items()}
    allowed = set(event_name_to_id.values())
    pcol = points_col(gender)
    season_results: dict[str, dict[str, tuple[str, float, float]]] = defaultdict(dict)

    for year in ("2024", "2025", "2026"):
        path = indoor_csv(folder, group, gender, year)
        if not path.exists():
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if str(row.get("approved", "")).lower() != "true":
                continue
            if str(row.get("is_hidden", "")).lower() == "true":
                continue
            try:
                event_id = int(float(row["running_event_id"]))
            except (TypeError, ValueError, KeyError):
                continue
            if event_id in STANDARD_RELAY_IDS or event_id not in allowed:
                continue
            wa = float(row.get(pcol) or 0)
            if wa <= 0:
                continue
            aid = (row.get("athlete_id") or "").strip()
            if not aid:
                continue
            try:
                t = parse_performance(row["result_time"], event_id)
            except Exception:
                continue
            if math.isinf(t) or t <= 0:
                continue
            result_id = (row.get("result_id") or "").strip()
            if not result_id:
                continue
            key = f"{aid}|{year}"
            season_results[key][result_id] = (id_to_name[event_id], t, wa)

    out: dict[str, SeasonMarks] = {}
    for key, results in season_results.items():
        sm = SeasonMarks(key=key, gender=gender, event_group="", season_type="indoor")
        for event_name, t, wa in results.values():
            sm.result_was.append(wa)
            if event_name not in sm.event_times or t < sm.event_times[event_name]:
                sm.event_times[event_name] = t
                sm.event_wa[event_name] = wa
        if sm.event_times:
            out[key] = sm
    return out


def fit_best(pairs: list[tuple[float, float]]):
    if len(pairs) < MIN_COHORT_N:
        return None
    winner = min(evaluate_pair(pairs), key=lambda r: r.cv_median_abs)
    fit_fn, pred_fn = FIT_PRED.get(winner.name, (fit_linear, pred_linear))
    if fit_fn is None or pred_fn is None:
        return None
    return winner.name, fit_fn(pairs), pred_fn


def predict_with(fit, x: float, fallback) -> float:
    if fit is None:
        return fallback(x)
    _, params, pred_fn = fit
    return pred_fn(x, params)


@dataclass
class FeatureLabels:
    bal_spec: str
    best_event: str
    best_is_from: str
    pair_wa_gap_50: str | None  # None → force pooled for this strategy
    from_stronger_wa: str | None
    feature_source: str  # indoor | outdoor_excl_target
    n_feature_events: int


def resolve_feature_labels(
    outdoor: SeasonMarks,
    indoor: SeasonMarks | None,
    from_ev: str,
    to_ev: str,
) -> FeatureLabels | None:
    """Return routing labels, or None if athlete is not multi-event eligible."""

    # Priority 1: indoor multi-event in the group
    if indoor is not None and indoor.n_events >= 2:
        wa = indoor.event_wa
        spread = max(wa.values()) - min(wa.values())
        best = max(wa, key=lambda e: wa[e])
        # pair / from_stronger only if both endpoints exist indoors (non-circular)
        if from_ev in wa and to_ev in wa:
            gap = abs(wa[from_ev] - wa[to_ev])
            pair = "pair_gap_ge50" if gap >= 50 else "pair_gap_lt50"
            stronger = (
                "from_stronger_wa" if wa[from_ev] >= wa[to_ev] else "from_weaker_wa"
            )
        else:
            pair = None
            stronger = None
        return FeatureLabels(
            bal_spec=specialization_label(spread, SPREAD_THRESHOLD),
            best_event=f"best_{best}",
            best_is_from="best_is_from" if best == from_ev else "best_not_from",
            pair_wa_gap_50=pair,
            from_stronger_wa=stronger,
            feature_source="indoor",
            n_feature_events=indoor.n_events,
        )

    # Priority 2: outdoor multi-event AFTER excluding the target (non-circular)
    wa_all = outdoor.event_wa
    wa = {e: v for e, v in wa_all.items() if e != to_ev}
    if len(wa) >= 2 and from_ev in wa_all:
        # from_ev may be the only link to the prediction; keep it in the feature set
        if from_ev not in wa and from_ev in wa_all:
            # from_ev == to_ev impossible; if from was dropped somehow, abort
            return None
        spread = max(wa.values()) - min(wa.values())
        best = max(wa, key=lambda e: wa[e])
        # Cannot use outdoor WA(to); leave pair/stronger disabled
        return FeatureLabels(
            bal_spec=specialization_label(spread, SPREAD_THRESHOLD),
            best_event=f"best_{best}",
            best_is_from="best_is_from" if best == from_ev else "best_not_from",
            pair_wa_gap_50=None,
            from_stronger_wa=None,
            feature_source="outdoor_excl_target",
            n_feature_events=len(wa),
        )

    return None


def cv_combo_strategies(
    records: list[tuple[Any, ...]],
) -> dict[str, float] | None:
    """
    records: (x, y, bal_spec, best_event, best_is_from, pair_gap|None,
              from_stronger|None, eligible:bool)
    Ineligible athletes always receive the pooled prediction for every strategy.
    Strategies with None labels also fall back to pooled for that athlete.
    """
    if len(records) < MIN_REPORT_N:
        return None
    n = len(records)
    rng = random.Random(CV_SEED)
    idx = list(range(n))
    rng.shuffle(idx)
    fold_size = max(1, n // CV_FOLDS)
    buckets: dict[str, tuple[list[float], list[float]]] = {
        s: ([], []) for s in COMBO_STRATEGIES
    }

    for f in range(CV_FOLDS):
        start = f * fold_size
        end = start + fold_size if f < CV_FOLDS - 1 else n
        test_idx = set(idx[start:end])
        train = [records[i] for i in range(n) if i not in test_idx]
        test = [records[i] for i in test_idx]
        if len(train) < 10:
            continue

        pooled = fit_best([(a, b) for a, b, *_ in train])
        if pooled is None:
            continue
        _, pp, ppred = pooled

        def pooled_fn(x: float) -> float:
            return ppred(x, pp)

        # Fit routed models on eligible training rows only
        def fit_by(getter):
            fits = {}
            labels = {getter(r) for r in train if r[7] and getter(r) is not None}
            for lab in labels:
                subset = [
                    (r[0], r[1])
                    for r in train
                    if r[7] and getter(r) == lab
                ]
                fit = fit_best(subset)
                if fit:
                    fits[lab] = fit
            return fits

        bs_fits = fit_by(lambda r: r[2])
        be_fits = fit_by(lambda r: r[3])
        bif_fits = fit_by(lambda r: r[4])
        gap_fits = fit_by(lambda r: r[5])
        fs_fits = fit_by(lambda r: r[6])

        joint_fits: dict[tuple[str, str], tuple] = {}
        for bs in {r[2] for r in train if r[7]}:
            for be in {r[3] for r in train if r[7]}:
                subset = [
                    (r[0], r[1])
                    for r in train
                    if r[7] and r[2] == bs and r[3] == be
                ]
                fit = fit_best(subset)
                if fit:
                    joint_fits[(bs, be)] = fit

        for x, y, bs, be, bif, gap, fs, eligible in test:
            for s in COMBO_STRATEGIES:
                buckets[s][0].append(y)

            buckets["pooled"][1].append(pooled_fn(x))

            def route(fits, lab):
                if not eligible or lab is None:
                    return pooled_fn(x)
                return predict_with(fits.get(lab), x, pooled_fn)

            buckets["bal_spec"][1].append(route(bs_fits, bs))
            buckets["best_event"][1].append(route(be_fits, be))
            buckets["best_is_from"][1].append(route(bif_fits, bif))
            buckets["pair_wa_gap_50"][1].append(route(gap_fits, gap))
            buckets["from_stronger_wa"][1].append(route(fs_fits, fs))

            if not eligible:
                buckets["bal_x_best_event"][1].append(pooled_fn(x))
            elif (bs, be) in joint_fits:
                buckets["bal_x_best_event"][1].append(
                    predict_with(joint_fits[(bs, be)], x, pooled_fn)
                )
            elif be in be_fits:
                buckets["bal_x_best_event"][1].append(
                    predict_with(be_fits[be], x, pooled_fn)
                )
            elif bs in bs_fits:
                buckets["bal_x_best_event"][1].append(
                    predict_with(bs_fits[bs], x, pooled_fn)
                )
            else:
                buckets["bal_x_best_event"][1].append(pooled_fn(x))

    out = {}
    for name, (actual, pred) in buckets.items():
        if not actual:
            return None
        out[name], _ = metrics(actual, pred)
    return out


def analyze_band(
    lo: int,
    hi: int,
    outdoor_by_gg: dict[tuple[str, str], dict[str, SeasonMarks]],
    indoor_by_gg: dict[tuple[str, str], dict[str, SeasonMarks]],
) -> dict:
    label = f"{lo}-{hi}"
    combo_rows: list[dict] = []
    eligibility_rows: list[dict] = []

    for (gender, event_group), outdoor_map in outdoor_by_gg.items():
        indoor_map = indoor_by_gg.get((gender, event_group), {})
        band_keys = [
            k
            for k, p in outdoor_map.items()
            if in_band(p.result_was, lo, hi)
        ]
        order = OUTDOOR_ORDER[event_group]
        for from_ev, to_ev in permutations(order, 2):
            pair_keys = [
                k
                for k in band_keys
                if from_ev in outdoor_map[k].event_times
                and to_ev in outdoor_map[k].event_times
            ]
            if len(pair_keys) < MIN_REPORT_N:
                continue

            records = []
            n_indoor = n_outdoor_ex = n_pooled_only = 0
            for k in pair_keys:
                out_m = outdoor_map[k]
                in_m = indoor_map.get(k)
                labels = resolve_feature_labels(out_m, in_m, from_ev, to_ev)
                x = out_m.event_times[from_ev]
                y = out_m.event_times[to_ev]
                if labels is None:
                    n_pooled_only += 1
                    records.append(
                        (x, y, "na", "na", "na", None, None, False)
                    )
                else:
                    if labels.feature_source == "indoor":
                        n_indoor += 1
                    else:
                        n_outdoor_ex += 1
                    records.append(
                        (
                            x,
                            y,
                            labels.bal_spec,
                            labels.best_event,
                            labels.best_is_from,
                            labels.pair_wa_gap_50,
                            labels.from_stronger_wa,
                            True,
                        )
                    )

            combo = cv_combo_strategies(records)
            if not combo:
                continue
            best_name = min(
                (s for s in COMBO_STRATEGIES if s in combo),
                key=lambda s: combo[s],
            )
            combo_rows.append(
                {
                    "band": label,
                    "band_lo": lo,
                    "band_hi": hi,
                    "gender": gender,
                    "event_group": event_group,
                    "from_event": from_ev,
                    "to_event": to_ev,
                    "n": len(pair_keys),
                    "n_feature_indoor": n_indoor,
                    "n_feature_outdoor_excl_target": n_outdoor_ex,
                    "n_pooled_only": n_pooled_only,
                    "pct_feature_eligible": round(
                        100.0 * (n_indoor + n_outdoor_ex) / len(pair_keys), 1
                    ),
                    "best_strategy": best_name,
                    **{f"cv_{s}": round(combo[s], 4) for s in COMBO_STRATEGIES},
                    "delta_best_vs_pooled": round(
                        combo["pooled"] - combo[best_name], 4
                    ),
                }
            )
            eligibility_rows.append(
                {
                    "band": label,
                    "gender": gender,
                    "event_group": event_group,
                    "from_event": from_ev,
                    "to_event": to_ev,
                    "n": len(pair_keys),
                    "n_feature_indoor": n_indoor,
                    "n_feature_outdoor_excl_target": n_outdoor_ex,
                    "n_pooled_only": n_pooled_only,
                }
            )

    strategy_wins: dict[str, int] = defaultdict(int)
    for r in combo_rows:
        strategy_wins[r["best_strategy"]] += 1
    combo_summary = []
    for s in COMBO_STRATEGIES:
        if s == "pooled":
            continue
        deltas = [r["cv_pooled"] - r[f"cv_{s}"] for r in combo_rows]
        beats = sum(1 for d in deltas if d > EPS)
        combo_summary.append(
            {
                "band": label,
                "strategy": s,
                "n_pairs": len(combo_rows),
                "beats_pooled": beats,
                "beat_rate": round(beats / len(combo_rows), 3) if combo_rows else 0,
                "mean_delta": round(statistics.mean(deltas), 4) if deltas else None,
                "times_best": strategy_wins.get(s, 0),
            }
        )

    mean_pooled = (
        statistics.mean(r["cv_pooled"] for r in combo_rows) if combo_rows else None
    )
    mean_best = (
        statistics.mean(r[f"cv_{r['best_strategy']}"] for r in combo_rows)
        if combo_rows
        else None
    )

    return {
        "band": label,
        "lo": lo,
        "hi": hi,
        "combo_rows": combo_rows,
        "eligibility_rows": eligibility_rows,
        "combo_summary": combo_summary,
        "strategy_wins": dict(strategy_wins),
        "pooled_best_count": strategy_wins.get("pooled", 0),
        "n_combo_pairs": len(combo_rows),
        "mean_cv_pooled": round(mean_pooled, 4) if mean_pooled is not None else None,
        "mean_cv_best": round(mean_best, 4) if mean_best is not None else None,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_reports(results: list[dict]) -> None:
    findings = [
        "Non-Circular Feature-Aware Point-Band Analysis — Findings",
        "=" * 60,
        "",
        "Rule:",
        "  • Indoor ≥2 events in group → features from indoor marks (preferred).",
        "  • Else outdoor ≥2 events after excluding the prediction target →",
        "    features from those outdoor marks (never WA of the target).",
        "  • Else pooled only.",
        "  • pair_wa_gap_50 / from_stronger_wa only when both endpoints exist in",
        "    the indoor feature profile (non-circular for outdoor predictions).",
        "",
        "Population: outdoor 2024–2026 (Mar 1+), Sprints & Distance, no relays/steeple.",
        "Bands: 750–950, 800–1000, 850–1050. Pair n≥20; 5-fold CV MedAE.",
        "",
    ]
    for result in results:
        band = result["band"]
        findings.append(
            f"Band {band} ({result['n_combo_pairs']} pairs)  "
            f"mean pooled CV={result['mean_cv_pooled']}s  "
            f"mean best-route CV={result['mean_cv_best']}s"
        )
        ranked = sorted(
            result["combo_summary"],
            key=lambda r: (-(r["beat_rate"] or 0), -(r["mean_delta"] or 0)),
        )
        for s in ranked:
            findings.append(
                f"  {s['strategy']:<22} beats pooled {s['beats_pooled']}/{s['n_pairs']} "
                f"(mean Δ {s['mean_delta']:+.3f}s); best on {s['times_best']} pairs"
            )
        findings.append(
            f"  pooled best on {result['pooled_best_count']}/{result['n_combo_pairs']} pairs"
        )
        # Eligibility totals
        elig = result["eligibility_rows"]
        if elig:
            ni = sum(r["n_feature_indoor"] for r in elig)
            no = sum(r["n_feature_outdoor_excl_target"] for r in elig)
            np_ = sum(r["n_pooled_only"] for r in elig)
            tot = ni + no + np_
            findings.append(
                f"  Eligibility (athlete-pair rows): indoor-features {ni}, "
                f"outdoor-excl-target {no}, pooled-only {np_} "
                f"({100*ni/tot:.0f}% / {100*no/tot:.0f}% / {100*np_/tot:.0f}%)"
                if tot
                else "  Eligibility: n/a"
            )
        findings.append("")

    # Compare to published circular claim for 800-1000
    for result in results:
        if result["band"] != "800-1000":
            continue
        findings.extend(
            [
                "Comparison to published circular claim (band 800–1000):",
                "  Published: pooled 4.41s → routed 2.88s (circular features allowed).",
                f"  This run: pooled {result['mean_cv_pooled']}s → "
                f"best-route {result['mean_cv_best']}s "
                f"(non-circular eligibility; ineligible → pooled).",
                "",
            ]
        )

    findings.extend(
        [
            "Artifacts:",
            "  • pair_strategy_cv_noncircular_by_band.csv",
            "  • eligibility_by_pair.csv",
            "  • strategy_summary_noncircular.csv",
            "  • feature_importance_noncircular_band_*_report.txt",
            "Source: analyze_feature_aware_noncircular.py",
        ]
    )
    (OUTPUT_ROOT / "feature_aware_noncircular_findings.txt").write_text(
        "\n".join(findings).rstrip() + "\n"
    )

    for result in results:
        lines = [
            f"Non-Circular Feature Importance — Band {result['band']}",
            "=" * (44 + len(result["band"])),
            "",
            "Eligibility: indoor multi-event preferred; else outdoor multi-event",
            "excluding the prediction target; else pooled only.",
            f"Pairs: {result['n_combo_pairs']}  "
            f"mean pooled={result['mean_cv_pooled']}s  "
            f"mean best={result['mean_cv_best']}s",
            "",
            "Strategy leaderboard",
            "-" * 40,
        ]
        ranked = sorted(
            result["combo_summary"],
            key=lambda r: (-(r["beat_rate"] or 0), -(r["mean_delta"] or 0)),
        )
        for s in ranked:
            lines.append(
                f"  {s['strategy']:<22} {s['beats_pooled']:>3}/{s['n_pairs']:<3} "
                f"mean Δ {s['mean_delta']:+.3f}s  best={s['times_best']}"
            )
        lines.append(
            f"  {'pooled':<22} {'—':>8}  best={result['pooled_best_count']}"
        )
        lines.extend(["", "Per-pair results", "-" * 40])
        for r in sorted(
            result["combo_rows"],
            key=lambda x: (x["event_group"], x["gender"], x["from_event"], x["to_event"]),
        ):
            lines.append(
                f"  {r['gender']} {r['event_group']} {r['from_event']}->{r['to_event']} "
                f"n={r['n']} elig={r['pct_feature_eligible']}% "
                f"(in={r['n_feature_indoor']}, outX={r['n_feature_outdoor_excl_target']}, "
                f"pool={r['n_pooled_only']})  "
                f"pooled={r['cv_pooled']:.3f}s  best={r['best_strategy']} "
                f"({r['cv_' + r['best_strategy']]:.3f}s, "
                f"Δ={r['delta_best_vs_pooled']:+.3f}s)"
            )
        (
            OUTPUT_ROOT
            / f"feature_importance_noncircular_band_{result['lo']}_{result['hi']}_report.txt"
        ).write_text("\n".join(lines).rstrip() + "\n")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    outdoor_by_gg: dict[tuple[str, str], dict[str, SeasonMarks]] = {}
    indoor_by_gg: dict[tuple[str, str], dict[str, SeasonMarks]] = {}

    for event_group, (folder, prefix, events) in OUTDOOR_GROUPS.items():
        for gender in ("Men", "Women"):
            marks = load_outdoor_marks(folder, prefix, gender, events)
            for p in marks.values():
                p.event_group = event_group
            outdoor_by_gg[(gender, event_group)] = marks
            print(f"Outdoor {gender} {event_group}: {len(marks)} athlete-seasons")

    for event_group, (folder, group, events) in INDOOR_GROUPS.items():
        for gender in ("Men", "Women"):
            marks = load_indoor_marks(folder, group, gender, events)
            for p in marks.values():
                p.event_group = event_group
            indoor_by_gg[(gender, event_group)] = marks
            multi = sum(1 for p in marks.values() if p.n_events >= 2)
            print(
                f"Indoor {gender} {event_group}: {len(marks)} seasons "
                f"({multi} with ≥2 events)"
            )

    all_combo: list[dict] = []
    all_elig: list[dict] = []
    all_sum: list[dict] = []
    results: list[dict] = []

    for lo, hi in TARGET_BANDS:
        print(f"Analyzing band {lo}-{hi}...")
        result = analyze_band(lo, hi, outdoor_by_gg, indoor_by_gg)
        results.append(result)
        all_combo.extend(result["combo_rows"])
        all_elig.extend(result["eligibility_rows"])
        all_sum.extend(result["combo_summary"])
        print(
            f"  pairs={result['n_combo_pairs']}  "
            f"mean pooled={result['mean_cv_pooled']}  "
            f"mean best={result['mean_cv_best']}"
        )

    write_csv(OUTPUT_ROOT / "pair_strategy_cv_noncircular_by_band.csv", all_combo)
    write_csv(OUTPUT_ROOT / "eligibility_by_pair.csv", all_elig)
    write_csv(OUTPUT_ROOT / "strategy_summary_noncircular.csv", all_sum)
    write_reports(results)
    print(f"Wrote non-circular feature-aware analysis to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
