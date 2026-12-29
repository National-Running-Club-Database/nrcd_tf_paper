"""Write cohort formulas for non-circular winners in band 800-1000."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT_ROOT / "time_models" / "model_search"))

import analyze_feature_aware_noncircular as A  # noqa: E402
from compare_time_model_candidates import format_params  # noqa: E402


def lab_of(labels, strategy):
    if labels is None:
        return None
    if strategy == "bal_spec":
        return labels.bal_spec
    if strategy == "best_event":
        return labels.best_event
    if strategy == "best_is_from":
        return labels.best_is_from
    if strategy == "pair_wa_gap_50":
        return labels.pair_wa_gap_50
    if strategy == "from_stronger_wa":
        return labels.from_stronger_wa
    if strategy == "bal_x_best_event":
        return f"{labels.bal_spec}|{labels.best_event}"
    return None


def main() -> None:
    outdoor_by_gg = {}
    indoor_by_gg = {}
    for event_group, (folder, prefix, events) in A.OUTDOOR_GROUPS.items():
        for gender in ("Men", "Women"):
            marks = A.load_outdoor_marks(folder, prefix, gender, events)
            for p in marks.values():
                p.event_group = event_group
            outdoor_by_gg[(gender, event_group)] = marks
    for event_group, (folder, group, events) in A.INDOOR_GROUPS.items():
        for gender in ("Men", "Women"):
            marks = A.load_indoor_marks(folder, group, gender, events)
            for p in marks.values():
                p.event_group = event_group
            indoor_by_gg[(gender, event_group)] = marks

    rows = list(
        csv.DictReader(open(HERE / "pair_strategy_cv_noncircular_by_band.csv"))
    )
    band_rows = [r for r in rows if r["band"] == "800-1000"]

    lines = [
        "Non-Circular Feature-Aware Formulas — WA Band [800, 1000)",
        "=" * 60,
        "",
        "Features use indoor multi-event marks when available; otherwise outdoor",
        "marks excluding the prediction target. pair_wa_gap / from_stronger only",
        "when both endpoints exist indoors.",
        "",
    ]

    for r in sorted(
        band_rows,
        key=lambda x: (x["event_group"], x["gender"], x["from_event"], x["to_event"]),
    ):
        gender, eg = r["gender"], r["event_group"]
        from_ev, to_ev = r["from_event"], r["to_event"]
        outdoor_map = outdoor_by_gg[(gender, eg)]
        indoor_map = indoor_by_gg[(gender, eg)]
        lo, hi = 800, 1000
        pair_ps = []
        for k, out_m in outdoor_map.items():
            if not A.in_band(out_m.result_was, lo, hi):
                continue
            if from_ev not in out_m.event_times or to_ev not in out_m.event_times:
                continue
            labels = A.resolve_feature_labels(
                out_m, indoor_map.get(k), from_ev, to_ev
            )
            pair_ps.append((out_m, labels))

        pairs = [(o.event_times[from_ev], o.event_times[to_ev]) for o, _ in pair_ps]
        pooled = A.fit_best(pairs)
        lines.append(f"{gender} {eg}: {from_ev} → {to_ev}  (n={len(pair_ps)})")
        lines.append(
            f"  CV pooled={r['cv_pooled']}s  best={r['best_strategy']} "
            f"(Δ={r['delta_best_vs_pooled']}s)"
        )
        lines.append(
            f"  Eligible: indoor={r['n_feature_indoor']}, "
            f"outdoor_excl_target={r['n_feature_outdoor_excl_target']}, "
            f"pooled_only={r['n_pooled_only']}"
        )
        if pooled:
            name, params, _ = pooled
            lines.append(
                f"  Pooled ({name}): {format_params(name, params)}"
            )
        best = r["best_strategy"]
        if best != "pooled" and float(r["delta_best_vs_pooled"]) > 0.01:
            cohorts: dict[str, list] = defaultdict(list)
            for o, labels in pair_ps:
                lab = lab_of(labels, best)
                if lab is None:
                    continue
                cohorts[str(lab)].append(
                    (o.event_times[from_ev], o.event_times[to_ev])
                )
            lines.append(f"  Route cohorts ({best}):")
            for lab, subset in sorted(cohorts.items(), key=lambda kv: -len(kv[1])):
                if len(subset) < 12:
                    lines.append(
                        f"    [{lab}] n={len(subset)}: too small for dedicated fit"
                    )
                    continue
                fit = A.fit_best(subset)
                if not fit:
                    lines.append(f"    [{lab}] n={len(subset)}: no fit")
                    continue
                name, params, _ = fit
                lines.append(
                    f"    [{lab}] n={len(subset)}: {name} "
                    f"{format_params(name, params)}"
                )
        lines.append("")

    out = HERE / "new_feature_important_time_models_noncircular_band_800_1000.txt"
    out.write_text("\n".join(lines).rstrip() + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
