# Cross-metric scoring — summary findings

**Paper currency:** World Athletics points  
**Comparison metrics:** Gardner–Purdy, Mercier (1999 documented reconstruction), VDOT (Daniels)

Artifacts: [`scoring/output/`](output/)

## Best-event agreement (multi-event athletes)

Athlete-weighted pairwise agreement that the same event is “best” (outdoor, 2024–2026), from `output/best_event_agreement_by_metric.csv`:

| Pair | Agreement |
|------|-----------|
| WA vs Mercier | **82.6%** |
| WA vs Purdy | **81.7%** |
| Purdy vs Mercier | **75.7%** |
| WA vs VDOT | **60.8%** |
| VDOT vs Purdy | **56.6%** |
| VDOT vs Mercier | **53.5%** |

The older unweighted slice means in `framing_summary.txt` (for example WA–Mercier 84.4%) are not the paper figures. WA is preferred because it covers running and field events and agrees most often with Purdy and Mercier. VDOT reorders short-sprint and mixed cohorts more often.

## Pipeline wiring

- Discipline CSVs enriched with `VDOT_*`, `Purdy_Points_*`, `Mercier_Points_*` (legacy `World_Athletics_Points_*` preserved).
- `non_relays_findings/analyze_rq1_improved.py --metric {wa,vdot,purdy,mercier}`
- `number_of_events_question/... --metric ...` → `by_metric/<metric>/`
- Shared selector: `scoring.columns.points_col(gender, metric)`
- CLI: `python main.py enrich-scores` · `python main.py compare-metrics`

## Limitations

- Purdy/VDOT undefined for field events (Mercier + WA carry those analyses).
- Mercier coefficients are a 1999 linear reconstruction, not Mercier–Rioux.
- Nationals 8th-place thresholds remain WA-calibrated; RQ1C clear-rate plots only run for `--metric wa`.
