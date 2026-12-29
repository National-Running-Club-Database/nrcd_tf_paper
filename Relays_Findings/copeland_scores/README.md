# Copeland scores

Appendix pairwise rankings and Copeland charts for individual events, seasons 2024–2026.

## Appendix charts

`build_appendix_copeland_charts.py` redraws the eight appendix charts from the pairwise count files and writes `figures/` plus `appendix_copeland_summary.txt`.

Outdoor distance charts use the archived individual-event pairwise files in `non_relays_findings/distance_events_counting/`. Those counts match the published beat lists and use the older, uncorrected steeplechase WA scores.

## Banded charts

`copeland_scores_by_point_bands/build_copeland_by_band.py` rebuilds Copeland charts for WA `[350, 550)`, `[550, 750)`, and `[750, 950]`. Those charts use corrected steeplechase WA scores, so full-sample distance rankings can differ from the appendix figures.

## Re-run

```bash
python relays_findings/copeland_scores/build_appendix_copeland_charts.py
python relays_findings/copeland_scores/copeland_scores_by_point_bands/build_copeland_by_band.py
```
