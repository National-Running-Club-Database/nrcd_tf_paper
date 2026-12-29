# indoor_analysis

Indoor-track counterpart to the outdoor RQ1/point-band modules. Covers event
specialization (RQ1A only — there is no indoor Nationals, so RQ1B/RQ1C do not apply),
indoor point-band time models, and the indoor→outdoor season-opener transition.

## What this folder does

### Top-level analyses (wired into `main.py`)

1. **`analyze_indoor_rq1a.py`** — best-event counts and pairwise comparisons for
   indoor sprints (60m/200m/400m), distance (800m/Mile/3000m/5000m), hurdles
   (55m/60m hurdles), jumps (LJ/TJ/HJ), and throws (Shot Put/Discus/Javelin).
   Outputs per-discipline folders under `rq1a_best_event/`.
2. **`analyze_indoor_point_bands.py`** — searches WA point-band widths/placements for
   indoor time-equivalency models (sprints 60/200/400, distance 800/Mile/3000; relays
   excluded). Outputs to `point_bands_time_models/`.

### Subfolder analyses (run individually — not wired into `main.py`)

- **`indoor_outdoor_interplay/analyze_indoor_outdoor_opener_wa.py`** — compares indoor
  vs. outdoor season-opener WA scores for athletes who compete in both seasons.
- **`feature_importance_point_band_time_models/analyze_indoor_feature_importance_point_bands.py`**
  — cohort-formula feature importance for indoor point bands. Outdoor paper routing
  is now non-circular; these indoor catalogs have not been re-fit under that rule.

## How to run

```bash
cd indoor_analysis
python main.py            # both top-level analyses
python main.py rq1a
python main.py point_bands
python main.py all

# subfolder scripts (run directly):
python indoor_outdoor_interplay/analyze_indoor_outdoor_opener_wa.py
python feature_importance_point_band_time_models/analyze_indoor_feature_importance_point_bands.py
```

## Layout

```
indoor_analysis/
├── main.py
├── analyze_indoor_rq1a.py
├── analyze_indoor_point_bands.py
├── rq1a_best_event/
│   ├── rq1a_indoor_summary.txt
│   └── {distance,sprints,hurdles,jumps,throws}/   # best-event + pairwise counts/histograms
├── point_bands_time_models/
│   ├── point_band_findings_width_200.txt
│   ├── point_band_report_width_200.txt
│   └── point_band_{cohort,summary,pair_results}_width_200.csv
├── feature_importance_point_band_time_models/     # cohort-formula feature importance (indoor)
├── indoor_outdoor_interplay/                      # season-opener WA comparison
├── indoor_distance/, indoor_sprints/, indoor_hurdles/,
│   indoor_jumps/, indoor_throws/                  # source data CSVs (2024-2026)
```

## Methods

- **RQ1A**: same method as outdoor RQ1A — overall best event + pairwise dual-event
  comparisons — but using all dates present in the indoor files (no outdoor March-1
  filter, since indoor season timing differs). Relay team WA is credited to every leg
  athlete; specialization reads should prefer the `*_2plus_individual.txt` /
  `pairwise_*_individual.txt` outputs, since "all athletes" counts are relay-inflated
  for hurdles/jumps/throws.
- **Point bands**: WA point bands of width 200, tested at 50-point starting increments;
  ranked by mean cross-validated (CV) time-prediction error in seconds, among pairs with
  sufficient sample size.
- **Indoor↔Outdoor opener comparison**: for athletes with ≥2 indoor and ≥2 outdoor meets
  in the same year, compares WA score at the season-opener meet for "similar" event pairs
  (e.g., 60m→100m, Mile→1500m), restricted to outdoor-opener WA ∈ [750, 950).

## Dependencies on other folders

- **`new_steeplechase_data/`** — the indoor↔outdoor opener comparison uses corrected
  outdoor distance/steeplechase WA scores from this folder when available.
- **`time_models/point_bands_time_models/feature_importance_point_band_time_models/`** —
  the outdoor analogue of this folder's indoor feature-importance analysis; useful for
  side-by-side indoor/outdoor comparison.

## Related documents

- [summaryFindings.md](summaryFindings.md) — key numbers and limitations
- `rq1a_best_event/rq1a_indoor_summary.txt` — full RQ1A narrative
- `point_bands_time_models/point_band_findings_width_200.txt` — full point-band leaderboard
- `indoor_outdoor_interplay/indoor_outdoor_opener_wa_findings_band_750_950.txt` — full opener-comparison report
