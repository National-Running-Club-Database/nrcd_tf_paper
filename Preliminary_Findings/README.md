# preliminary_findings

**Document-only, early-stage snapshot module.** This folder holds an earlier round of
exploratory outputs (plots and text reports) generated before the corresponding
analyses were split out into their own dedicated, actively-maintained modules. It is
kept for historical reference and to preserve the original figures/thresholds as they
existed at that stage of the project. **For current, maintained versions of this
content, use the successor modules listed below** — do not treat this folder as the
source of truth.

## What this folder contains and where it was superseded

| Subfolder | Content | Superseded by |
|-----------|---------|----------------|
| `nirca_nationals_strategy/` | 3-year average nationals 8th-place WA rankings, all event groups combined (relay-inclusive; steeplechase from `new_steeplechase_data`) | `../relays_findings/rq1b_nationals/`, `../new_steeplechase_data/rq1b_nationals/` |
| `number_of_events/` | Early point-jump-by-competition-volume plots/reports and an early causal-analysis report | `../number_of_events_question/`, `../causal_analysis/` |
| `pairwise_events/` | Indoor and outdoor pairwise best-event histograms by discipline/gender | `../non_relays_findings/*_Events_Counting/`, `../indoor_analysis/rq1a_best_event/` |
| `indoor_outdoor_interplay/` | Early first-event-of-season (indoor vs outdoor) recommendations | `../indoor_analysis/indoor_outdoor_interplay/` |
| `time_models/` | Early indoor/outdoor point-band feature-importance reports, including superseded circular outdoor catalogs | `../time_models/point_bands_time_models/feature_importance_point_band_time_models/`, `../indoor_analysis/feature_importance_point_band_time_models/` |

## How to run

```bash
cd preliminary_findings
python main.py     # document-only: prints a pointer to the successor modules and exits 0
```

There are no `.py` analysis scripts in this folder — `main.py` exists only to satisfy
the repo-wide convention and to redirect readers to the maintained modules.

## Layout

```
preliminary_findings/
├── main.py                            # document-only stub
├── nirca_nationals_strategy/
│   └── rq1b_nationals_8th_place_rankings_3yr_avg_by_gender.txt
├── number_of_events/
│   ├── averaged_out_plots/
│   ├── best_event_proportion_report*.txt
│   ├── causal_analysis_report.txt
│   └── doubling_wa_buffer_report.txt
├── pairwise_events/
│   ├── indoor_pairwise/
│   └── outdoor_pairwise/
└── time_models/
    ├── indoor_track/
    └── outdoor_track/
```

## Dependencies on other folders

None — this folder is a static, self-contained snapshot. It does not read from or feed
into any other module's pipeline. All meaningful downstream dependencies run the other
direction: the successor modules listed above regenerate and supersede this content.

## Related documents

- [summaryFindings.md](summaryFindings.md) — what changed between this snapshot and the current modules
