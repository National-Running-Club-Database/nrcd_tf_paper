# Feature-aware point-band time models

Current paper-facing routing is **non-circular**:

1. Prefer an indoor multi-event profile (≥2 events in the group).
2. Else use outdoor marks after excluding the prediction target.
3. Else fall back to the pooled band formula.
4. `pair_wa_gap_50` and `from_stronger_wa` apply only when both endpoints exist indoors.

## Current catalogs

| File | Role |
|---|---|
| `new_feature_important_time_models_noncircular_band_800_1000.txt` | Non-circular cohort formulas for WA `[800, 1000)` |
| `feature_aware_noncircular_findings.txt` | Band-level non-circular CV summary |
| `feature_importance_noncircular_band_*_report.txt` | Per-band non-circular reports |
| `pair_strategy_cv_noncircular_by_band.csv` | Pair-level non-circular CV table used by `time_models/research_stats.py` |
| `eligibility_by_pair.csv` | Indoor / outdoor-excluding-target / pooled-only shares |

Band `[800, 1000)`: mean CV MedAE **3.02 s** pooled → **2.97 s** for the best route; 6 of 18 pairs beat pooled by more than 0.01 s.

## Archived circular catalogs

`archive_circular_routing/` keeps the earlier catalogs that allowed outdoor target-event WA and used the unrepaired CV path. Those produced the withdrawn claim 4.41 s → 2.88 s. Re-running `analyze_feature_importance_point_bands.py` and `generate_new_feature_important_time_models.py` writes back into that archive.

NCAA external validation still reads the circular steeplechase catalogs under `test_dataset_time_models/models/steeplechase/` and is treated as an upper bound until a non-circular re-run.

## Re-run current formulas

```bash
cd time_models/point_bands_time_models/feature_importance_point_band_time_models
python analyze_feature_aware_noncircular.py
python write_noncircular_formulas_800_1000.py
```
