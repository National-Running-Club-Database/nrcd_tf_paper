# Summary Findings — time_models

**Data:** relay-inclusive outdoor sprints/distance CSVs, 2024–2026, results on/after
March 1; athlete-season personal bests; steeplechase excluded from the baseline cross-event
models (see `new_steeplechase_data/` for the steeplechase-inclusive point-band variant).
**Evaluation:** 5-fold cross-validation, median absolute error (seconds), seed = 42.
**Paper-facing sources:** matched banding in `point_bands_time_models/` and non-circular routing in `point_bands_time_models/feature_importance_point_band_time_models/`.

---

## 1. Bottom line

1. **Matched banding beats an unmatched contrast.** On the same 18 outdoor pairs,
   unbanded mean CV MedAE is **4.64 s** and WA band `[800, 1000)` is **2.84 s**.
   The older 6.768 s (24 unbanded pairs) → 2.838 s (18 band pairs) comparison
   overstates the banding gain. Band 850–1050 is slightly tighter (2.412 s) with
   fewer athletes.
2. **Non-circular feature routing adds only a small further gain.** In band
   `[800, 1000)`, mean CV MedAE is **3.02 s** pooled → **2.97 s** for the best
   route; 6 of 18 pairs beat pooled by more than 0.01 s, and pooled wins 11 of 18.
   The withdrawn circular claim was 4.41 s → 2.88 s.
3. **Men's band `[800, 1000)` 800↔1500 formulas are omitted.** Any-event band
   membership flattens those slopes. Use the full-population line
   `1500m = 27.594 + 1.856 × 800m`.
4. **Specialization (large WA spread) makes athletes harder to predict
   cross-event** in the 6-race cohort; balanced athletes are more predictable.
5. **Doubling does not clearly improve time-model accuracy.** Within-athlete
   double-meet results average **15.3 WA points lower** than solo-meet results.
6. **Alternative functional forms beat plain linear regression for most pairs**:
   20 of 24 event pairs improve by >0.01 s CV median error with multivariate OLS,
   quadratic, or speed-binned-ratio models.

**Inferential confirmation (`research/`):** Under non-circular eligibility, median
pair-level gain in band `[800, 1000)` is 0.000 s. See `research/inferential_report.txt`.

## 2. Point-banding (`point_bands_time_models/`)

| Comparison | Mean CV error | Pairs |
|---|---|---|
| Unbanded, matched 18 pairs | 4.642 s | 18 |
| Band 800–1000 | 2.838 s | 18 |
| Band 850–1050 | 2.412 s | 10 |
| Older unmatched unbanded baseline | 6.768 s | 24 |

See `matched_banding_comparison.txt`. Men's 800↔1500 closed forms are omitted from
`time_models_band_800_1000_formulas.txt`.

## 3. Non-circular cohort routing

| Band | Pairs | Mean pooled CV | Mean best-route CV | Pooled wins |
|------|-------|----------------|--------------------|-------------|
| 750–950 | 22 | 4.652 s | 4.236 s | 7/22 |
| 800–1000 | 18 | 3.017 s | 2.970 s | 11/18 |
| 850–1050 | 10 | 2.654 s | 2.612 s | 7/10 |

Eligibility: indoor multi-event profile preferred; otherwise outdoor marks excluding
the prediction target; otherwise pooled. `pair_wa_gap_50` and `from_stronger_wa`
require both endpoints indoors. Current formulas:
`point_bands_time_models/feature_importance_point_band_time_models/new_feature_important_time_models_noncircular_band_800_1000.txt`.
Circular catalogs are in `archive_circular_routing/`.

## 4. Does specialization help or hurt? (`specialized_time_models/`)

Among athletes with exactly 6 season races, most high-volume athletes are specialized
by the ≥50-WA-spread rule, but balanced athletes are the more predictable ones
cross-event.

## 5. Doubling (`new_factors/doubling_analysis/`)

- Within-athlete: double-meet results average **-15.3 WA** vs. solo-meet results.
- Time-model verdict: no clear accuracy gain from doubling-based factors vs pooled models.

## 6. Race-count cohorts

The 6–10-race unbanded cohort (mean CV 3.700 s) is an exploratory slice. It is not
the paper banding comparison, which uses matched 18-pair unbanded vs banded errors.

## 7. Baseline cross-event formulas

Representative pooled-linear formulas (full population):

| Pair | n | r | Formula | MedAE |
|------|---|---|---------|-------|
| Men 100m → 200m | 447 | 0.897 | `200m = 2.236×100m − 2.199` | 0.441s |
| Men 200m → 100m | 447 | 0.897 | `100m = 3.144 + 0.360×200m` | 0.203s |
| Men 800m → 1500m | 581 | 0.882 | `1500m = 27.594 + 1.856×800m` | 6.264s |
| Men 1500m → 800m | 581 | 0.882 | `800m = 17.833 + 0.419×1500m` | 3.187s |

## 8. Limitations

1. Small *n* in high-band and high-volume slices.
2. Non-circular routing still uses CV without athlete-level blocking across pairs.
3. NCAA external validation still uses circular feature catalogs and is an upper bound.
4. Steeplechase is excluded from the baseline outdoor catalogs in this folder.

## 9. Reproducibility

```bash
cd time_models
python main.py all
python point_bands_time_models/compare_matched_banding.py
python point_bands_time_models/feature_importance_point_band_time_models/analyze_feature_aware_noncircular.py
```
