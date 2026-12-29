# Summary Findings — Causal Analysis of Competition Volume

**Question:** How should the within-athlete association between race count and seasonal WA change be interpreted?
**Data:** 15,128 athlete-season-event_group rows → 7,106 after excluding 1-result seasons.
**Full report:** [causal_analysis_report.txt](causal_analysis_report.txt)
**Order-statistic checks:** [order_statistic_checks/volume_order_statistic_checks.txt](order_statistic_checks/volume_order_statistic_checks.txt)

---

## 1. Bottom line

The published within-athlete slope, **β = 9.889 WA per result** (CI [8.105, 11.709], n = 2,273 rows / 1,029 units), uses season-max WA minus first-date WA. That outcome rises with race count even when marks are exchangeable. Shuffling result order leaves a similar null slope (**+10.245**). The season-max slope is therefore **descriptive**, not a planning constant of +9.9 WA per extra race.

Residual checks on the same panel:

| Specification | Estimate |
|---|---|
| Published FE (season max − first date) | +9.889 [8.105, 11.709] |
| Shuffle result order, mean of 20 shuffles | +10.245 |
| Last result − first-date WA | +1.843 [−1.613, 5.313] |
| Same-event jump − shuffled expectation (no relays) | +7.118 [3.762, 11.307] |

The feedback draft table used earlier one-off last−first (+1.67) and excess (+6.3) figures. The replication script is the source for the numbers above.

## 2. Fixed-effects coefficients (Model A — global)

- Observations: 2,273 | Panel units: 1,029 | Athletes: 775
- **β(result_count) = 9.889** (SE 0.671), within R² = 0.4135
- Cluster bootstrap 95% CI: **[8.105, 11.709]**
- β(first_wa) = -0.503 (SE 0.013)

**Reading:** each additional recorded result is associated with a larger season-max jump for that same athlete. Because a shuffle reproduces nearly the same slope, this is not evidence that assigning more races produces ~10 WA points of real improvement.

## 3. Robustness checks

| Model | Setup | β(result_count) | 95% CI / SE | n |
|-------|-------|------------------|-------------|---|
| A — athlete×group FE | within-athlete, bootstrap CI | **9.889** | [8.105, 11.709] | 2,273 (1,029 units) |
| B — pooled OLS (no FE) | naive baseline | 9.871 | SE 0.433 | 7,106 |
| C — paired season deltas | Δresult_count → Δpoint_jump | 9.283 | SE 0.758 | 1,459 season pairs |

These season-max specifications agree with each other and still inherit the order-statistic artifact.

## 4. By event group (Model D)

| Group | β | 95% CI | n (units) | Verdict |
|-------|---|--------|-----------|---------|
| Women distance | **16.960** | [11.618, 22.089] | 273 (124) | descriptive positive |
| Women hurdles | **22.020** | [9.383, 34.999] | 67 (30) | descriptive positive |
| Men distance | **12.150** | [8.711, 16.269] | 759 (339) | descriptive positive |
| Women sprints | **9.417** | [6.114, 13.715] | 193 (89) | descriptive positive |
| Women jumps | **7.294** | [2.028, 13.751] | 86 (39) | descriptive positive |
| Men sprints | **7.708** | [4.036, 11.310] | 395 (179) | descriptive positive |
| Men hurdles | 4.430 | [-7.472, 15.025] | 115 (51) | uncertain |
| Women throws | 6.796 | [-2.746, 19.572] | 72 (32) | uncertain |
| Men throws | 0.591 | [-5.073, 5.133] | 164 (76) | uncertain |
| Men jumps | -0.522 | [-8.408, 6.261] | 149 (70) | uncertain |

Group ranks remain useful descriptively; they inherit the same season-max artifact.

## 5. Inferential tests on within-athlete deltas

Paired Wilcoxon and Spearman tests on season-max deltas remain significant, but they test the same order-statistic outcome. Prefer the shuffle, last−first, and same-event excess checks when interpreting volume.

## 6. Credibility assessment

- Season-max FE slope is precisely estimated and positive.
- Shuffle null is essentially the same magnitude.
- Last−first CI includes zero; same-event excess is smaller than +9.9 and still associational.
- Do not convert +9.9 WA/race into race-count targets or seconds-per-race coaching rules.

## 7. Limitations

1. Race volume is chosen, not assigned.
2. Technical-event panels are small.
3. 1-result seasons are excluded because season-max − first-date is mechanically zero.
4. Season-max outcomes confound extra draws with improvement.

## 8. Reproducibility

```bash
cd causal_analysis
python main.py all
python order_statistic_checks/analyze_volume_order_statistic_checks.py
```
