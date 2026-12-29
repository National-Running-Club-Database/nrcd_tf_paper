# Summary Findings — NRCD Track Specialization Paper

**Project:** Meet strategy, competition volume, and performance prediction in collegiate club track & field  
**Target venue:** *Journal of Sports Sciences*  
**Data:** National Running Club Database, outdoor (and indoor) seasons 2024–2026  
**Paper-facing numbers:** module catalogs, plus the checks in `causal_analysis/order_statistic_checks/` and `time_models/point_bands_time_models/`  
**Detailed RQ plan:** [researchQuestions.md](researchQuestions.md)

**Scoring framing**

World Athletics points are the paper currency: they cover running and field events and agree most often with the other metrics on absolute best-event identity. Athlete-weighted outdoor agreement: WA–Mercier **82.6%**, WA–Purdy **81.7%**, Purdy–Mercier **75.7%**, WA–VDOT **60.8%**.

Cross-metric artifacts: [`scoring/summaryFindings.md`](scoring/summaryFindings.md), [`scoring/output/`](scoring/output/). Baseline narrative below uses **WA** unless noted.

This note synthesizes module-level `summaryFindings.md` files. Prefer those documents (and their `research/` reports) for tables, CIs, and figures.

---

## 1. Central conclusions

1. **A WA meet frame ranks championship scoring difficulty.** 2026 NIRCA outdoor eighth-place bars are highest for men's 1500 m (869), 200 m (863), and 800 m (856), and for women's 5000 m (846), 1500 m (838), and 100 m (825). Equal WA points are not transferable ability across events.
2. **Pairwise Copeland rankings show gender structure.** Men's outdoor 1500 m beats 5000 m, 800 m, and steeplechase; women's outdoor 5000 m beats 1500 m, 800 m, and steeplechase. Outdoor sprints favor the 100 m for both genders.
3. **Season-max volume associations are largely an order-statistic artifact.** Spearman ρ(result count, season-max − first-date WA) ≈ **0.62**, and the within-athlete FE slope is **+9.889** WA per race [8.105, 11.709]. Shuffling result order leaves a similar null slope (**+10.245**). Last−first is **+1.843** [−1.613, 5.313]; same-event excess is **+7.118** [3.762, 11.307]. Do not treat +9.9 WA/race as a planning constant. Doubling buffers remain about **−8 to −10 WA** (sprints) and **−34 to −35 WA** (distance).
4. **Matched banding helps; non-circular routing adds little.** On the same 18 outdoor pairs, unbanded mean CV MedAE is **4.64 s** and band `[800, 1000)` is **2.84 s**. The older 6.768 s → 2.838 s contrast mixed 24 unbanded pairs with 18 band pairs. Non-circular routing: **3.02 s → 2.97 s**, with 6 of 18 pairs beating pooled by more than 0.01 s. Men's band `[800, 1000)` 800↔1500 formulas are omitted; use full-population `1500=27.594+1.856×800`.
5. **NCAA external MedAPE 1.43% vs 2.39% used circular feature routes** and is an upper bound on the benefit of routing. Sprint pairs transfer cleanly; steeplechase / long-distance transfers remain weaker.
6. **Corrected steeplechase WA scoring** (see `new_steeplechase_data/`) is required for distance credibility; treat legacy Relays distance steeple points as superseded.

---

## 2. Results by research block

### RQ1 — Specialization & competitiveness (outdoor)

| Sub-question | Primary modules | Headline |
|--------------|-----------------|----------|
| RQ1A best event | `non_relays_findings`, `relays_findings`, `new_steeplechase_data` | 1500m modal; steeple ~3%; women 1500/5000 favor 5000 pairwise |
| RQ1B nationals top-8 | same | High bars in 800/1500/sprints; lower bars + higher clear-rates in many field/hurdles |
| RQ1C competitiveness | same | Material RQ1A≠RQ1C mismatch (esp. distance); steeple as opportunity event |

See `non_relays_findings/summaryFindings.md` and `improved_rq1_outputs/improvedFindings.md` for full tables. Prefer **new_steeplechase_data** for distance/steeple numbers.

### Indoor & indoor↔outdoor

`indoor_analysis` mirrors outdoor RQ1A structure indoors and studies opener WA relationships outdoor. See that module’s `summaryFindings.md` for discipline-specific indoor best-event patterns and interplay results.

### Volume / improvement

| Design | Module | Claim strength |
|--------|--------|----------------|
| Cross-sectional bins + Spearman | `number_of_events_question` | Descriptive; season-max minus first-date rises with race count even without improvement |
| Athlete×group FE + order-statistic checks | `causal_analysis` | +9.889 is descriptive; shuffle null ≈ +10.2; last−first and same-event excess are the smaller residual associations |

### Time models & external validation

| Layer | Module | Note |
|-------|--------|------|
| Matched banding / non-circular routing | `time_models` | 4.64→2.84 s banding; 3.02→2.97 s non-circular routing |
| External NCAA validation | `test_dataset_time_models` | Circular feature MedAPE 1.43% vs pooled 2.39% is an upper bound |

### Coaching narratives

`coaches_analysis` (and steeple-aware twin under `new_steeplechase_data/coaches_analysis/`) translates RQ1B/C into roster / scoring-focus guidance. Prefer the steeple-corrected coaches folder for distance.

---

## 3. Statistical practices (repo-wide)

| Practice | Where applied |
|----------|----------------|
| Bootstrap / cluster-bootstrap CIs | Causal FE β; dose–response; time-model MedAPE; volume bins |
| Wilcoxon (paired / signed-rank) | Causal volume contrast; external validation bias & feature-vs-pooled |
| Spearman ρ + *p* | Volume↔jump; pred↔actual in validation |
| Clopper–Pearson rate CIs | External validation tolerance hit rates |
| Event-pair / event-group stratification | Time models (seconds not pooled across 100m–5000m) |

Modules with dedicated `research/` (or equivalent) layers: `causal_analysis`, `number_of_events_question`, `indoor_analysis`, `relays_findings`, `new_steeplechase_data`, `time_models`, `test_dataset_time_models`, plus improved RQ1 statistical text under `non_relays_findings/improved_rq1_outputs/`.

---

## 4. Limitations (paper-facing)

1. **Observational volume effects** — season-max minus first-date gains rise with race count largely because the maximum of more draws is larger; shuffle and last−first checks are required before interpreting +9.9 WA/race.
2. **Nationals definition** — top-8 construction depends on prelim/final filtering rules; sensitivity analyses remain advisable.
3. **WA points as ability proxy** — nonlinear scoring and event-specific participation shape both specialization and thresholds. Dual-framing sensitivity (Purdy, Mercier 1999, VDOT) is reported in `scoring/output/`; Purdy/VDOT do not cover field events.
4. **Mercier 1999 vs modern tables** — scientific Mercier scores use the documented 1995–1998 linear reconstruction, not proprietary Mercier–Rioux tables.
5. **Small *n* in some pairs/bands** — especially steeple and external-validation distance pairs; report CIs, not point estimates alone.
6. **Distribution shift** — club-trained time models vs NCAA D1 external set; positive prediction bias is expected.
7. **Men’s external validation only so far** — `documents/women/` reserved; women’s external holdout not yet run.
7. **Non-independence** — same athletes appear in multiple pairs/bands; naive *p*-values can be optimistic.

---

## 5. How to reproduce

```bash
python main.py list
python main.py run non_relays_findings all
python main.py run new_steeplechase_data all
python main.py run causal_analysis all
python main.py run number_of_events_question research
python main.py run test_dataset_time_models all
```

Full re-runs can be slow (PDF scraping, large CSVs). Prefer `research` subcommands when only inferential layers need refreshing.
