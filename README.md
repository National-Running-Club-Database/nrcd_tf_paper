# Cursor AI Track Paper

Reproducible analyses for a *Journal of Sports Sciences* manuscript on meet strategy, competition volume, and performance prediction in collegiate club track & field using the National Running Club Database (NRCD).

Paper-facing results live in the analysis modules. Outdated circular formulas and unmatched banding claims have been archived or revised.

**Primary metric:** World Athletics points. Purdy, Mercier, and VDOT remain available for agreement checks. WA–Mercier best-event agreement is 82.6%; WA–Purdy is 81.7%.

Shared library: [`scoring/`](scoring/). Companion XC work: *Faster Results From A Smarter Schedule* (PDF in this repo).

## Quick start

```bash
# create / use project venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# list modules
python main.py

# enrich CSVs with VDOT / Purdy / Mercier columns
python main.py enrich-scores

# RQ1A best-event agreement across the four metrics
python main.py compare-metrics

# run one module
python main.py run test_dataset_time_models
python main.py run causal_analysis research
python main.py run non_relays_findings all
```

Each analysis folder has the same interface:

```text
<module>/
  main.py              # CLI entry (default: all)
  README.md            # methods + how to run
  summaryFindings.md   # results narrative with real numbers
```

## Analysis modules (pipeline order)

| Module | Role |
|--------|------|
| [scoring](scoring/) | Shared WA / VDOT / Purdy / Mercier library + CSV enrichment + cross-metric compare |
| [non_relays_findings](non_relays_findings/) | Outdoor RQ1A/B/C + RQ3 (individual events; `--metric`) |
| [relays_findings](relays_findings/) | Same RQs with relays; shared data helpers for time models |
| [new_steeplechase_data](new_steeplechase_data/) | **Canonical** distance/steeple WA re-run + FI models |
| [indoor_analysis](indoor_analysis/) | Indoor RQ1A, point-band/FI models, indoor↔outdoor interplay |
| [number_of_events_question](number_of_events_question/) | Competition volume vs seasonal point jump (`--metric`); order-statistic checks |
| [causal_analysis](causal_analysis/) | Within-athlete FE volume association, read with shuffle / last−first checks |
| [time_models](time_models/) | Cross-event time models, matched point bands, non-circular feature routing |
| [test_dataset_time_models](test_dataset_time_models/) | External NCAA validation; circular feature MedAPE is an upper bound |
| [coaches_analysis](coaches_analysis/) | Coach-facing nationals strategy narratives |
| [preliminary_findings](preliminary_findings/) | Curated presentation copies (not runnable) |

Master question plan: [researchQuestions.md](researchQuestions.md)  
Project-wide results synthesis: [summaryFindings.md](summaryFindings.md)

## Research standards used in this repo

Across quantitative modules we emphasize:

- **Uncertainty** — bootstrap / cluster-bootstrap 95% CIs; Clopper–Pearson for rates where used
- **Hypothesis tests** — Wilcoxon, Spearman, paired comparisons (not point estimates alone)
- **Commensurate metrics** — percent error for cross-event time models; WA as the paper currency, with Purdy / Mercier / VDOT agreement checks
- **Design honesty** — season-max volume slopes are descriptive; shuffle and last−first checks show much of the +9.9 WA/race association is an order-statistic artifact
- **External validation** — club-fit models tested on dated NCAA D1 marks (`test_dataset_time_models`)

Template module (snake_case layout + full inferential suite): `test_dataset_time_models/`.

## Naming note

Analysis folders use **snake_case** (`relays_findings/`, `causal_analysis/`, `time_models/point_bands_time_models/`). Canonical feature-importance code lives under `time_models/point_bands_time_models/feature_importance_point_band_time_models/`, with steeple-aware copies under `new_steeplechase_data/`. Copeland appendix charts live in `relays_findings/copeland_scores/`. Volume order-statistic checks live in `causal_analysis/order_statistic_checks/`.

## Dependencies

See [requirements.txt](requirements.txt). Primary stack: pandas, numpy, scipy, matplotlib, pdfplumber.
