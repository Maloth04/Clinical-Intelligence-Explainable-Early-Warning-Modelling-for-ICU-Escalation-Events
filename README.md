<div align="center">

# Clinical Intelligence

**Calibrated, explainable early warning of ICU escalation events.**
A reproducible research pipeline with honest evaluation, tested serving and simulated drift monitoring.

![Status](https://img.shields.io/badge/status-pre--implementation-orange)
![Use](https://img.shields.io/badge/use-research%20only-blue)
![Clinical](https://img.shields.io/badge/clinical%20use-not%20permitted-red)
![Reporting](https://img.shields.io/badge/reporting-TRIPOD%2BAI-informational)
![Licence](https://img.shields.io/badge/licence-to%20be%20decided-lightgrey)

[Research question](#research-question) · [Hypotheses](#hypotheses) · [Quick start](#quick-start) · [Architecture](#architecture) · [Data access](#data-access) · [Limitations](#limitations) · [Roadmap](#roadmap)

</div>

> [!WARNING]
> **Research prototype. Not a medical device. Not for clinical use.**
> Nothing here has been validated for patient care. No claim of clinical benefit is made.

---

## Overview

Early-warning models usually report discrimination and stop. This project asks a harder question on public ICU data:

> **Does a calibrated XGBoost model predict ICU escalation events within 4 h better than NEWS2 and better than a model that sees only *measurement patterns*, and do its SHAP explanations reflect what the model actually uses?**

Clinical records carry signal in *when and what clinicians choose to measure*. A model can look accurate partly because it reads clinician attention rather than physiology. This repository measures that directly with a **behaviour-only baseline**, tests explanations for **faithfulness** and not just stability, and wraps the result in a tested, versioned service.

**What is new, and what is not.** The contribution is a pre-specified comparison against the behaviour-only baseline, a faithfulness test for explanations, and a reproducible implementation. The models and explanation methods are not new.

| | |
|---|---|
| **Task** | Predict a composite escalation event at 4 h and 8 h horizons |
| **Endpoint** | Vasopressor initiation, invasive mechanical ventilation, or cardiac arrest |
| **Development data** | MIMIC-IV (credentialed) |
| **External validation** | eICU-CRD, **conditional** on obtaining enough events |
| **Models** | NEWS2 (reconstructed), behaviour-only model, XGBoost, GRU (optional) |
| **Stack** | Python, scikit-learn, XGBoost, SHAP, PyTorch, FastAPI, Streamlit, MLflow, Evidently, Docker, GitHub Actions |

## Project status

> [!NOTE]
> This table is the source of truth for what exists. Do not assume a feature works unless it is marked **Done**.

| Component | Tier | Status |
|---|---|---|
| Repository scaffold, CI, configs, docs templates | 1 | Done |
| Windowing, patient-level and temporal splits, leakage guard (with tests) | 1 | Done |
| FastAPI and dashboard skeletons | 1 | Skeleton only |
| Metrics, patient-clustered bootstrap, decision curves, event counts (tested on synthetic data) | 1 | Done |
| Endpoint mapping (item ids from documentation, not yet checked against data) | 1 | Documented, unvalidated |
| Data extraction pipeline | 1 | Planned |
| NEWS2, behaviour-only and XGBoost baselines | 1 | Planned |
| Calibration and decision curve analysis | 1 | Planned |
| SHAP stability and faithfulness tests | 1 | Planned |
| Trained model served through the API | 1 | Planned |
| Dashboard risk list and per-patient view | 1 | Planned |
| Simulated drift monitoring | 1 | Planned |
| Model card, governance note, limitations | 1 | Templates only |
| GRU comparison | 1 (optional) | Cut if schedule slips |
| External validation on eICU | Conditional | Gated on data access |
| Chest X-ray demonstration | Optional | Separate folder, no scientific claims |

**Results:** none yet. This section is filled only after the protocol is frozen and the analysis is complete.

## Research question

In adult ICU stays, does a calibrated XGBoost model predict escalation events within 4 h better than NEWS2 and a behaviour-only model, and do its SHAP explanations reflect what the model uses?

## Hypotheses

The primary metric is **AUROC at 4 h on the temporal test split**. Hypotheses, thresholds and the primary metric are frozen in a dated commit before that split is evaluated.

| ID | Claim | Smallest meaningful effect | Decision rule |
|---|---|---|---|
| **P1** (primary) | XGBoost beats the behaviour-only model at 4 h | ΔAUROC 0.02 | 95% patient-clustered bootstrap interval excludes 0 and the point estimate is at least 0.02 |
| **P2** | After recalibration, XGBoost is calibrated on the temporal test split | Slope 0.8 to 1.2 (pragmatic convention) | Slope point estimate in range; intercept and interval always reported |
| **P3** | The model relies materially on measurement-pattern features | ΔAUROC 0.02 | Retraining without those features lowers AUROC by at least 0.02, interval excluding 0 |
| **P4** (conditional) | The advantage over NEWS2 persists on eICU without recalibration | ΔAUROC 0.02 | Tested only if the data gate is passed; otherwise reported as *not tested* |

Secondary outcomes, not used to claim success: 8 h results, AUPRC, decision curves, subgroups, SHAP stability.

## Quick start

> [!IMPORTANT]
> These commands describe the **intended** interface. They work only once the matching component is marked **Done** in [Project status](#project-status).

**Demo (no credentialed data needed).** Requires Docker and Docker Compose.

```bash
git clone https://github.com/<your-account>/clinical-intelligence.git
cd clinical-intelligence
docker compose up
```

This starts the API and dashboard with a **toy model trained on open demo or synthetic data**. It illustrates the software, not the research findings. The open demo datasets are far too small to produce meaningful metrics, so this repository never reports performance from them.

<details>
<summary><b>Reproduce the full analysis (requires your own credentialed access)</b></summary>

<br>

```bash
make install          # pinned dependencies
# edit configs/local.yaml: data paths and dataset versions only; never commit it
make data             # cohorts and splits
make test-leakage     # patient-level and temporal leakage tests
python scripts/event_counts.py windows.csv --labels label_4h label_8h   # events per split
make train            # train and calibrate
make evaluate         # metrics, calibration, utility, explanation tests
```

All runs use fixed seeds and are tracked in MLflow. Pin dataset versions explicitly: unversioned MIMIC-IV BigQuery aliases now resolve to a newer release than v2.2, which silently changes results.

</details>

## Architecture

```mermaid
flowchart TD
    A["Restricted data<br/>MIMIC-IV, eICU-CRD"] --> P
    D["Open demo data<br/>CI and tutorials"] --> P
    P["Pipeline<br/>extract, clean, window, leakage checks, features"] --> M
    M["Models<br/>NEWS2, behaviour-only, XGBoost, optional GRU<br/>plus calibration"] --> X
    X["Explainability<br/>SHAP stability and faithfulness tests"] --> S
    S["Serving<br/>FastAPI: predict, explain, health, model-info"] --> V
    S --> O
    V["Dashboard<br/>Streamlit"]
    O["Monitoring<br/>MLflow, Evidently on simulated shift"]
```

<details>
<summary><b>Repository structure</b></summary>

<br>

```text
clinical-intelligence/
├── .github/
│   ├── workflows/ci.yml          # lint, tests, container build
│   ├── ISSUE_TEMPLATE/
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/
│   ├── default.yaml              # seeds, windows, splits, pinned dataset version
│   ├── local.example.yaml        # copy to local.yaml (git-ignored)
│   ├── endpoint_mapping.yaml
│   └── features/feature_groups.yaml
├── data/                         # git-ignored; raw, interim, processed
├── dashboard/                    # Streamlit app
├── docs/
│   ├── protocol.md               # frozen hypotheses, cohort, splits, open items
│   ├── endpoint_mapping.md
│   ├── step1_findings.md         # verified claims, corrections, open decisions
│   ├── references.md             # checked references
│   ├── model_card.md
│   ├── data_governance.md
│   └── limitations.md
├── evaluation/                   # notes; code lives in src/clinical_intelligence/evaluation
├── imaging/                      # optional separate demonstration
├── examples/synthetic_demo.py    # end-to-end demo on SYNTHETIC data (not findings)
├── notebooks/                    # drift simulation (planned)
├── scripts/event_counts.py       # event counts per split, horizon, subgroup on your own data
├── src/clinical_intelligence/
│   ├── data/                     # windowing and splits (implemented), extraction (planned)
│   ├── features/                 # feature-group registry
│   ├── models/                   # baselines, XGBoost, calibration (planned)
│   ├── evaluation/               # metrics, clustered bootstrap, decision curves, counts
│   ├── explain/                  # SHAP, stability, faithfulness (planned)
│   ├── serving/                  # FastAPI skeleton
│   └── monitoring/               # drift on simulated shift (planned)
├── tests/                        # leakage, splits, windowing, registry, API
├── CONTRIBUTING.md
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── README.md
```

</details>

## Study design

### Endpoint

A **composite escalation event**. This is an escalation of treatment, not "deterioration" in general, and it partly reflects clinician decisions.

| Component | MIMIC-IV | eICU-CRD | Mapping risk |
|---|---|---|---|
| Vasopressor initiation | Infusion records for a fixed drug list | Infusion-drug records, free-text names | Drug naming and start times differ |
| Invasive ventilation | Procedure and charted ventilator records | Respiratory care and charting tables | Capture differs; invasive and non-invasive can be conflated |
| Cardiac arrest | Needs a timed source; diagnosis codes alone carry no event time | Diagnosis entries with an offset | Event time and completeness differ |

Full mappings: `docs/endpoint_mapping.md`.

### Cohort, windows and splits

- Adult ICU stays of at least 24 h; first event only.
- Features from [t − 24 h, t); outcome in (t, t + H] for H = 4 h and 8 h.
- A window is eligible only if no endpoint component occurred earlier in the stay. The cohort conditions on survival to the landmark time.
- Death without escalation is a non-event in the primary analysis; a sensitivity analysis uses escalation or in-hospital death.
- **Patient-level split** on the patient identifier (`subject_id`, `uniquepid`), never by stay, admission or window.
- **Temporal test split:** MIMIC-IV dates are shifted per patient, with one `anchor_year_group` per patient, so each stay gets a calendar-year *range*. Stays certainly on or after a cutoff year are test; patients with stays on both sides, or with ambiguous stays, are excluded and counted.
- Events are counted per split, horizon and subgroup before the protocol is frozen. Validation needs at least 100 events and preferably 200, and a precision-based sample-size calculation is run. If the temporal test split falls short, the primary analysis falls back to the patient-level test split and the temporal result is exploratory.

### Models

| Model | Purpose |
|---|---|
| NEWS2 (reconstructed) | Clinical baseline, designed for ward patients and expected to saturate in ICU data; saturation is reported |
| Behaviour-only model | Uses only what was measured, how recently and how often. Quantifies signal that is clinician attention rather than physiology |
| XGBoost | Main model |
| GRU | Optional; reported as a negative result or cut |

Hyperparameters are tuned on the validation split only. The test split is touched once. Recalibration (Platt or isotonic) is fitted on the validation split.

## Evaluation

| Area | Methods |
|---|---|
| Primary | AUROC at 4 h, temporal test split, XGBoost against behaviour-only (P1) |
| Discrimination | AUROC at 8 h, AUPRC, sensitivity and specificity at stated operating points |
| Calibration | Slope, intercept, Brier score, reliability plots, before and after recalibration (P2) |
| Utility | Decision curve analysis over a threshold range fixed in advance; net benefit is for anticipating escalation, not for improving outcomes |
| Inference | Patient-clustered bootstrap, 2,000 resamples, paired for model differences |
| Competing risk | Sensitivity analysis with escalation or in-hospital death as the endpoint |
| Subgroups | Age, sex, care unit: descriptive only, with event counts and intervals. No fairness conclusion either way |
| Robustness | Simulated missingness and distribution shift; degradation is expected and reported |
| Explanation | Stability and faithfulness tests; P3 |
| External | eICU without recalibration, then with, only if the data gate is passed (P4) |

Reporting follows **TRIPOD+AI**; risk of bias is assessed against **PROBAST+AI**.

<details>
<summary><b>Explainability: stability and faithfulness</b></summary>

<br>

- **Stability:** rank correlation of SHAP attributions across bootstrap resamples and sites. Pre-specified convention: median Spearman ρ of at least 0.70. Stability shows consistency, not correctness.
- **Faithfulness**, tested three ways: (1) retrain without measurement-pattern features and report the AUROC change; (2) mask the top-k SHAP features per window and compare the drop with masking k random features; (3) report the share of absolute SHAP mass per feature group.
- Attributions are also grouped by clinical system, because correlated predictors make single-feature attributions unreliable.
- The interface says **model drivers**, never clinical causes, and flags when a top driver is a measurement pattern.

</details>

<details>
<summary><b>API, dashboard and monitoring</b></summary>

<br>

| Endpoint | Purpose |
|---|---|
| `/predict` | Calibrated risk for a prepared feature window |
| `/explain` | Model drivers for a prediction |
| `/health` | Service status |
| `/model-info` | Model version, training data, intended use |

- **Dashboard (Streamlit):** patient list ordered by estimated risk; per-patient risk, uncertainty interval, model drivers and NEWS2 comparison. The accept, dismiss and comment control is a **UI illustration only**; no clinician evaluation is performed.
- **Monitoring (Evidently):** drift on inputs and missingness, and calibration drift, demonstrated by a notebook that injects missingness and distribution shift. This is **simulated** monitoring, not production monitoring.
- **Alert rule:** a threshold on calibrated risk with a refractory period per stay. Lead time is reported only if the window stride allows continuous-time measurement.

</details>

## Data access

| Dataset | Use | Access |
|---|---|---|
| MIMIC-IV (pinned version, for example v2.2) | Development | Credentialed via PhysioNet. Never committed here |
| eICU-CRD | External validation | Credentialed via PhysioNet. Used only if enough events are available |
| MIMIC-IV Demo, eICU Demo | CI, smoke tests, tutorials | Openly licensed |

> [!CAUTION]
> Never post patient-level data in issues, pull requests or chat tools. Credentialed data and anything derived from it at row level stay outside this repository and outside third-party language-model services.

Weights, SHAP background samples, feature statistics and example payloads derived from credentialed data are **not published** unless the data-use agreement has been checked. The public container ships a toy model.

## Testing and CI

```bash
make lint     # ruff
make test     # pytest: unit, leakage, API contract, smoke test on demo data
```

- **Leakage tests** fail if any patient identifier appears in more than one split.
- **API contract tests** check schemas and `/model-info`.
- **Smoke test** runs the pipeline end to end on demo data.
- **GitHub Actions** runs linting, tests and a container build on every push.

## Limitations

- The endpoint is a treatment escalation, so labels partly reflect clinician decisions.
- A substantial share of model signal may come from measurement patterns rather than physiology; the behaviour-only baseline and faithfulness tests exist to quantify this.
- Deaths without escalation are non-events in the primary analysis (a competing-risk limitation).
- Subgroup analyses are likely underpowered; no fairness conclusion can be drawn.
- Data are retrospective and from a small number of US centres.
- External validity is untested unless the eICU gate is passed.

**Intended use:** research and education on explainable early-warning modelling.
**Not intended for:** clinical decision-making, triage or diagnosis.
**Regulation:** decision-support software can fall under EU medical-device rules, and the EU AI Act treats many healthcare AI systems as high risk. This prototype makes no compliance claim.

Full documents: [`docs/model_card.md`](docs/model_card.md) · [`docs/data_governance.md`](docs/data_governance.md) · [`docs/limitations.md`](docs/limitations.md)

## Roadmap

| Weeks | Deliverable | Gate |
|---|---|---|
| 1–2 | Skeleton, config, ported pipeline, endpoint mapping, event counts, leakage tests | Pipeline runs on demo data; protocol frozen; **eICU decision** |
| 3–4 | Baselines and calibration | Metrics table and reliability plots |
| 5 | SHAP stability and faithfulness; GRU if time allows | GRU cut if it stalls |
| 6 | API, Docker, tests, CI | `docker compose up` works on demo data |
| 7 | Dashboard | Tier 1 feature-complete |
| 8 | Simulated drift monitoring | Notebook shows monitors responding |
| 9 | Temporal-test analysis, competing risk, subgroups, external validation if gated in | Results frozen |
| 10 | Model card, governance note, limitations, technical report | Documentation complete |
| 11 | Buffer; optional imaging demonstration only if every earlier gate is met | |
| 12 | Demo video, clean-up, release | Release |

**Cut order if the schedule slips:** the optional imaging demonstration, then the GRU, then subgroup analyses. Tests, calibration, the limitations document and the intended-use note are never cut. External validation is either gated in at week 2 or declared out of scope.

## Contributing

Issues and questions about the code are welcome. Please keep contributions within the research and education scope above, and never include patient-level data.

## Citation and licence

- **Citation:** to be added with the technical report. Until then, cite this repository by URL and commit hash.
- **Licence:** to be decided before first release. Check data-use agreements before releasing anything derived from credentialed data.

## Acknowledgements

This work uses data from MIMIC-IV and eICU-CRD, made available through PhysioNet. Users of those datasets must hold their own credentialed access and comply with the corresponding data-use agreements.
