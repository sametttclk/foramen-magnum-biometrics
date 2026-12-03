# V-Model Verification & Validation Test Plan: `foramen-magnum-biometrics`

**Document Status:** Baseline QA Specification (Pre-Implementation)  
**Methodology:** V-Model (Verification & Validation aligned with ML Engineering Integrity)  
**Test Framework:** `pytest`, `pytest-cov`, deterministic synthetic fixtures  
**Related Documents:** [`README.md`](./README.md) | [`ARCHITECTURE.md`](./ARCHITECTURE.md)

---

## 1. V-Model Verification & Validation Strategy

To guarantee both software correctness and scientific validity in forensic machine learning, `foramen-magnum-biometrics` adopts the **V-Model** lifecycle. Every specification artifact on the left branch maps directly to a concrete test level on the right branch, ensuring defects—especially silent ML flaws such as **data leakage**, **dimensionality boundary errors**, **class stratification drift**, and **non-determinism**—are caught systematically.

```mermaid
flowchart TB
    subgraph LEFT["Specification & Design (Verification Inputs)"]
        direction TB
        R1["Requirements & Use Cases (UC-01 .. UC-04, NFRs)"]
        R2["System Architecture & ML Pipeline Design"]
        R3["Subsystem & Data Contract Design"]
        R4["Module & Algorithm Specifications"]
        R1 --> R2 --> R3 --> R4
    end

    IMP["Implementation Phase (Python / Scikit-learn Source Code)"]

    subgraph RIGHT["Testing & Validation (Verification Outputs)"]
        direction TB
        T4["Unit Testing (UT-01 .. UT-08)"]
        T3["Integration Testing (IT-01 .. IT-06)"]
        T2["System Testing (ST-01 .. ST-05)"]
        T1["Acceptance Testing (AT-01 .. AT-04)"]
        T4 --> T3 --> T2 --> T1
    end

    R4 --> IMP --> T4

    R1 -. "Validates" .-> T1
    R2 -. "Verifies" .-> T2
    R3 -. "Verifies" .-> T3
    R4 -. "Verifies" .-> T4
```

### Verification vs. Validation Distinction
- **Verification (Unit, Integration, System):** *"Are we building the ML pipeline right?"* — Confirms mathematical accuracy of morphometric formulas, fold-isolated PCA/LDA fitting, confusion matrix conservation, and deterministic reproducibility.
- **Validation (Acceptance):** *"Are we building the right forensic biometrics system?"* — Confirms end-to-end fulfillment of `UC-01` through `UC-04` for forensic anthropologists and ML researchers.

---

## 2. Test Levels, Scope & Entry/Exit Criteria

| Test Level | Linked Spec Phase | Scope & Focus | Entry Criteria | Exit Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **Unit Testing (`UT`)** | Module & Algorithm Specs | Pure functions: craniometric formulas (`FMI`, Radinsky, Teixeira, circularity), Hu moments, schema validator, scaler/PCA/LDA guards, metric calculations. | Module interfaces implemented and lint-clean. | 100% `UT` pass rate; $\ge 90\%$ line coverage on core modules. |
| **Integration Testing (`IT`)** | Subsystem & Interface Contracts | Cross-module handoffs: `ingestion -> features`, `features -> Pipeline`, **data leakage guard**, `GridSearchCV` fold isolation, plot artifact generation. | All `UT` passing; synthetic fixture generators ready. | 100% `IT` pass rate; zero leakage violations detected. |
| **System Testing (`ST`)** | System Architecture & NFRs | Full 6-pipeline benchmark (`EXP-01..06`), multi-class mode, seed determinism, runtime SLA (`< 60s`), corrupted input resilience, headless plotting. | All `IT` passing; CLI/runner integrated. | 100% `ST` pass rate; all `NFR-01..05` targets satisfied. |
| **Acceptance Testing (`AT`)** | Use Cases `UC-01..04` | Stakeholder workflow validation covering image extraction, PCA/LDA diagnostics, KNN vs. SVM benchmarking, and forensic reporting. | All `ST` passing; sample dataset & report templates finalized. | 100% `AT` pass rate; formal sign-off on `UC-01..04`. |

---

## 3. Detailed Test Case Specifications

### 3.1 Unit Test Cases (`UT`)

| Test ID | Target Module | Test Objective | Input / Synthetic Fixture | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| `UT-01` | `features` | Verify classical craniometric equations (`FMI`, Radinsky Area, Teixeira Area). | Known synthetic ellipse with `FML = 36.0 mm`, `FMB = 30.0 mm`. | `FMI == 83.3333 ± 1e-4`; `area_radinsky == 848.2300 ± 1e-4`; `area_teixeira == 855.2986 ± 1e-4`. |
| `UT-02` | `features` | Verify geometric contour invariants (`circularity`, `eccentricity`, `solidity`). | Binary mask of perfect circle ($r = 50\text{ px}$) vs. elongated ellipse ($a = 60, b = 30$). | Circle yields `circularity ≈ 1.0`, `eccentricity ≈ 0.0`, `solidity ≈ 1.0`; ellipse yields `circularity < 0.90`, `eccentricity ≈ 0.866`. |
| `UT-03` | `features` | Verify rotation & scale invariance of log-transformed Hu moments. | Synthetic foramen magnum mask rotated by $45^\circ$ and scaled by $1.5\times$. | First 4 Hu moments match original within defined numerical tolerance (`abs diff < 0.15`). |
| `UT-04` | `data_validation` | Verify feature schema enforcement rejects invalid data. | DataFrames containing (a) `NaN`, (b) `Inf`, (c) negative `fml_mm`, (d) missing required column. | Validator raises explicit `SchemaValidationError` detailing exact offending column and row indices. |
| `UT-05` | `pipeline` | Verify **PCA** cumulative variance retention threshold. | Correlated 15-feature synthetic Gaussian matrix with `n_components=0.95`. | Transformed feature count $k \le 15$ and `sum(explained_variance_ratio_) >= 0.95`. |
| `UT-06` | `pipeline` | Verify **LDA** component bound enforcement ($k \le \min(d, C - 1)$). | Binary dataset ($C=2, d=15$) requesting `n_components=2`; multi-class ($C=4$) requesting `n_components=3`. | Binary with `k=2` raises explicit `ValueError`; multi-class with `k=3` succeeds and outputs shape `(N, 3)`. |
| `UT-07` | `evaluation` | Verify **Confusion Matrix** conservation and forensic metric formulas. | Known ground truth `y_true` and `y_pred` with fixed `TP=40, TN=35, FP=5, FN=10`. | `TP+TN+FP+FN == 90`; `Sensitivity == 0.8000`; `Specificity == 0.8750`; `Precision == 0.8889`; `Accuracy == 0.8333`. |
| `UT-08` | `ingestion` | Verify Mask QC rejects degenerate or anatomically impossible contours. | Blank black image, tiny noise speck (`diameter = 1 mm`), oversized border contour (`diameter = 95 mm`). | Each invalid image is flagged `QC_REJECTED` with structured reason code; no unhandled exceptions. |

---

### 3.2 Integration Test Cases (`IT`)

| Test ID | Integrated Subsystems | Test Objective | Test Scenario & Fixtures | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| `IT-01` | `ingestion` + `features` + `data_validation` | End-to-end synthetic image batch to validated Pandas `DataFrame`. | Batch of 20 synthetic calibrated cranial-base masks (10 large/male-like, 10 compact/female-like) + 2 corrupted images. | Output `features.csv` has exactly 20 valid rows passing schema validation; `extraction_qc.json` logs 2 excluded samples. |
| `IT-02` | `pipeline` + `evaluation` | **Zero Data Leakage Guard (Scaler, PCA, LDA).** | Spy/wrapper around `StandardScaler`, `PCA`, and `LDA` inside `StratifiedKFold` verifying exact sample indices passed to `.fit()` vs `.transform()`. | `.fit()` is invoked **exclusively** on `train_idx` per fold; zero overlap between `fit` indices and `test_idx`. |
| `IT-03` | `evaluation` (`StratifiedKFold`) | Verify class ratio preservation across all outer and inner folds. | Imbalanced dataset (70% Class 0, 30% Class 1; $N=100$, $k=5$). | Every outer fold test split contains exact 14 Class 0 and 6 Class 1 samples (`±1` tolerance for non-divisible sizes). |
| `IT-04` | `pipeline` (`GridSearchCV`) | Verify dynamic KNN `n_neighbors` and SVM `kernel` hyperparameter selection inside nested CV. | Linearly separable synthetic dataset vs. concentric non-linear (RBF) dataset across all 6 pipelines. | `GridSearchCV` completes without error; records valid `best_params_` per fold; respects `n_neighbors < inner_train_size`. |
| `IT-05` | `pipeline` + `evaluation` | Verify **LDA shrinkage stability** under high-collinearity small-N regime. | Dataset with $N=40$, $d=20$ containing linearly dependent columns (`fmb_mm` duplicated with tiny noise). | Pipeline with `solver="lsqr", shrinkage="auto"` fits cleanly without `LinAlgError` or `NaN` probabilities. |
| `IT-06` | `evaluation` + `visualization` | Verify Matplotlib/Seaborn artifact rendering under headless `Agg` backend. | Pass completed mock benchmark results to visualization engine with `MPLBACKEND=Agg`. | Generates non-empty, valid PNG files (`> 5 KB` each) for PCA scree plot, 2D projection, LDA density, 6 confusion matrices, and ROC curves. |

---

### 3.3 System Test Cases (`ST`)

| Test ID | Target NFR / Architecture Scope | Test Objective | Test Scenario | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| `ST-01` | Full 6-Pipeline Execution | Run complete `EXP-01`..`EXP-06` benchmark end-to-end from synthetic image directory to final report. | Invoke full pipeline runner on 120-sample synthetic binary dataset (`Male`/`Female`) with 5-fold outer CV. | Exit code `0`; `benchmark_results.csv`, `evaluation_summary.md`, `manifest.json`, and all figures generated with valid metrics in `[0, 1]`. |
| `ST-02` | `NFR-01` (Reproducibility) | Verify strict seed determinism across independent processes. | Execute `ST-01` twice in separate processes with identical config and `random_state=42`. | Out-of-fold predictions and confusion matrices are 100% identical; floating-point metrics match within `1e-12`. |
| `ST-03` | `NFR-03` (Performance SLA) | Verify execution latency within CPU time budget. | Run full 6-pipeline nested CV benchmark on $N=500, d=22$ synthetic cohort on standard CPU. | Total wall-clock runtime `< 60 seconds`; peak memory footprint `< 1 GB`. |
| `ST-04` | Multi-Class Extension | Verify pipeline generalization to multi-class foramen magnum morphology ($C=4$). | 160-sample 4-class synthetic dataset (`Oval`, `Round`, `Tetragonal`, `Pentagonal`). | LDA utilizes up to `C - 1 = 3` components; $4 \times 4$ confusion matrices and macro OvR ROC-AUC compute cleanly. |
| `ST-05` | `NFR-04` & `NFR-05` (Auditability & Portability) | Verify run manifest completeness and OS-agnostic paths. | Inspect generated `manifest.json` after full run. | Manifest includes Python version, Scikit-learn/NumPy/Pandas versions, config SHA-256 hash, random seed, sample counts, and relative/portable paths. |

---

### 3.4 Acceptance Test Cases (`AT`)

| Test ID | Linked Use Case | Stakeholder Validation Criterion | Validation Procedure | Pass Criterion |
| :--- | :--- | :--- | :--- | :--- |
| `AT-01` | `UC-01` | Forensic Anthropologist can ingest raw cranial base images and obtain an auditable morphometric table. | Run extraction on labeled synthetic/reference image batch including deliberate defective images; inspect CSV and QC log. | Clean feature table contains all required craniometric, contour, Hu, and GLCM columns with calibrated mm units; defective images clearly audited. |
| `AT-02` | `UC-02` | ML Researcher can inspect PCA variance retention and LDA class separability before/alongside modeling. | Run dimensionality reduction profiling; inspect variance table, feature loadings, PCA scree/scatter plots, and LDA projection plots. | Scree plot clearly marks 95% variance threshold; loadings identify top anatomical drivers; LDA visualization displays clear class distributions without boundary errors. |
| `AT-03` | `UC-03` | ML Researcher receives unbiased, statistically comparable benchmarks for `KNN` vs. `SVM` across `Baseline`, `PCA`, and `LDA`. | Run 6-pipeline nested CV benchmark; verify leaderboard ranking, fold mean ± std metrics, optimal hyperparameters, and paired significance output. | All 6 pipelines evaluated on identical outer splits with zero leakage; clearly distinguishable performance on discriminative synthetic cohorts (`ROC-AUC > 0.85` on separable test data). |
| `AT-04` | `UC-04` | Forensic Reviewer can interpret model errors via annotated Confusion Matrices and executive reporting. | Review generated `evaluation_summary.md`, confusion matrix heatmaps, ROC curves, and misclassified sample ID table. | Heatmaps display both raw counts and row-normalized percentages; sensitivity, specificity, F1, and MCC are clearly reported alongside traceable misclassified IDs. |

---

## 4. Bidirectional Requirements Traceability Matrix (RTM)

Every use case and non-functional requirement is bidirectionally traced to architectural modules and V-Model test cases:

| Requirement / UC | Architecture Module(s) | Unit Tests (`UT`) | Integration Tests (`IT`) | System Tests (`ST`) | Acceptance Tests (`AT`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `UC-01` (Image Ingestion & Feature Extraction) | `ingestion`, `features`, `data_validation` | `UT-01`, `UT-02`, `UT-03`, `UT-04`, `UT-08` | `IT-01` | `ST-01` | `AT-01` |
| `UC-02` (Scaling, PCA & LDA Analysis) | `pipeline`, `visualization` | `UT-05`, `UT-06` | `IT-02`, `IT-05`, `IT-06` | `ST-01`, `ST-04` | `AT-02` |
| `UC-03` (KNN vs. SVM Nested CV Benchmark) | `pipeline`, `evaluation` | `UT-05`, `UT-06`, `UT-07` | `IT-02`, `IT-03`, `IT-04`, `IT-05` | `ST-01`, `ST-02`, `ST-03`, `ST-04` | `AT-03` |
| `UC-04` (Confusion Matrix & Forensic Reporting) | `evaluation`, `visualization`, `reports` | `UT-07` | `IT-06` | `ST-01`, `ST-04`, `ST-05` | `AT-04` |
| `NFR-01` (Reproducibility) | `configs`, `pipeline`, `evaluation` | `UT-05`, `UT-06` | `IT-03`, `IT-04` | `ST-02` | `AT-03` |
| `NFR-02` (Zero Data Leakage) | `pipeline`, `evaluation` | `UT-05`, `UT-06` | `IT-02` | `ST-01` | `AT-03` |
| `NFR-03` (CPU Runtime Performance) | Full Pipeline | — | — | `ST-03` | `AT-03` |
| `NFR-04` (Forensic Auditability) | `ingestion`, `reports` | `UT-04`, `UT-08` | `IT-01` | `ST-05` | `AT-01`, `AT-04` |
| `NFR-05` (Cross-Platform / Headless Portability) | `visualization`, `ingestion` | — | `IT-06` | `ST-05` | `AT-04` |

---

## 5. Test Data Strategy, Environment & Quality Gates

### 5.1 Synthetic Test Fixtures (CI-Safe Strategy)
Because real forensic skeletal and cranial CT datasets are subject to bioethical access restrictions and cannot be committed to version control, automated test suites MUST rely on deterministic synthetic generators:
- **Synthetic Foramen Magnum Mask Generator:** Procedurally renders calibrated grayscale cranial-base ellipses/polygons with controlled `FML`, `FMB`, rotation, Gaussian noise, and simulated sexual dimorphism distributions (e.g., realistic mean offsets matching published forensic anthropology literature).
- **Synthetic Tabular Cohort Generators:** Generates controlled binary ($C=2$) and multi-class ($C=4$) correlated feature matrices with known ground-truth linear vs. non-linear decision boundaries to validate PCA compression, LDA separability, and KNN/SVM behavior.

### 5.2 Quality Gates (Pre-Merge CI Policy)
When implementation begins, a pull request may only merge if all of the following gates pass:
1. **Unit & Integration Gate:** 100% pass rate on `UT-01..08` and `IT-01..06`.
2. **Code Coverage Gate:** $\ge 90\%$ line coverage across `src/fm_biometrics/`.
3. **ML Integrity Gate:** Zero failures in `IT-02` (Zero Data Leakage), `UT-06` (LDA Bounds), and `ST-02` (Deterministic Reproducibility).
4. **Artifact & Headless Gate:** `IT-06` succeeds under `MPLBACKEND=Agg` without display dependencies.

### 5.3 Defect Severity Classification

| Severity | Definition | Example in `foramen-magnum-biometrics` | Release Action |
| :--- | :--- | :--- | :--- |
| **P0 — Critical (Scientific/Integrity Blocker)** | Corrupts scientific validity, causes data leakage, or crashes pipeline. | Fitting `PCA`/`LDA`/`StandardScaler` before CV split; wrong confusion matrix orientation; non-reproducible CV results. | Immediate release blocker; hotfix required before any merge. |
| **P1 — Major** | Breaks a primary use case flow or NFR target. | `GridSearchCV` fails on small cohort; runtime exceeds 60s SLA; missing ROC-AUC figure. | Must be resolved before milestone sign-off. |
| **P2 — Minor** | Non-blocking formatting, warning, or cosmetic visualization issue. | Overlapping legend labels on Seaborn heatmap; minor log formatting inconsistency. | Scheduled for next sprint/polish pass. |
