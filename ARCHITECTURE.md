# System Architecture & Specification: `foramen-magnum-biometrics`

**Document Status:** Baseline Specification (Pre-Implementation)  
**Target Stack:** Python 3.10+, Scikit-learn, NumPy, Pandas, Matplotlib, Seaborn  
**Related Documents:** [`README.md`](./README.md) | [`V_MODEL_TEST_PLAN.md`](./V_MODEL_TEST_PLAN.md)

---

## 1. Architectural Goals & Design Principles

`foramen-magnum-biometrics` is architected as a modular, deterministic, and scientifically auditable machine learning system for cranial base biometric analysis. Every architectural decision enforces five core engineering principles:

1. **Strict Zero-Leakage Guarantee:** All data-dependent transformations (`StandardScaler`, `PCA`, `LDA`, and hyperparameter search) MUST be encapsulated inside Scikit-learn `Pipeline` objects and fitted exclusively on training folds during cross-validation.
2. **Deterministic Reproducibility:** Every stochastic component (data splitting, cross-validation shuffling, tie-breaking, probability calibration) MUST accept an explicit `random_state` seed propagated from a single configuration source.
3. **Domain-Grounded Feature Interpretability:** Extracted features preserve traceable mappings to classical forensic anthropology measurements (e.g., Basion–Opisthion length, transverse breadth, Radinsky and Teixeira area estimates) alongside computational contour and texture descriptors.
4. **Decoupled Processing Stages:** Image ingestion and biometric feature extraction are cleanly decoupled from tabular dimensionality reduction and classifier benchmarking via an explicit, versioned tabular schema contract.
5. **Testability by Construction:** Every module exposes pure or cleanly injectable interfaces so all four V-Model verification layers (Unit, Integration, System, Acceptance) can execute using deterministic synthetic fixtures without requiring restricted clinical/forensic imagery in CI.

---

## 2. System Architecture & ML Pipeline Diagrams

### 2.1 End-to-End Machine Learning Pipeline Architecture

The pipeline transforms raw cranial base images into calibrated biometric features and executes a controlled 6-way comparative study across dimensionality reduction techniques and classification algorithms.

```mermaid
flowchart TD
    subgraph L1["Layer 1: Ingestion & Feature Extraction"]
        A1["Cranial Base Image Repository (PNG / TIFF / DICOM-exported)"]
        A2["Image Preprocessing (Grayscale, Denoising, CLAHE, Scale Calibration)"]
        A3["Foramen Magnum Contour Segmentation & Mask QC"]
        A4["Feature Extractor (Craniometrics, Shape Geometry, Hu Moments, GLCM)"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph L2["Layer 2: Dataset Governance"]
        B1["Tabular Feature Matrix (Pandas DataFrame / NumPy float64)"]
        B2["Schema, Null & Class Balance Validator"]
        B3["Stratified k-Fold Outer Splitter"]
        A4 --> B1 --> B2 --> B3
    end

    subgraph L3["Layer 3: Fold-Isolated Experimental Pipelines (Scikit-learn)"]
        C1["StandardScaler (z-score normalization)"]
        C2A["Identity Pass-Through (Baseline)"]
        C2B["PCA (Unsupervised, >=95% Variance or Tuned k)"]
        C2C["LDA (Supervised, k <= min(d, C-1))"]
        C3A["KNN (k, weights, distance metric)"]
        C3B["SVM (Linear / RBF kernel, C, gamma)"]

        B3 --> C1
        C1 --> C2A
        C1 --> C2B
        C1 --> C2C

        C2A --> C3A
        C2A --> C3B
        C2B --> C3A
        C2B --> C3B
        C2C --> C3A
        C2C --> C3B
    end

    subgraph L4["Layer 4: Evaluation & Visual Reporting"]
        D1["Metric Aggregator (Accuracy, Balanced Acc, F1, Sensitivity, Specificity, ROC-AUC)"]
        D2["Confusion Matrix & Paired Statistical Comparator"]
        D3["Matplotlib / Seaborn Visualization Suite"]
        D4["Structured Experiment Report (CSV / JSON / PNG)"]

        C3A --> D1
        C3B --> D1
        D1 --> D2 --> D3 --> D4
    end
```

### 2.2 Modular Software Component Architecture

```mermaid
flowchart LR
    CLI["Experiment Runner / CLI Orchestrator"] --> CFG["Configuration & Seed Manager"]
    CLI --> ING["ingestion (Loader, Calibrator, Mask QC)"]
    ING --> FEAT["features (Morphometrics, Hu, GLCM)"]
    FEAT --> DATA["data_validation (Schema & Integrity Checks)"]
    DATA --> PIPE["pipeline (Scaler, PCA, LDA, KNN, SVM Factory)"]
    PIPE --> EVAL["evaluation (Nested Stratified CV, Confusion Matrix, Stats)"]
    EVAL --> VIZ["visualization (Matplotlib & Seaborn Plotters)"]
    VIZ --> REP["reports (Artifacts, Tables, Figures)"]
```

### 2.3 Leakage-Free Nested Cross-Validation Sequence

To avoid overfitting hyperparameters to validation folds and prevent feature scaling or PCA/LDA statistics from leaking into held-out samples, evaluation follows a strict nested cross-validation sequence:

```mermaid
sequenceDiagram
    autonumber
    participant Runner as Experiment Runner
    participant Splitter as Outer StratifiedKFold
    participant InnerCV as Inner GridSearchCV
    participant Pipe as Sklearn Pipeline (Scaler -> PCA/LDA -> KNN/SVM)
    participant Eval as Evaluation & Reporting Engine

    Runner->>Splitter: Split validated dataset (X, y) with fixed seed
    loop For each Outer Fold i in 1..K
        Splitter->>InnerCV: Provide X_train_i, y_train_i
        InnerCV->>Pipe: Fit Scaler + Reducer + Classifier on inner train folds
        Pipe-->>InnerCV: Validate on inner validation folds
        InnerCV-->>Runner: Return best_estimator_i & best_params_i
        Runner->>Pipe: Transform X_test_i (using train-fitted Scaler & Reducer)
        Pipe-->>Eval: Emit y_pred_i and y_proba_i for Outer Fold i
    end
    Eval->>Eval: Aggregate Out-of-Fold Confusion Matrix & CV Mean/Std Metrics
    Eval-->>Runner: Export Leaderboard, Statistical Tests & Matplotlib/Seaborn Figures
```

---

## 3. Subsystem & Data Contract Specifications

### 3.1 Image Ingestion & Preprocessing (`ingestion`)

- **Supported Inputs:** Standardized 2D inferior-view cranial base images (CT axial slices at the foramen magnum plane, dry-skull basal photographs, or radiographs) accompanied by a metadata manifest (`sample_id`, `image_path`, `scale_px_per_mm`, `label`).
- **Preprocessing Steps:**
  1. Convert RGB/RGBA imagery to single-channel grayscale (`uint8` or normalized `float32`).
  2. Apply edge-preserving denoising (Gaussian or median filtering) and Contrast Limited Adaptive Histogram Equalization (CLAHE) to standardize bone-margin visibility.
  3. Apply pixel-to-millimeter spatial calibration using `scale_px_per_mm`.
  4. Segment the foramen magnum aperture contour and perform automated Mask Quality Control (reject empty contours, degenerate polygons with `< 5` vertices, or anatomically implausible dimensions outside configurable physical bounds, e.g., diameter `< 10 mm` or `> 60 mm`).

### 3.2 Biometric Feature Extraction Engine (`features`)

The extraction module outputs a clean Pandas `DataFrame` (convertible to `numpy.ndarray` of dtype `float64`) conforming to the following feature contract:

| Feature Column | Type | Unit / Range | Mathematical / Domain Definition |
| :--- | :--- | :--- | :--- |
| `sample_id` | `str` | Unique ID | Primary identifier linking record to source image |
| `fml_mm` | `float64` | mm (`> 0`) | Anteroposterior diameter (Foramen Magnum Length, Basion–Opisthion) |
| `fmb_mm` | `float64` | mm (`> 0`) | Maximum transverse diameter (Foramen Magnum Breadth) |
| `fmi` | `float64` | % (`> 0`) | Foramen Magnum Index: $\text{FMI} = (\text{FMB} / \text{FML}) \times 100$ |
| `area_contour_mm2` | `float64` | $\text{mm}^2$ (`> 0`) | Calibrated polygon area enclosed by segmented FM contour |
| `area_radinsky_mm2` | `float64` | $\text{mm}^2$ (`> 0`) | Radinsky elliptical estimate: $A_R = \frac{1}{4} \pi \cdot \text{FML} \cdot \text{FMB}$ |
| `area_teixeira_mm2` | `float64` | $\text{mm}^2$ (`> 0`) | Teixeira circular estimate: $A_T = \pi \left(\frac{\text{FML} + \text{FMB}}{4}\right)^2$ |
| `perimeter_mm` | `float64` | mm (`> 0`) | Calibrated contour perimeter $P$ |
| `circularity` | `float64` | `(0, 1]` | Isoperimetric quotient: $4\pi A / P^2$ |
| `eccentricity` | `float64` | `[0, 1)` | Elliptical eccentricity derived from fitted major/minor axes |
| `solidity` | `float64` | `(0, 1]` | Ratio of contour area to convex hull area |
| `hu_1` .. `hu_7` | `float64` | Real | Log-transformed Hu invariant shape moments (`-sign(h) * log10(|h|)`) |
| `glcm_contrast` | `float64` | `>= 0` | Gray-Level Co-occurrence Matrix local intensity variation |
| `glcm_homogeneity` | `float64` | `[0, 1]` | GLCM closeness of element distribution to diagonal |
| `glcm_energy` | `float64` | `[0, 1]` | GLCM angular second moment square root |
| `glcm_correlation` | `float64` | `[-1, 1]` | GLCM linear dependency of gray levels |
| `label` | `int / str` | Categorical | Ground-truth target (Primary: `Female=0`, `Male=1`; Optional: Shape class) |

**Contract Invariants:**
- No `NaN`, `Inf`, or `-Inf` values permitted in the validated numeric feature matrix.
- Metadata columns (`sample_id`, `label`) MUST be separated before passing `X` into Scikit-learn pipelines.

### 3.3 Standardization & Dimensionality Reduction (`pipeline`)

1. **Feature Scaling (`StandardScaler`):**
   - Because KNN relies on Euclidean/Minkowski distances, SVM RBF kernels depend on squared Euclidean norms, and PCA maximizes variance, all numeric features MUST be standardized to zero mean and unit variance: $z_j = (x_j - \mu_j) / \sigma_j$.
2. **Principal Component Analysis (`PCA`):**
   - **Paradigm:** Unsupervised linear orthogonal transformation maximizing projected variance.
   - **Configuration:** Supports either variance-threshold selection (default `n_components=0.95`, retaining at least 95% cumulative explained variance) or discrete grid search over component counts $k \in \{2, 3, 5, 8, \dots\}$ bounded by $\min(n_{\text{train}}, d)$.
   - **Diagnostics:** Exports per-component explained variance ratio, cumulative variance curve (scree plot), and top feature loadings for anthropological interpretability.
3. **Linear Discriminant Analysis (`LinearDiscriminantAnalysis`):**
   - **Paradigm:** Supervised linear projection maximizing Fisher's between-class to within-class scatter ratio:
     $$J(W) = \frac{|W^T S_B W|}{|W^T S_W W|}$$
   - **Dimensionality Constraint:** Strictly bounded by $k \le \min(d, C - 1)$, where $d$ is feature count and $C$ is the number of classes.
     - For binary sex estimation ($C = 2$), `n_components = 1`.
     - For multi-class morphological classification ($C > 2$), `n_components` is configurable up to $\min(d, C - 1)$.
   - **Regularization Option:** Supports `solver="lsqr"` or `solver="eigen"` with `shrinkage="auto"` (Ledoit–Wolf shrinkage) to ensure numerical stability when forensic sample size $N$ is small relative to feature dimension $d$.

### 3.4 Classification Algorithms (`pipeline`)

1. **K-Nearest Neighbors (`KNeighborsClassifier`):**
   - **Search Space:**
     - `n_neighbors`: odd integers (e.g., `[3, 5, 7, 9, 11, 15]`) constrained strictly below inner-fold training sample count.
     - `weights`: `["uniform", "distance"]`.
     - `metric`: `["euclidean", "manhattan"]`.
2. **Support Vector Machine (`SVC`):**
   - **Search Space:**
     - `kernel`: `["linear", "rbf"]`.
     - `C`: logarithmic grid (e.g., `[0.1, 1.0, 10.0, 100.0]`).
     - `gamma`: `["scale", "auto", 0.01, 0.1]` (applicable to `rbf` kernel).
     - `class_weight`: `[None, "balanced"]` to handle minor class imbalances in osteological cohorts.
     - `probability=True` (with fixed `random_state`) to enable ROC-AUC computation and calibrated forensic posterior probability estimates.

### 3.5 Evaluation, Cross-Validation & Visualization (`evaluation`, `visualization`)

- **Cross-Validation Protocol:**
  - Primary: **Stratified 5-Fold or 10-Fold Cross-Validation** (configurable; default 5-Fold outer CV with 3-Fold or 5-Fold inner `GridSearchCV`), plus optional **Repeated Stratified k-Fold** for variance stability analysis.
- **Metrics Computed:**
  - **Confusion Matrix:** Aggregated out-of-fold matrix (`TN`, `FP`, `FN`, `TP` for binary; $C \times C$ for multi-class) plus row-normalized percentages.
  - **Classification Scores:** Accuracy, Balanced Accuracy, Precision, Recall (Sensitivity), Specificity ($\text{TN} / (\text{TN} + \text{FP})$), Macro/Weighted F1-Score, Matthews Correlation Coefficient (MCC), and ROC-AUC.
  - **Statistical Comparison:** Paired comparison across the 6 pipeline configurations (e.g., McNemar's test on out-of-fold predictions or paired Wilcoxon/t-test on CV fold metrics) to verify whether observed accuracy differences between `PCA/LDA` and `KNN/SVM` are statistically significant.
- **Visualization Suite (Matplotlib & Seaborn):**
  1. PCA Explained Variance & Cumulative Scree Plot.
  2. 2D PCA Subspace Projection Scatter Plot (colored by ground-truth class with confidence ellipses).
  3. LDA Discriminant Projection Plot (1D KDE/histogram for binary sex estimation; 2D scatter for multi-class).
  4. Annotated Confusion Matrix Heatmaps (raw counts + normalized percentages) for all 6 pipeline configurations.
  5. Multi-Model Overlaid ROC Curves with AUC and 95% confidence bands.
  6. Cross-Validation Performance Comparison Boxplots/Bar Charts across all 6 pipelines.

---

## 4. Use Case Specifications (`UC-01` to `UC-04`)

### UC-01: Cranial Base Image Ingestion & Morphometric Feature Extraction

| Attribute | Specification |
| :--- | :--- |
| **Use Case ID** | `UC-01` |
| **Title** | Cranial Base Image Ingestion & Morphometric Feature Extraction |
| **Primary Actor** | Forensic Anthropologist / Data Engineer |
| **Secondary System** | Image Preprocessing & Feature Extraction Engine |
| **Preconditions** | Raw cranial base image files and a metadata manifest (`sample_id`, `image_path`, `scale_px_per_mm`, `label`) exist in the configured input directory. |
| **Trigger** | User initiates the feature extraction workflow with a dataset configuration file. |
| **Main Success Scenario** | 1. System loads and validates the metadata manifest (verifies file existence, unique `sample_id`, valid numeric scale factors, and non-empty labels).<br>2. For each image, system executes grayscale conversion, denoising, CLAHE enhancement, and spatial calibration.<br>3. System segments the foramen magnum boundary and runs Mask Quality Control checks.<br>4. System extracts linear craniometrics (`FML`, `FMB`, `FMI`), contour/Radinsky/Teixeira areas, perimeter, circularity, eccentricity, solidity, Hu invariant moments, and GLCM texture descriptors.<br>5. System validates the assembled Pandas `DataFrame` against the feature schema contract (no `NaN`/`Inf`, positive physical measurements).<br>6. System persists the validated feature dataset (`features.csv`) and an extraction QC audit log (`extraction_qc.json`). |
| **Alternative & Exception Flows** | - **A1 (Corrupted/Missing Image):** System logs sample ID with error reason in QC audit log, skips sample safely without crashing the batch, and flags excluded count in summary.<br>- **A2 (Mask QC Failure):** If segmented contour area or diameter falls outside anatomical bounds, system marks sample as `QC_REJECTED` and excludes it from the clean dataset.<br>- **A3 (Pre-Extracted Tabular Mode):** If user supplies an existing validated osteometric CSV, system skips image segmentation and proceeds directly to schema validation (Step 5). |
| **Postconditions** | A schema-compliant, clean tabular biometric dataset and machine-readable QC audit report are persisted on disk. |

---

### UC-02: Feature Scaling & Dimensionality Reduction Analysis (PCA vs. LDA)

| Attribute | Specification |
| :--- | :--- |
| **Use Case ID** | `UC-02` |
| **Title** | Feature Scaling & Dimensionality Reduction Analysis (PCA vs. LDA) |
| **Primary Actor** | Machine Learning Researcher |
| **Secondary System** | Preprocessing, Dimensionality Reduction & Visualization Modules |
| **Preconditions** | A validated biometric feature dataset from `UC-01` is available with at least 2 distinct classes and sufficient samples per class. |
| **Trigger** | User executes dimensionality reduction profiling and diagnostic analysis. |
| **Main Success Scenario** | 1. System loads the validated feature matrix `X` and target vector `y`.<br>2. System applies `StandardScaler` to verify feature scale alignment.<br>3. System executes **PCA** diagnostic analysis, computing eigenvalues, explained variance ratios, cumulative variance curve, and feature loadings.<br>4. System executes **LDA** diagnostic analysis (strictly respecting $k \le \min(d, C - 1)$), computing linear discriminant projections and discriminant coefficients.<br>5. System generates and exports Matplotlib/Seaborn diagnostic visualizations: PCA scree plot, 2D PCA class projection, and LDA class separation density/scatter plot.<br>6. System persists numerical summaries (variance table, top contributing craniometric features) to the reports directory. |
| **Alternative & Exception Flows** | - **A1 (Invalid Requested LDA Components):** If configuration requests `n_components > min(d, C - 1)`, system raises a clear `ValueError` during configuration validation before fitting.<br>- **A2 (High Collinearity / Small-N Regime):** If within-class scatter matrix is near-singular, system applies configured Ledoit–Wolf shrinkage (`solver="lsqr"`, `shrinkage="auto"`) and logs the regularization notice.<br>- **A3 (Zero-Variance Feature):** System detects constant feature columns and warns or drops them prior to standardization to avoid division-by-zero artifacts. |
| **Postconditions** | PCA variance diagnostics, LDA separability diagnostics, feature loading tables, and exploratory visual plots are saved for scientific inspection. |

---

### UC-03: Comparative Model Training & Cross-Validated Benchmarking (KNN vs. SVM)

| Attribute | Specification |
| :--- | :--- |
| **Use Case ID** | `UC-03` |
| **Title** | Comparative Model Training & Cross-Validated Benchmarking (KNN vs. SVM) |
| **Primary Actor** | Machine Learning Researcher |
| **Secondary System** | Scikit-learn Pipeline Factory & Nested Cross-Validation Engine |
| **Preconditions** | Validated dataset from `UC-01` and experiment configuration (seed, outer/inner CV fold counts, hyperparameter grids for KNN and SVM) are provided. |
| **Trigger** | User launches the 6-pipeline comparative benchmark (`Baseline/PCA/LDA` × `KNN/SVM`). |
| **Main Success Scenario** | 1. System initializes deterministic RNG state (`random_state`) and constructs outer `StratifiedKFold` splits.<br>2. For each of the 6 pipeline configurations (`EXP-01` through `EXP-06`), system builds a leak-free Scikit-learn `Pipeline(scaler -> reducer -> classifier)`.<br>3. Inside each outer training fold, system runs inner `GridSearchCV` to tune hyperparameters (KNN `k`, weights, metric; SVM kernel, `C`, `gamma`; PCA `n_components`).<br>4. System evaluates the best inner pipeline on the unseen outer test fold, recording out-of-fold predictions, class probabilities, fold metrics, and best parameters.<br>5. System aggregates mean and standard deviation of CV metrics across all folds for every pipeline.<br>6. System executes paired statistical significance comparison between top-performing pipelines and persists serialized results and ranked leaderboard (`benchmark_results.csv`). |
| **Alternative & Exception Flows** | - **A1 (Insufficient Samples per Class for Requested K-Folds):** If smallest class count `< n_splits`, system halts cleanly with an actionable validation error recommending a valid maximum fold count.<br>- **A2 (KNN `k` Exceeds Inner Fold Size):** System automatically validates or prunes hyperparameter grid candidates where `n_neighbors >= inner_train_size` and records the adjustment.<br>- **A3 (SVM Convergence Warning):** System logs non-convergence warnings with pipeline ID and iteration budget for researcher review. |
| **Postconditions** | Unbiased nested cross-validation benchmarks, out-of-fold predictions, optimal hyperparameters, and statistical comparison metrics are stored for all 6 configurations. |

---

### UC-04: Diagnostic Evaluation, Confusion Matrix Generation & Forensic Reporting

| Attribute | Specification |
| :--- | :--- |
| **Use Case ID** | `UC-04` |
| **Title** | Diagnostic Evaluation, Confusion Matrix Generation & Forensic Reporting |
| **Primary Actor** | Forensic Specialist / Peer Reviewer |
| **Secondary System** | Evaluation & Matplotlib/Seaborn Reporting Engine |
| **Preconditions** | Out-of-fold predictions, probability estimates, and CV metrics from `UC-03` exist in the experiment run directory. |
| **Trigger** | User requests final diagnostic evaluation and visual report generation (triggered automatically at benchmark completion or on-demand from saved outputs). |
| **Main Success Scenario** | 1. System computes out-of-fold **Confusion Matrices** (raw counts and row-normalized rates) for each of the 6 pipelines.<br>2. System calculates comprehensive forensic classification metrics: Accuracy, Balanced Accuracy, Precision, Sensitivity (Recall), Specificity, F1-Score, MCC, and ROC-AUC.<br>3. System renders high-resolution (300 DPI) Matplotlib/Seaborn figures using a headless-safe backend (`Agg`): Confusion Matrix heatmaps, comparative ROC curves, and CV metric comparison boxplots.<br>4. System compiles an executive summary report (`evaluation_summary.md` / `metrics_summary.json`) identifying the optimal dimensionality reduction and classifier combination, along with error analysis of misclassified sample IDs.<br>5. System verifies all report artifacts are non-empty and properly indexed in the run manifest. |
| **Alternative & Exception Flows** | - **A1 (Multi-Class Evaluation Mode):** When target has $C > 2$ classes, system automatically switches ROC-AUC to One-vs-Rest (`ovr`, macro-averaged) and renders $C \times C$ confusion matrices.<br>- **A2 (Headless Server Execution):** System automatically configures Matplotlib to use non-interactive `Agg` backend so plotting succeeds in CI/CD and SSH environments without a display server. |
| **Postconditions** | Publication-ready confusion matrices, comparative plots, forensic error-analysis lists, and structured summary reports are available for review. |

---

## 5. Non-Functional Requirements (NFRs)

| ID | Category | Requirement | Target / Verification Criterion |
| :--- | :--- | :--- | :--- |
| `NFR-01` | **Reproducibility** | Identical inputs + configuration + `random_state` MUST produce identical results. | Bitwise or $\le 10^{-12}$ numeric tolerance across repeated runs. |
| `NFR-02` | **Leakage Integrity** | Zero information from test/validation folds may influence scaler, PCA, LDA, or grid search. | Verified by dedicated leakage-isolation integration tests. |
| `NFR-03` | **Performance** | Tabular 6-pipeline nested CV benchmark on typical forensic cohort ($N \le 1{,}000$, $d \le 30$) MUST complete swiftly. | End-to-end execution `< 60 seconds` on standard 4-core CPU. |
| `NFR-04` | **Auditability** | Every experiment run MUST record software versions, config hash, seed, excluded samples, and best hyperparameters. | Validated JSON manifest produced per run. |
| `NFR-05` | **Portability** | System MUST run identically on Windows, Linux, and headless CI environments. | Matplotlib `Agg` backend enforced; OS-agnostic `pathlib` paths. |

---

## 6. Architectural Decision Records (ADRs)

### ADR-001: Leakage Prevention via Scikit-learn `Pipeline` & Nested CV
- **Context:** Applying `StandardScaler`, `PCA`, or especially supervised `LDA` to the entire dataset before cross-validation introduces severe optimistic bias—particularly in small forensic skeletal cohorts ($N \approx 100\text{–}500$).
- **Decision:** Mandate that all scaling and dimensionality reduction steps reside strictly inside `sklearn.pipeline.Pipeline` objects evaluated via nested `StratifiedKFold` + `GridSearchCV`.
- **Consequence:** Slightly higher compute cost during nested CV, traded for scientifically valid, publishable, and bias-free generalization estimates.

### ADR-002: Dual Dimensionality Reduction Strategy (PCA vs. LDA)
- **Context:** Craniometric measurements (e.g., `FML`, `FMB`, `Radinsky Area`, `Teixeira Area`, `Perimeter`) exhibit strong multicollinearity.
- **Decision:** Evaluate both unsupervised **PCA** (variance preservation independent of class labels) and supervised **LDA** (maximizing Fisher class separability) alongside an unreduced baseline.
- **Consequence:** Allows rigorous empirical comparison of whether variance-based compression or class-discriminative projection yields better generalization for KNN and SVM on foramen magnum data.

### ADR-003: Classical Interpretable ML (KNN & SVM) Over End-to-End Deep Learning
- **Context:** Forensic osteological datasets are typically limited in sample size ($N \approx 80\text{–}600$ skulls) and require high medico-legal explainability.
- **Decision:** Use explicit morphometric/shape/texture feature extraction coupled with classical **KNN** (non-parametric local geometry) and **SVM** (maximum-margin / kernel hyperplane) models.
- **Consequence:** Strong small-sample generalization, low overfitting risk, direct traceability to established forensic anthropology landmarks, and fast CPU-only execution.
