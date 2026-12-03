# Foramen Magnum Biometrics

[![Status](https://img.shields.io/badge/Phase-Specification%20%26%20Documentation-blue)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)]()
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)]()
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)]()
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Engineering-150458?logo=pandas&logoColor=white)]()
[![Testing](https://img.shields.io/badge/QA-V--Model%20Test%20Plan-2ea44f)]()

An end-to-end **Machine Learning & Forensic Biometrics** framework for extracting morphometric and image-based features from cranial base **Foramen Magnum** imagery, optimizing feature spaces via **PCA** and **LDA** dimensionality reduction, and rigorously benchmarking **K-Nearest Neighbors (KNN)** and **Support Vector Machine (SVM)** classifiers.

> **Repository Status:** Specification and Architecture Phase. No source code has been implemented yet. This repository currently defines the complete system specification, ML pipeline architecture, use cases (`UC-01` through `UC-04`), and V-Model verification and validation strategy.

---

## Table of Contents

- [1. Scientific & Forensic Motivation](#1-scientific--forensic-motivation)
- [2. Project Scope & Capabilities](#2-project-scope--capabilities)
- [3. End-to-End Machine Learning Pipeline](#3-end-to-end-machine-learning-pipeline)
- [4. Experimental Design Matrix](#4-experimental-design-matrix)
- [5. Feature Engineering Overview](#5-feature-engineering-overview)
- [6. Technology Stack](#6-technology-stack)
- [7. Use Cases Overview (UC-01 to UC-04)](#7-use-cases-overview-uc-01-to-uc-04)
- [8. Planned Repository Structure](#8-planned-repository-structure)
- [9. Documentation Map](#9-documentation-map)
- [10. Ethical & Forensic Disclaimer](#10-ethical--forensic-disclaimer)

---

## 1. Scientific & Forensic Motivation

In forensic medicine, bioarchaeology, and physical anthropology, establishing a biological profile (most notably **sex estimation** and **morphological classification**) from fragmented skeletal remains is a critical analytical challenge. Severe trauma, thermal damage, or post-mortem degradation frequently compromises conventional skeletal indicators such as the pelvis or long bones.

The **foramen magnum** (*os occipitale*, cranial base) occupies a structurally protected anatomical position at the base of the skull and often remains intact even in severely damaged remains. Numerous osteometric and radiographic studies have demonstrated statistically significant **sexual dimorphism** and shape variation in its dimensions, area, contour geometry, and structural proportions.

`foramen-magnum-biometrics` translates these anatomical markers into a reproducible, leakage-free machine learning benchmarking system that evaluates how unsupervised (**PCA**) and supervised (**LDA**) dimensionality reduction affect the discriminative performance of non-parametric (**KNN**) and margin-based (**SVM**) classifiers.

---

## 2. Project Scope & Capabilities

- **Cranial Base Image Feature Extraction:** Automated preprocessing, calibration, contour segmentation, and extraction of craniometric (linear/area), shape-invariant (Hu moments, circularity, eccentricity), and texture descriptors from foramen magnum images.
- **Leakage-Free Feature Optimization:** Strict fold-isolated standardization (`StandardScaler`) and dimensionality reduction using **Principal Component Analysis (PCA)** and **Linear Discriminant Analysis (LDA)** encapsulated within Scikit-learn `Pipeline` objects.
- **Comparative Classification Benchmark:** Systematic head-to-head evaluation of **KNN** and **SVM** (Linear and RBF kernels) across raw standardized features, PCA-reduced subspaces, and LDA-projected discriminant spaces.
- **Statistical Validation & Model Selection:** Nested **Stratified k-Fold Cross-Validation** with `GridSearchCV` hyperparameter optimization to prevent optimistic bias on small-to-medium forensic cohorts.
- **Forensic Visual Analytics:** Publication-ready visualizations generated with **Matplotlib** and **Seaborn**, including PCA scree plots, 2D subspace scatter projections, LDA class separation distributions, annotated **Confusion Matrices**, ROC-AUC curves, and cross-validation metric boxplots.

---

## 3. End-to-End Machine Learning Pipeline

The system operates as a deterministic, six-stage analytical pipeline designed to guarantee zero data leakage between training and evaluation folds.

```mermaid
flowchart LR
    A["Cranial Base Imagery (CT / Radiograph / Osteometric Photos)"] --> B["Image Preprocessing & FM Segmentation"]
    B --> C["Biometric Feature Extraction (Morphometrics, Hu Moments, Texture)"]
    C --> D["Structured Dataset Validation (Pandas / NumPy)"]
    D --> E["Stratified k-Fold Cross-Validation Split"]

    subgraph CV["Fold-Isolated Scikit-learn Pipeline (Zero Data Leakage)"]
        direction TB
        F["StandardScaler (Fit on Train Fold Only)"]
        F --> G1["Baseline (No Reduction)"]
        F --> G2["PCA (Unsupervised Variance Retention)"]
        F --> G3["LDA (Supervised Fisher Discriminant)"]
        G1 --> H1["KNN Classifier (GridSearchCV)"]
        G1 --> H2["SVM Classifier (Linear / RBF)"]
        G2 --> H1
        G2 --> H2
        G3 --> H1
        G3 --> H2
    end

    E --> F
    H1 --> I["Evaluation Engine (CV Metrics, Confusion Matrix, ROC-AUC)"]
    H2 --> I
    I --> J["Reporting & Visualization (Matplotlib / Seaborn Artifacts)"]
```

For detailed architectural layers, sequence diagrams, and mathematical data contracts, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## 4. Experimental Design Matrix

To isolate the contribution of dimensionality reduction and classifier geometry, the benchmark systematically evaluates **6 primary pipeline configurations**:

| Experiment ID | Scaling | Dimensionality Reduction | Classifier | Primary Analytical Goal |
| :--- | :--- | :--- | :--- | :--- |
| `EXP-01` | `StandardScaler` | None (Baseline) | **KNN** | Establish distance-based baseline in full feature space |
| `EXP-02` | `StandardScaler` | None (Baseline) | **SVM** | Establish maximum-margin baseline in full feature space |
| `EXP-03` | `StandardScaler` | **PCA** | **KNN** | Assess mitigation of curse of dimensionality & collinearity |
| `EXP-04` | `StandardScaler` | **PCA** | **SVM** | Assess noise filtering and variance compression on margin geometry |
| `EXP-05` | `StandardScaler` | **LDA** | **KNN** | Evaluate nearest-neighbor performance in maximally separated class space |
| `EXP-06` | `StandardScaler` | **LDA** | **SVM** | Evaluate margin-based separation on Fisher-projected discriminants |

> **Mathematical Note on LDA Dimensionality:** For binary forensic sex estimation ($C = 2$ classes: Male vs. Female), LDA projects features onto at most $\min(d, C - 1) = 1$ linear discriminant axis. When extended to multi-class foramen magnum shape taxonomy (e.g., oval, round, egg, tetragonal, pentagonal, hexagonal, irregular; $C > 2$), LDA supports up to $\min(d, C - 1)$ components.

---

## 5. Feature Engineering Overview

Extracted biometric features are organized into three complementary domains to capture both classical forensic anthropology measurements and computational image morphology:

| Feature Group | Representative Features | Forensic / Analytical Significance |
| :--- | :--- | :--- |
| **Linear Craniometrics** | Anteroposterior Length (`FML`), Transverse Breadth (`FMB`), Foramen Magnum Index (`FMI = FMB / FML * 100`) | Standardized anthropological landmarks (Basion–Opisthion and maximum transverse axis) |
| **Area & Contour Geometry** | Pixel-calibrated Area (`mm²`), Radinsky Area, Teixeira Area, Perimeter, Circularity, Eccentricity, Solidity | Quantifies cranial base opening size and deviation from ideal circular/elliptical geometry |
| **Image Shape & Texture** | 7 Hu Invariant Moments (`hu_1..hu_7`), GLCM Contrast, Homogeneity, Energy, Correlation | Captures rotation/scale-invariant contour signatures and bone-margin micro-texture |

---

## 6. Technology Stack

| Layer | Planned Technology | Role in System |
| :--- | :--- | :--- |
| **Core Language** | Python 3.10+ | Primary implementation language |
| **Machine Learning** | `scikit-learn` | `Pipeline`, `StandardScaler`, `PCA`, `LinearDiscriminantAnalysis`, `KNeighborsClassifier`, `SVC`, `StratifiedKFold`, `GridSearchCV`, metrics |
| **Numerical Computing** | `numpy` | Vectorized array algebra, distance & matrix operations, deterministic RNG seeding |
| **Data Engineering** | `pandas` | Tabular feature datasets, schema validation, experiment leaderboard aggregation |
| **Visualization** | `matplotlib`, `seaborn` | Confusion matrix heatmaps, PCA/LDA subspace plots, ROC curves, CV metric distributions |
| **Image Processing** | `opencv-python` / `scikit-image` | Image normalization, contour detection, morphometric & texture feature extraction |
| **Verification & QA** | `pytest`, `pytest-cov` | Automated execution of Unit, Integration, System, and Acceptance tests per V-Model plan |

---

## 7. Use Cases Overview (UC-01 to UC-04)

The system's functional scope is formally specified through four end-to-end use cases (full specifications with actors, flows, exceptions, and acceptance criteria are documented in [`ARCHITECTURE.md`](./ARCHITECTURE.md#4-use-case-specifications-uc-01-to-uc-04)):

| Use Case ID | Title | Primary Actor | Core Outcome |
| :--- | :--- | :--- | :--- |
| **UC-01** | Cranial Base Image Ingestion & Morphometric Feature Extraction | Forensic Anthropologist / Data Engineer | Validated, scale-calibrated tabular biometric dataset exported as clean feature matrix |
| **UC-02** | Feature Scaling & Dimensionality Reduction Analysis (PCA vs. LDA) | ML Researcher | Standardized feature embeddings, explained variance diagnostics, and class-separability projections |
| **UC-03** | Comparative Model Training & Cross-Validated Benchmarking (KNN vs. SVM) | ML Researcher | Nested Stratified k-Fold CV benchmarks and tuned pipelines across all 6 experimental configurations |
| **UC-04** | Diagnostic Evaluation, Confusion Matrix Generation & Forensic Reporting | Forensic Specialist / Reviewer | Annotated Confusion Matrices, ROC-AUC/F1/Specificity reports, and Matplotlib/Seaborn visual summaries |

---

## 8. Planned Repository Structure

The target directory layout defined for the upcoming implementation phase:

```text
foramen-magnum-biometrics/
├── README.md                     # Project overview, scope, and pipeline summary (this file)
├── ARCHITECTURE.md               # System design, data contracts, Mermaid diagrams, and UC-01..04
├── V_MODEL_TEST_PLAN.md          # V-Model verification & validation plan, test cases, and RTM
├── configs/                      # (Planned) YAML experiment & hyperparameter configurations
├── data/                         # (Planned) Local data staging (raw images, extracted CSVs - gitignored)
├── src/                          # (Planned) Modular Python source package
│   └── fm_biometrics/
│       ├── ingestion/            # Image loading, calibration, and QC validation
│       ├── features/             # Morphometric, Hu moment, and texture extractors
│       ├── pipeline/             # Scikit-learn Pipeline builders (Scaler + PCA/LDA + KNN/SVM)
│       ├── evaluation/           # Stratified CV, Confusion Matrix, statistical comparisons
│       └── visualization/        # Matplotlib/Seaborn diagnostic plot generators
├── tests/                        # (Planned) Pytest suites mapped to UT, IT, ST, and AT levels
└── reports/                      # (Planned) Generated experiment metrics, confusion matrices, and figures
```

---

## 9. Documentation Map

- **[`ARCHITECTURE.md`](./ARCHITECTURE.md):** Detailed system architecture, component interaction diagrams, cross-validation sequence flows, feature schema contracts, formal use cases (`UC-01` through `UC-04`), non-functional requirements, and Architectural Decision Records (ADRs).
- **[`V_MODEL_TEST_PLAN.md`](./V_MODEL_TEST_PLAN.md):** Complete V-Model Quality Assurance plan covering Unit (`UT`), Integration (`IT`), System (`ST`), and Acceptance (`AT`) test specifications, ML-specific data leakage & determinism test protocols, and a bidirectional Requirements Traceability Matrix (RTM).

---

## 10. Ethical & Forensic Disclaimer

This system is designed strictly for **academic research, educational benchmarking, and forensic decision support**. Any skeletal or cranial CT/radiographic dataset used with this software must be ethically sourced, fully anonymized, and compliant with applicable institutional review board (IRB) and bioethical standards. Automated machine learning predictions should never replace holistic evaluation by a certified forensic anthropologist or medico-legal expert.
