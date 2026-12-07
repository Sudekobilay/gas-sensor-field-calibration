# Field Calibration of Low-Cost Gas Sensors Using Artificial Neural Networks

This repository contains the software infrastructure for an academic project on
the field calibration of low-cost gas sensors. The project is being developed
for the YZM517 Artificial Neural Networks course.

## Project Overview

Low-cost metal-oxide gas sensor responses can be affected by cross-sensitivities,
environmental conditions, and changes over time. This project provides an
infrastructure for studying how sensor responses can be used to estimate
concentrations measured by a reference gas analyzer.

The repository includes data loading and validation, chronological data
preparation and splitting, train-fitted preprocessing, Linear Regression and
MLP model infrastructure, regression metrics, and evaluation tools. These
software components do not establish scientific model performance or show that
one model is superior.

## Current Scientific Status

- The target gas has not been finalized.
- The experimental protocol and chronological split boundaries have not been
  finalized.
- The technical infrastructure is in place, but final scientific experiment
  results are not yet available.
- Existing models and metrics must not be interpreted as scientific performance
  results.

## Project Status

- [x] Data loading and validation infrastructure
- [x] Chronological data splitting and preprocessing
- [x] Linear Regression and MLP infrastructure
- [x] Regression metrics and evaluation tools
- [ ] Finalize the target gas and experimental protocol
- [ ] Conduct the scientific experiments
- [ ] Analyze and report the experimental results

## Dataset and Attribution

The project uses the Air Quality dataset from the UCI Machine Learning
Repository. The working workbook is
[AirQualityUCI.xlsx](Veri_Seti/raw/AirQualityUCI.xlsx).

The dataset contains hourly sensor responses and reference gas measurements.
The value `-200` is a missing-measurement sentinel, not a measured
concentration.

**Dataset citation**

> Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository.
> [DOI: 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)

Please follow the dataset's official attribution and license terms. Sensor
response variables and reference gas concentrations are different measurement
types and should not be treated as interchangeable.

## Project Structure

The tree below lists the main project files and the responsibilities of the
implemented modules. Empty directories are marked explicitly.

    YSA-Projesi/
    ├── README.md
    ├── requirements.txt
    ├── requirements-dev.txt
    ├── pyproject.toml
    ├── Arastirma/                         # Dataset and literature notes
    ├── Veri_Seti/
    │   ├── raw/AirQualityUCI.xlsx         # Working source workbook
    │   └── processed/                     # Empty
    ├── Kaynak_Kodlar/
    │   ├── data/
    │   │   ├── loader.py                  # Workbook loading and schema
    │   │   ├── time_utils.py              # Shared date/time parsing
    │   │   ├── validator.py               # Dataset validation report
    │   │   ├── preparation.py             # Target/features and missingness
    │   │   └── splitting.py               # Chronological partitions
    │   ├── preprocessing/preprocessing.py # Train-fitted imputation/scaling
    │   ├── models/
    │   │   ├── base.py                    # Shared regressor contract
    │   │   ├── linear_regression.py        # Least-squares regressor
    │   │   └── mlp.py                     # PyTorch MLP architecture
    │   ├── training/trainers.py           # Least-squares and Torch trainers
    │   ├── metrics/metrics.py             # Regression metrics
    │   ├── pipeline.py                    # Data/preprocessing integration
    │   ├── evaluation.py                  # Test evaluation and artifacts
    │   └── experiments/                   # Empty
    ├── Testler/                            # Unit and integration tests
    ├── Deney_Sonuclari/
    │   ├── metrics/                       # Empty
    │   └── plots/                         # Empty
    └── Rapor/                              # Empty

## System Architecture

### Data Preparation

```mermaid
flowchart TD
    A["run_pipeline"] --> B["load_dataset"] --> C["validate_dataset"]
    C --> D["prepare_dataset"] --> E["split_dataset"]
    E --> F["Preprocessor.fit(train.X)"] --> G["Transform all partitions"]
    G --> H["PipelineResult"]
```

The caller provides the target, features, split boundaries, and preprocessing
settings. Preprocessing is fitted on training data, then applied to each
partition.

### Training and Evaluation

```mermaid
flowchart TD
    A["PipelineResult"] --> B["Caller selects model"]
    B --> C["LinearRegression.fit"]
    B --> D["MLP.fit"]
    A -. "Optional validation" .-> D
    C --> E["Fitted model"]
    D --> E
    A --> F["evaluate_model: test partition"]
    E --> F --> G["Metrics and EvaluationResult"]
    G --> H["Figures, saved results, or comparison"]
```

The caller trains the selected model using training data. For MLP, validation is
optional and is used for loss monitoring and early stopping, not gradient
updates. `run_pipeline()` does not train models; test data is used neither to fit
preprocessing nor to train a model, and is reserved for evaluation.
