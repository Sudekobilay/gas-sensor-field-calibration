# Field Calibration of Low-Cost Gas Sensors Using Artificial Neural Networks

This repository contains the software infrastructure for an academic project
on the field calibration of low-cost gas sensors. The project is being
developed for the YZM517 Artificial Neural Networks course.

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

## Current Status

- The target gas has not been finalized.
- The experimental protocol and chronological split boundaries have not been
  finalized.
- The technical infrastructure is in place, but final scientific experiment
  results are not yet available.
- Existing models and metrics must not be interpreted as scientific performance
  results.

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

```text
YSA-Projesi/
|-- Kaynak_Kodlar/
|   |-- data/
|   |-- preprocessing/
|   |-- models/
|   |-- training/
|   |-- metrics/
|   |-- experiments/       # Empty
|   |-- pipeline.py
|   `-- evaluation.py
|-- Testler/
|-- Veri_Seti/
|   |-- raw/AirQualityUCI.xlsx
|   `-- processed/         # Empty
|-- Deney_Sonuclari/
|   |-- metrics/           # Empty
|   `-- plots/             # Empty
|-- Arastirma/
|-- Rapor/                 # Empty
|-- requirements.txt
|-- requirements-dev.txt
|-- pyproject.toml
`-- README.md
```

The main module groups are:

- `data/`: loading, time parsing, validation, target/feature preparation, and
  chronological splitting.
- `preprocessing/`: imputation and scaling fitted on training data.
- `models/` and `training/`: the shared regressor interface, Linear Regression,
  MLP architecture, and their training methods.
- `metrics/`, `pipeline.py`, and `evaluation.py`: regression metrics, data-flow
  integration, test-set evaluation, comparison, and result artifacts.
- `Testler/`: unit and integration tests.

## System Architecture

### Data Pipeline

```mermaid
flowchart LR
    A["run_pipeline"] --> B["Load"] --> C["Validate"]
    C --> D["Prepare and split"] --> E["Fit preprocessing on train"]
    E --> F["Transform partitions"] --> G["PipelineResult"]
```

The caller supplies the target, features, chronological boundaries, and
preprocessing settings. `run_pipeline()` returns the prepared and transformed
partitions; it does not train a model.

### Model Training and Evaluation

```mermaid
flowchart LR
    A["PipelineResult"] --> B["Caller selects model"]
    B --> C["LinearRegression.fit"]
    B --> D["MLP.fit"]
    A -. "Optional validation" .-> D
    C --> E["Fitted model"]
    D --> E
    A --> F["Evaluate on test"]
    E --> F --> G["Metrics and results"]
    G --> H["Figures, files, or comparison"]
```

Models are fitted with training data. For MLP, optional validation data supports
loss monitoring and early stopping, but does not contribute to gradient
updates. Test data is not used to fit preprocessing or train a model; it is
reserved for evaluation.

## Python Support and Installation

The project is currently developed and tested with Python 3.13.3. Python 3.12
is configured as the Ruff target version, but runtime compatibility with Python
3.12 has not been independently verified. The project does not currently
declare a `project.requires-python` field in `pyproject.toml`.

In Windows PowerShell, create and activate a virtual environment, then install
the development dependencies (which include the runtime dependencies):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### PyTorch CPU Installation

The requirements file specifies a PyTorch version range but does not select a
CPU-specific wheel. If a CPU-only build is needed, select the appropriate
operating system, package manager, Python version, and CPU option on the
[official PyTorch installation page](https://pytorch.org/get-started/locally/).
The installation source for the project's previously used `2.15.0+cpu` build
could not be confirmed from the available package metadata, so identical
reinstallation of that build is not guaranteed by this repository.

To check whether the installed build includes CUDA support:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

For a CPU-only build, `torch.version.cuda` should be `None`. The value of
`torch.cuda.is_available()` alone does not identify the build type.

## Tests and Lint

Run the test suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest Testler -q
```

Run Ruff using the project configuration:

```powershell
.\.venv\Scripts\ruff.exe check .
```

## Dependencies

`requirements.txt` lists the direct runtime dependencies: NumPy, pandas,
scikit-learn, PyTorch, Matplotlib, and openpyxl. `requirements-dev.txt` includes
those runtime dependencies together with pytest and Ruff. `pytz` is optional
and only enables an additional test for rejecting pytz time-zone objects; it is
not required at runtime.
