# Field Calibration of Low-Cost Gas Sensors Using Artificial Neural Networks

This repository contains the software infrastructure for an academic project
on the field calibration of low-cost gas sensors. The project is being
developed for the YZM517 Artificial Neural Networks course.

## Project Overview

Low-cost metal-oxide gas sensor responses are affected by cross-sensitivities,
environmental conditions and changes over time. This project estimates the
**benzene concentration measured by a reference analyzer, `C6H6(GT)` (µg/m³)**,
from the responses of the UCI Air Quality multisensor device, and compares
neural-network calibration models with simple baselines under a leakage-aware,
chronological protocol. The reference study is De Vito et al. (2008).

## Scientific Scope and Protocol (fixed)

| Item | Decision |
|---|---|
| Dataset | UCI Air Quality, `Veri_Seti/raw/AirQualityUCI.xlsx` (9,357 hourly rows, `-200` = missing) |
| Target | `C6H6(GT)`, µg/m³ |
| Inputs (main experiments) | `PT08.S1(CO)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH` |
| Excluded inputs | `PT08.S2(NMHC)` (deterministic relation with `C6H6(GT)` in this dataset), all `(GT)` reference columns, `AH`, target lags |
| Split | Chronological: train 2004-03-10 18:00 → 2004-10-30, validation → 2005-01-01, test → 2005-04-05 (exclusive), 48 h embargo between partitions |
| Preprocessing | Mean imputation + standard scaling, fitted on training rows only |
| Metrics | MAE, MSE, RMSE, R², Bias, Spearman, MRE, STD_RE, MAPE |

Validation data is used only for early stopping and RBF model selection; the
test partition is never used for fitting or selection.

## Experiments

| ID | Question | Code | Results |
|---|---|---|---|
| D0 | Data audit | `Kaynak_Kodlar/data/audit.py` | `Arastirma/05_D0_Denetim_Raporu.md` |
| D2 | Six models on a common test set (LR, MLP-Adam, MLP-LM, RBF, LSTM, GRU) | `d2_experiments.py` | `Deney_Sonuclari/D2_Ortak/` (`d2_uci_seed42_20261211`: seed 42; `d2_uci_5seed_20261215`: seeds 42, 1, 2, 3, 4) |
| D3 | Effect of training duration (1/2/4/8 weeks) | `d3_d4_analysis.py` | `Deney_Sonuclari/D3_Tegitim_Suresi/` |
| D4 | Monthly test error | `d3_d4_analysis.py` | `Deney_Sonuclari/D4_Aylik_Performans/` |
| E1 | Target scaling + clipping negative predictions at zero | `ek_deneyler.py` | `Deney_Sonuclari/Ek_Deneyler/ek_20261215/e1_*` |
| D1 | Paper-protocol control: 5-tanh RPROP MLP, with/without `PT08.S2`, random 3-fold CV vs chronological test | `ek_deneyler.py` | `Deney_Sonuclari/Ek_Deneyler/ek_20261215/d1_*` |
| FRAPPE | Can FRAPPE serve as independent external validation? (No) | — | `Deney_Sonuclari/FRAPPE_Bagimsiz_Dogrulama/` |

D1 rows that use `PT08.S2` or random cross-validation are **control results**
that illustrate leakage and optimistic evaluation; they are not valid estimates
of field calibration performance. `D2_Ortak/d2_uci_seed42_20261210*`,
`Deney_Sonuclari/metrics`, `Deney_Sonuclari/plots` and
`Deney_Sonuclari/comparisons` are earlier development runs kept for traceability.

## Reproducing the Experiments

Run from the repository root after installation (see below). Every command
writes to a new directory and refuses to overwrite existing results.

```powershell
python run_experiments.py d2 --seeds 42 1 2 3 4 --run-id d2_yeni   # ~1 h on CPU
python run_experiments.py d3 --seed 42 --run-id d3_yeni
python run_experiments.py d4 --d2-run d2_uci_seed42_20261211 --run-id d4_yeni
python -m Kaynak_Kodlar.ek_deneyler --run-id ek_yeni                 # E1 + D1
python -m Kaynak_Kodlar.data.audit   # D0 (regenerates Arastirma/05_D0_*)
```

## Results Dashboard (optional)

A read-only FastAPI service serves the stored results to a React dashboard.

```powershell
# Terminal 1 (repository root)
python -m uvicorn --factory Kaynak_Kodlar.results_api:create_app --port 8000
# Terminal 2
cd frontend
npm ci
npm run dev
```

Then open the address printed by Vite (usually http://localhost:5173).

## Project Structure

```text
|-- Kaynak_Kodlar/          # data, preprocessing, models, training, metrics, experiments, API
|-- Testler/                # pytest unit and integration tests
|-- Veri_Seti/raw/          # AirQualityUCI.xlsx
|-- Deney_Sonuclari/        # stored experiment outputs (metrics, predictions, configs, plots)
|-- Arastirma/              # literature and data analyses (Turkish)
|-- frontend/               # React + Vite results dashboard
|-- Rapor/                  # IEEE course report
|-- run_experiments.py      # command-line entry point for D2/D3/D4
`-- requirements*.txt, pyproject.toml
```

### Pipeline

```mermaid
flowchart LR
    A["Load xlsx"] --> B["Validate"] --> C["Select target and safe inputs"]
    C --> D["Chronological split + 48 h embargo"] --> E["Fit imputer/scaler on train"]
    E --> F["Train models (validation for early stopping)"] --> G["Evaluate once on test"]
    G --> H["Metrics, predictions, configs, plots"]
```

## Dataset and Attribution

> Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository.
> [DOI: 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)

Please follow the dataset's official attribution and license terms.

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
