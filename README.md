# EvoK-IDS — Research Reproducibility Package
[![DOI](https://zenodo.org/badge/github/1481391025.svg)](https://doi.org/10.5281/zenodo.24764508)
Calibration-Decoupled Explanation-Guided Knowledge Evolution for Retraining-Free DDoS Detection in SDN-IoT Networks.

**Release v1.0.0 — Checkpoint-based computational reproducibility verified in Kaggle.**

Experiment 10E was replayed in a separate Python process in the original Kaggle notebook environment. The researcher reported exact agreement of all seven CSV tables (291 rows) and a primary log-loss gain of 0.000785025325. See [validation record](docs/VALIDATION.md). This is not a fresh-environment or raw-data reproduction, nor an untouched Test evaluation.

## Quick start (CPU)
Use Python 3.13.18, the reported validation version. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_reference.py
python scripts/experiment_10e_replay.py
python scripts/compare_replay.py
```

On Windows activate with `.venv\Scripts\activate`. Fresh installation has not been tested. Only deserialize trusted joblib files in an isolated environment. The replay writes to `results/replay/`; archived reference tables are not overwritten. The comparison exits nonzero on mismatch. The reported run used four threads for OMP, OpenBLAS and MKL; the replay script is preserved unchanged.

## Repository guide
- `notebooks/original_archive.ipynb`: historical 352-cell source, outputs and metadata removed; not a validated run-all notebook.
- `scripts/experiment_10e.py`: original final experiment, requires upstream notebook state.
- `scripts/experiment_10e_replay.py`: standalone checkpoint replay, identical to the tested script.
- `artifacts/`: two replay inputs, their checksums and historical output checkpoint.
- `results/reference/`: archived tables and metadata.
- `docs/`: validation, limitations and experiment mapping.
- `data/README.md`: raw dataset acquisition information.

For historical notebooks, additional dependencies are listed in `requirements-notebook.txt`; these are not fully pinned. The raw dataset and full upstream artifact archive are not included.

## Citation and Licensing

Citation metadata is provided in CITATION.cff.

The EvoK-IDS software is licensed under the MIT License.
Dataset-derived artifacts are distributed under CC BY 4.0.
See DATA_LICENSE.md for attribution and licensing details.
