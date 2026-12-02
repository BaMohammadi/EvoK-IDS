# Data Licensing and Attribution

## 1. Original Dataset

The experimental evaluation of EvoK-IDS uses the ASEADOS-SDN-IoT dataset.

**Dataset authors:** Tharindu Lakshan Yasarathna and Nhien-An Le-Khac.

**Original publication:** ASEADOS-SDN-IoT: A Novel SDN-IoT Network Intrusion Detection Dataset and Framework.

**Publication DOI:** https://doi.org/10.1016/j.iot.2026.101891

**Dataset source:** https://www.kaggle.com/datasets/tharinduyasarathna/aseados-sdn-iot

**Dataset license:** Creative Commons Attribution 4.0 International (CC BY 4.0).

**License URL:** https://creativecommons.org/licenses/by/4.0/

## 2. Derived Research Artifacts

The checkpoint files and derived experimental artifacts distributed with EvoK-IDS were generated through computational processing of the original dataset.

The modifications include:

- Binary label selection and filtering.
- Feature exclusion and numerical preprocessing.
- Leakage-controlled, group-disjoint data partitioning.
- Frozen detector score generation.
- SHAP-based explanation extraction.
- Residual knowledge discovery and screening.
- Construction of knowledge activation matrices.
- Sequential feedback partitioning.
- Calibration and knowledge evolution experiments.

These artifacts are provided to facilitate computational reproducibility of the reported research.

Dataset-derived content is distributed under CC BY 4.0, with attribution to the original dataset authors. No endorsement by the original dataset authors is implied.

## 3. Software License

The original EvoK-IDS software and implementation code are released under the MIT License, as specified in the repository's LICENSE file.

The MIT License does not supersede the CC BY 4.0 license applicable to the original dataset and its derived content.

## 4. Attribution

Users of this repository should acknowledge both the original ASEADOS-SDN-IoT dataset and the EvoK-IDS research software when applicable.

Citation metadata for EvoK-IDS is provided in CITATION.cff.

## 5. Reproducibility Scope

The archived checkpoints support checkpoint-based computational reproduction of the final EvoK-IDS experiment.

The original raw dataset is not redistributed in this repository and remains available through its original distribution channels.
