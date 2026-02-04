# HR-HRV Meta-Regression Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible research repository for modeling heart rate (HR) to heart rate variability (HRV) coupling using weighted nonlinear regression.

## Overview

This repository contains the code and analysis pipeline for the manuscript:

> **"Trends in the Strength of Intra-Individual HR-HRV Coupling: A Meta-Regression Analysis"**

The analysis models the HR-HRV relationship using three mathematical models based on Búzás et al. (2022):

1. **Hyperbolic**: `RMSSD = a / HR + b`
2. **Biexponential M-curve**: `RMSSD = A·exp(-k₁·HR) + B·exp(-k₂·HR)`
3. **Single Exponential**: `RMSSD = A·exp(-k₁·HR)`

## Data Sources

This analysis uses two publicly available datasets:

- **WESAD** (Wearable Stress and Affect Detection): 15 participants (S2-S17)
  - [Download from UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/WESAD)
  
- **PPG-DaLiA** (PPG Dataset for Motion Compensation): 15 participants (S1-S15)
  - [Download from UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/PPG-DaLiA)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/HR-HRV-Meta-Regression.git
cd HR-HRV-Meta-Regression
pip install -r requirements.txt
```

## Quick Start

### Option 1: Run from Raw Data (Full Reproducibility)

1. Download WESAD and PPG-DaLiA datasets
2. Run the full pipeline (adjust paths to your local dataset folders):

```bash
python scripts/01_preprocess_wesad.py --input /path/to/WESAD
python scripts/02_preprocess_ppgdalia.py --input /path/to/PPG-DaLiA/PPG_FieldStudy
python scripts/03_combine_datasets.py
python scripts/04_run_analysis.py --input data/combined/meta_dataset_combined.csv --output-dir results/regenerated
```

### Option 2: Run Jupyter Notebook

```bash
jupyter notebook notebooks/Corrected_Meta_Regression.ipynb
```

## Repository Structure

```
HR-HRV-Meta-Regression/
├── data/
│   ├── raw/README.md           # Instructions for downloading datasets
│   ├── processed/              # Intermediate processed files
│   └── combined/               # Final combined dataset
├── src/
│   ├── preprocessing/          # Data preprocessing modules
│   ├── models.py               # Model function definitions
│   ├── metrics.py              # Weighted R² and sigma functions
│   └── analysis.py             # Main analysis pipeline
├── scripts/                    # Executable pipeline scripts
├── notebooks/                  # Jupyter notebooks
├── outputs/                    # Generated figures and tables
└── results/                    # Regenerated tables (ignored in git)
```

## Expected Results

| Model | Median Adj. R² | Best Model Adj. R² |
|-------|----------------|-------------------|
| Hyperbolic | 0.241 | 0.661 |
| Exponential | 0.245 | 0.691 |
| Biexponential | 0.298 | **0.699** |

Key findings:
- **N = 30 subjects** (19 male, 11 female)
- **Age effect**: Significant negative association (β = -0.17, p < 0.001)
- **BMI²**: Significant positive association (β = 0.06, p < 0.01)

## Citation

If you use this code, please cite:

```bibtex
@article{yourname2026hrhrv,
  title={Trends in the Strength of Intra-Individual HR-HRV Coupling: A Meta-Regression Analysis},
  author={Your Name},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

- Búzás, A., et al. (2022). The M-curve: A novel method for the characterization of HRV dynamics.
- Schmidt, P., et al. (2018). WESAD dataset.
- Reiss, A., et al. (2019). PPG-DaLiA dataset.
