# Age Dominates Machine Learning Survival Prediction in Haematological Malignancies

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.18277212-blue)](https://doi.org/10.5281/zenodo.18277212)

## Overview

This repository contains the analysis code for the study **"Age Dominates Machine Learning Survival Prediction in Haematological Malignancies: A Multi-Disease Analysis of 192,825 Patients Demonstrates Cox Regression Sufficiency"**.

### Key Findings

- **Age accounts for 75-97% of predictive signal** across all six haematological malignancies studied (mean 89.5%)
- **ML offers no clinically meaningful advantage** over Cox regression (mean difference: 0.29 percentage points)
- **Hyperparameter tuning provides minimal benefit** (+0.13 pp maximum improvement with 130 configurations)
- **Random Survival Forest produces larger racial disparities** than Cox regression in 4/6 diseases
- **77.8% of ML vs Cox comparisons** show no statistically significant difference

## Study Design

### Diseases Analyzed (N = 192,825)
| Disease | N | Events | Median Age | Event Rate |
|---------|---|--------|------------|------------|
| Acute Myeloid Leukaemia (AML) | 24,855 | 15,515 | 62 | 62.4% |
| Chronic Lymphocytic Leukaemia (CLL) | 44,015 | 6,383 | 67 | 14.5% |
| Chronic Myeloid Leukaemia (CML) | 10,734 | 1,560 | 57 | 14.5% |
| Acute Lymphoblastic Leukaemia (ALL) | 14,701 | 3,727 | 42 | 25.4% |
| Multiple Myeloma (MM) | 49,668 | 19,247 | 70 | 38.8% |
| Diffuse Large B-Cell Lymphoma (DLBCL) | 48,852 | 16,737 | 65 | 34.3% |

### Models Compared
1. **Cox Proportional Hazards Regression** - Traditional statistical approach
2. **Random Survival Forest (RSF)** - Ensemble tree-based ML
3. **XGBoost** - Gradient boosted trees (AFT model)
4. **DeepSurv** - Deep learning Cox extension

## Repository Structure

```
├── README.md                           # This file
├── LICENSE                             # MIT License
├── requirements.txt                    # Python dependencies
├── environment.yml                     # Conda environment file
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb     # Data cleaning and preparation
│   ├── 02_exploratory_analysis.ipynb   # Kaplan-Meier curves, descriptive stats
│   ├── 03_model_training.ipynb         # Cox, RSF, XGBoost, DeepSurv training
│   ├── 04_model_comparison.ipynb       # Bootstrap CIs, pairwise comparisons
│   ├── 05_fairness_analysis.ipynb      # Subgroup performance evaluation
│   ├── 06_supplementary_analyses.ipynb # Time-dependent AUC, calibration
│   └── complete_analysis.ipynb         # Full analysis pipeline (single notebook)
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py              # Data loading and preprocessing functions
│   ├── models.py                       # Model training and evaluation
│   ├── evaluation.py                   # Performance metrics and bootstrap CIs
│   ├── fairness.py                     # Subgroup fairness analysis
│   └── visualization.py                # Publication-quality figures
│
├── figures/
│   ├── figure1_km_curves.png           # Kaplan-Meier survival curves
│   ├── figure2_multi_disease.png       # Multi-disease model comparison
│   ├── figure3_bootstrap_ci.png        # Bootstrap confidence intervals
│   ├── figure4_fairness.png            # Fairness analysis
│   └── supplementary/                  # Supplementary figures
│
└── results/
    ├── model_performance.csv           # C-index results by disease and model
    ├── bootstrap_results.csv           # Bootstrap CI results
    ├── fairness_gaps.csv               # Subgroup performance gaps
    └── hyperparameter_tuning.csv       # Tuning sensitivity analysis
```

## Installation

### Option 1: Conda (Recommended)
```bash
# Clone the repository
git clone https://github.com/hayden-farquhar/age-dominates-ml-haematology.git
cd age-dominates-ml-haematology

# Create conda environment
conda env create -f environment.yml
conda activate haem-ml

# Launch Jupyter
jupyter notebook
```

### Option 2: pip
```bash
# Clone the repository
git clone https://github.com/hayden-farquhar/age-dominates-ml-haematology.git
cd age-dominates-ml-haematology

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

### Option 3: Google Colab
Open the notebook directly in Google Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hayden-farquhar/age-dominates-ml-haematology/blob/main/notebooks/complete_analysis.ipynb)

## Data Access

This study uses data from the **Surveillance, Epidemiology, and End Results (SEER) Program**, which is publicly available but requires a signed data use agreement.

### Obtaining SEER Data
1. Visit [SEER Data Access](https://seer.cancer.gov/data/access.html)
2. Complete the data use agreement
3. Request access to SEER*Stat database
4. Extract cases using the following criteria:
   - **Site codes**: 
     - AML: ICD-O-3 9861/3
     - CLL: ICD-O-3 9823/3
     - CML: ICD-O-3 9863/3
     - ALL: ICD-O-3 9811/3-9818/3
     - MM: ICD-O-3 9732/3
     - DLBCL: ICD-O-3 9680/3
   - **Years**: 2000-2020
   - **Age**: ≥18 years

### Data Dictionary
| Variable | Description | Values |
|----------|-------------|--------|
| `age` | Age at diagnosis | Continuous (years) |
| `sex` | Patient sex | 0=Female, 1=Male |
| `race` | Race/ethnicity | White, Black, Hispanic, Asian/PI |
| `chemotherapy` | Chemotherapy received | 0=No, 1=Yes |
| `survival_months` | Survival time | Continuous (months) |
| `vital_status` | Vital status | 0=Alive, 1=Dead |

## Quick Start

```python
# Load the analysis module
from src.models import run_complete_analysis
from src.data_processing import load_seer_data

# Load data for a single disease
df = load_seer_data('data/aml_seer_data.txt')

# Run complete analysis pipeline
results = run_complete_analysis(
    df,
    disease_name='AML',
    models=['cox', 'rsf', 'xgboost', 'deepsurv'],
    bootstrap_iterations=500,
    random_state=42
)

# Print summary
print(f"Cox C-index: {results['cox']['c_index']:.3f}")
print(f"RSF C-index: {results['rsf']['c_index']:.3f}")
print(f"Age dominance: {results['age_importance']:.1f}%")
```

## Reproducing Results

### Main Analysis
```bash
# Run the complete analysis pipeline
python -m src.run_analysis --config configs/main_analysis.yaml

# Generate all figures
python -m src.generate_figures --output figures/
```

### Hyperparameter Tuning
```bash
# Run hyperparameter sensitivity analysis (AML cohort)
python -m src.hyperparameter_tuning --disease AML --iterations 130
```

### Bootstrap Validation
```bash
# Run bootstrap confidence intervals (n=500)
python -m src.bootstrap_validation --iterations 500 --seed 42
```

## Key Results

### Model Performance (C-index)
| Disease | Cox | RSF | XGBoost | DeepSurv | Age % |
|---------|-----|-----|---------|----------|-------|
| AML | 0.750 | 0.736* | 0.748 | 0.750 | 84.3 |
| CLL | 0.749 | 0.750 | 0.751 | 0.755 | 89.9 |
| CML | 0.732 | 0.724 | 0.729 | 0.738 | 95.3 |
| ALL | 0.794 | 0.799 | 0.797 | 0.793 | 95.2 |
| MM | 0.629 | 0.628 | 0.618* | 0.632 | 97.0 |
| DLBCL | 0.698 | 0.694* | 0.699 | 0.699 | 75.4 |
| **Mean** | **0.725** | **0.722** | **0.724** | **0.728** | **89.5** |

*Significantly worse than Cox (p<0.05 after multiple testing correction)

### Hyperparameter Tuning (AML)
| Model | C-index | Δ vs Cox |
|-------|---------|----------|
| Cox Regression | 0.7193 | — |
| RSF (Default) | 0.7169 | -0.24 pp |
| RSF (Tuned) | 0.7192 | -0.01 pp |
| XGBoost (Tuned) | 0.7202 | +0.09 pp |
| DeepSurv (Tuned) | 0.7206 | +0.13 pp |

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{farquhar2025age,
  title={Age Dominates Machine Learning Survival Prediction in Haematological 
         Malignancies: A Multi-Disease Analysis of 192,825 Patients Demonstrates 
         Cox Regression Sufficiency},
  author={Farquhar, Hayden},
  year={2026},
  doi={10.5281/zenodo.18277212},
  note={Preprint. Manuscript under consideration at a peer-reviewed journal}
}
```

## Related Work

This study builds on methodological concerns raised by:

- Christodoulou et al. (2019). *A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models.* J Clin Epidemiol.
- Huang et al. (2025). *A tutorial on calibration measurements and calibration models for clinical prediction models.* JAMIA.
- Probst et al. (2019). *Tunability: Importance of hyperparameters of machine learning algorithms.* JMLR.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

**Hayden Farquhar, MBBS MPHTM**  
Email: hayden.farquhar@icloud.com

## Acknowledgments

- SEER Program for providing access to cancer registry data
- The developers of scikit-survival, lifelines, pycox, and XGBoost
- Google Colab for computational resources
