"""
Age Dominates ML in Haematological Malignancies
================================================

A comprehensive analysis demonstrating that age dominates machine learning
survival prediction in haematological malignancies, with Cox regression
providing equivalent or superior performance to ML methods.

Modules:
--------
- data_processing: Data loading and preprocessing functions
- models: Model training and evaluation
- evaluation: Performance metrics and bootstrap confidence intervals
- fairness: Subgroup fairness analysis
- visualization: Publication-quality figures
"""

__version__ = "1.0.0"
__author__ = "Hayden Farquhar"

from .data_processing import load_seer_data, preprocess_data
from .models import train_cox, train_rsf, train_xgboost, train_deepsurv
from .evaluation import calculate_cindex, bootstrap_ci, pairwise_comparison
from .fairness import subgroup_analysis, calculate_fairness_gaps
