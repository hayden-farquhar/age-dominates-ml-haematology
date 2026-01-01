"""
Evaluation Module
=================

Functions for evaluating survival model performance including:
- C-index calculation
- Bootstrap confidence intervals
- Pairwise statistical comparisons
- Multiple testing correction
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from tqdm import tqdm


def calculate_cindex(
    y_true: np.ndarray,
    risk_scores: np.ndarray
) -> float:
    """
    Calculate concordance index (C-index).
    
    Parameters
    ----------
    y_true : np.ndarray
        Structured survival array with 'event' and 'time' fields
    risk_scores : np.ndarray
        Predicted risk scores (higher = higher risk)
        
    Returns
    -------
    float
        C-index value
    """
    from sksurv.metrics import concordance_index_censored
    
    cindex, _, _, _, _ = concordance_index_censored(
        y_true['event'], y_true['time'], risk_scores
    )
    return cindex


def bootstrap_ci(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    n_iterations: int = 500,
    confidence_level: float = 0.95,
    random_state: int = 42
) -> Dict:
    """
    Calculate bootstrap confidence interval for C-index.
    
    Parameters
    ----------
    y_true : np.ndarray
        Structured survival array
    risk_scores : np.ndarray
        Predicted risk scores
    n_iterations : int
        Number of bootstrap iterations (default: 500)
    confidence_level : float
        Confidence level (default: 0.95)
    random_state : int
        Random seed
        
    Returns
    -------
    Dict
        C-index estimate with confidence interval
    """
    np.random.seed(random_state)
    n_samples = len(y_true)
    
    bootstrap_cindexes = []
    for _ in range(n_iterations):
        # Sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_boot = y_true[indices]
        scores_boot = risk_scores[indices]
        
        try:
            cindex = calculate_cindex(y_boot, scores_boot)
            bootstrap_cindexes.append(cindex)
        except:
            continue
    
    bootstrap_cindexes = np.array(bootstrap_cindexes)
    
    # Calculate confidence interval
    alpha = 1 - confidence_level
    ci_lower = np.percentile(bootstrap_cindexes, alpha/2 * 100)
    ci_upper = np.percentile(bootstrap_cindexes, (1 - alpha/2) * 100)
    
    return {
        'c_index': np.mean(bootstrap_cindexes),
        'std': np.std(bootstrap_cindexes),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'n_iterations': len(bootstrap_cindexes)
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_iterations: int = 500,
    random_state: int = 42
) -> Dict:
    """
    Paired bootstrap test for comparing two models.
    
    Parameters
    ----------
    y_true : np.ndarray
        Structured survival array
    scores_a : np.ndarray
        Risk scores from model A
    scores_b : np.ndarray
        Risk scores from model B
    n_iterations : int
        Number of bootstrap iterations
    random_state : int
        Random seed
        
    Returns
    -------
    Dict
        Comparison statistics including difference, CI, and p-value
    """
    np.random.seed(random_state)
    n_samples = len(y_true)
    
    differences = []
    for _ in range(n_iterations):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_boot = y_true[indices]
        
        try:
            cindex_a = calculate_cindex(y_boot, scores_a[indices])
            cindex_b = calculate_cindex(y_boot, scores_b[indices])
            differences.append(cindex_a - cindex_b)
        except:
            continue
    
    differences = np.array(differences)
    
    # Point estimate
    cindex_a_full = calculate_cindex(y_true, scores_a)
    cindex_b_full = calculate_cindex(y_true, scores_b)
    point_diff = cindex_a_full - cindex_b_full
    
    # Confidence interval
    ci_lower = np.percentile(differences, 2.5)
    ci_upper = np.percentile(differences, 97.5)
    
    # P-value (two-tailed)
    # Proportion of bootstrap samples where difference is on opposite side of 0
    if point_diff > 0:
        p_value = 2 * np.mean(differences <= 0)
    else:
        p_value = 2 * np.mean(differences >= 0)
    p_value = min(p_value, 1.0)
    
    return {
        'cindex_a': cindex_a_full,
        'cindex_b': cindex_b_full,
        'difference': point_diff,
        'diff_ci_lower': ci_lower,
        'diff_ci_upper': ci_upper,
        'p_value': p_value,
        'significant': ci_lower > 0 or ci_upper < 0
    }


def pairwise_comparison(
    y_true: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    reference_model: str = 'Cox',
    n_iterations: int = 500,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Perform pairwise comparisons of all models against a reference.
    
    Parameters
    ----------
    y_true : np.ndarray
        Structured survival array
    model_scores : Dict[str, np.ndarray]
        Dictionary of model name -> risk scores
    reference_model : str
        Name of reference model (default: 'Cox')
    n_iterations : int
        Bootstrap iterations
    random_state : int
        Random seed
        
    Returns
    -------
    pd.DataFrame
        Comparison results for all models vs reference
    """
    results = []
    reference_scores = model_scores[reference_model]
    
    for model_name, scores in model_scores.items():
        if model_name == reference_model:
            continue
        
        comparison = paired_bootstrap_test(
            y_true, scores, reference_scores,
            n_iterations=n_iterations,
            random_state=random_state
        )
        
        results.append({
            'model': model_name,
            'reference': reference_model,
            'model_cindex': comparison['cindex_a'],
            'ref_cindex': comparison['cindex_b'],
            'difference_pp': comparison['difference'] * 100,  # percentage points
            'ci_lower_pp': comparison['diff_ci_lower'] * 100,
            'ci_upper_pp': comparison['diff_ci_upper'] * 100,
            'p_value': comparison['p_value'],
            'significant': comparison['significant']
        })
    
    return pd.DataFrame(results)


def benjamini_hochberg_correction(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Apply Benjamini-Hochberg false discovery rate correction.
    
    Parameters
    ----------
    p_values : np.ndarray
        Array of p-values
    alpha : float
        Significance level (default: 0.05)
        
    Returns
    -------
    np.ndarray
        Boolean array indicating which tests are significant after correction
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]
    
    # Calculate critical values
    critical_values = alpha * (np.arange(1, n + 1) / n)
    
    # Find largest k where p(k) <= critical value
    significant = sorted_p <= critical_values
    
    # If any significant, all with smaller p-values are also significant
    if np.any(significant):
        max_k = np.max(np.where(significant)[0])
        significant = np.zeros(n, dtype=bool)
        significant[:max_k + 1] = True
    else:
        significant = np.zeros(n, dtype=bool)
    
    # Map back to original order
    result = np.zeros(n, dtype=bool)
    result[sorted_indices] = significant
    
    return result


def calculate_all_metrics(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    times: Optional[List[float]] = None
) -> Dict:
    """
    Calculate comprehensive evaluation metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        Structured survival array
    risk_scores : np.ndarray
        Predicted risk scores
    times : list, optional
        Time points for time-dependent metrics
        
    Returns
    -------
    Dict
        Dictionary of evaluation metrics
    """
    from sksurv.metrics import (
        concordance_index_censored,
        concordance_index_ipcw,
        brier_score,
        integrated_brier_score
    )
    
    # C-index
    cindex, concordant, discordant, tied_risk, tied_time = concordance_index_censored(
        y_true['event'], y_true['time'], risk_scores
    )
    
    metrics = {
        'c_index': cindex,
        'concordant_pairs': concordant,
        'discordant_pairs': discordant,
        'tied_risk': tied_risk,
        'tied_time': tied_time
    }
    
    return metrics


def summarize_model_performance(
    results: List[Dict],
    model_names: List[str]
) -> pd.DataFrame:
    """
    Summarize model performance across multiple diseases/cohorts.
    
    Parameters
    ----------
    results : List[Dict]
        List of result dictionaries with C-index and CI for each model
    model_names : List[str]
        Names of models being compared
        
    Returns
    -------
    pd.DataFrame
        Summary table of model performance
    """
    summary = []
    
    for model in model_names:
        cindexes = [r[model]['c_index'] for r in results if model in r]
        
        summary.append({
            'model': model,
            'mean_cindex': np.mean(cindexes),
            'std_cindex': np.std(cindexes),
            'min_cindex': np.min(cindexes),
            'max_cindex': np.max(cindexes),
            'n_cohorts': len(cindexes)
        })
    
    return pd.DataFrame(summary).sort_values('mean_cindex', ascending=False)
