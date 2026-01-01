"""
Fairness Analysis Module
========================

Functions for evaluating algorithmic fairness across demographic subgroups:
- Subgroup performance analysis
- Fairness gap calculation
- Disparity metrics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from .evaluation import calculate_cindex, bootstrap_ci


def subgroup_analysis(
    df: pd.DataFrame,
    risk_scores: np.ndarray,
    y: np.ndarray,
    subgroup_col: str,
    n_bootstrap: int = 100,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Calculate model performance within demographic subgroups.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with subgroup column
    risk_scores : np.ndarray
        Model risk predictions
    y : np.ndarray
        Structured survival array
    subgroup_col : str
        Column name for subgroup stratification
    n_bootstrap : int
        Bootstrap iterations for CI (default: 100)
    random_state : int
        Random seed
        
    Returns
    -------
    pd.DataFrame
        Subgroup performance metrics
    """
    results = []
    
    for group in df[subgroup_col].unique():
        if pd.isna(group):
            continue
            
        mask = df[subgroup_col] == group
        y_sub = y[mask]
        scores_sub = risk_scores[mask]
        
        if len(y_sub) < 50:  # Minimum sample size
            continue
        
        # Calculate C-index with bootstrap CI
        try:
            metrics = bootstrap_ci(
                y_sub, scores_sub, 
                n_iterations=n_bootstrap,
                random_state=random_state
            )
            
            results.append({
                'subgroup': group,
                'n': len(y_sub),
                'n_events': y_sub['event'].sum(),
                'c_index': metrics['c_index'],
                'ci_lower': metrics['ci_lower'],
                'ci_upper': metrics['ci_upper']
            })
        except Exception as e:
            print(f"Warning: Could not calculate C-index for {group}: {e}")
            continue
    
    return pd.DataFrame(results).sort_values('c_index', ascending=False)


def calculate_fairness_gaps(
    subgroup_results: pd.DataFrame
) -> Dict:
    """
    Calculate fairness gap metrics from subgroup results.
    
    Parameters
    ----------
    subgroup_results : pd.DataFrame
        Output from subgroup_analysis()
        
    Returns
    -------
    Dict
        Fairness metrics including max gap, min-max groups, etc.
    """
    if len(subgroup_results) < 2:
        return {'gap': np.nan, 'max_group': None, 'min_group': None}
    
    max_idx = subgroup_results['c_index'].idxmax()
    min_idx = subgroup_results['c_index'].idxmin()
    
    max_cindex = subgroup_results.loc[max_idx, 'c_index']
    min_cindex = subgroup_results.loc[min_idx, 'c_index']
    
    return {
        'gap_pp': (max_cindex - min_cindex) * 100,  # percentage points
        'max_cindex': max_cindex,
        'min_cindex': min_cindex,
        'max_group': subgroup_results.loc[max_idx, 'subgroup'],
        'min_group': subgroup_results.loc[min_idx, 'subgroup'],
        'n_subgroups': len(subgroup_results)
    }


def compare_model_fairness(
    df: pd.DataFrame,
    model_scores: Dict[str, np.ndarray],
    y: np.ndarray,
    subgroup_col: str,
    n_bootstrap: int = 100,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Compare fairness across multiple models.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with subgroup column
    model_scores : Dict[str, np.ndarray]
        Dictionary of model name -> risk scores
    y : np.ndarray
        Structured survival array
    subgroup_col : str
        Column name for subgroup stratification
    n_bootstrap : int
        Bootstrap iterations
    random_state : int
        Random seed
        
    Returns
    -------
    pd.DataFrame
        Fairness comparison across models
    """
    results = []
    
    for model_name, scores in model_scores.items():
        subgroup_perf = subgroup_analysis(
            df, scores, y, subgroup_col,
            n_bootstrap=n_bootstrap,
            random_state=random_state
        )
        
        gaps = calculate_fairness_gaps(subgroup_perf)
        
        results.append({
            'model': model_name,
            'subgroup_type': subgroup_col,
            'gap_pp': gaps['gap_pp'],
            'max_group': gaps['max_group'],
            'min_group': gaps['min_group'],
            'max_cindex': gaps['max_cindex'],
            'min_cindex': gaps['min_cindex']
        })
    
    return pd.DataFrame(results).sort_values('gap_pp')


def race_fairness_analysis(
    df: pd.DataFrame,
    model_scores: Dict[str, np.ndarray],
    y: np.ndarray,
    race_col: str = 'race_clean',
    n_bootstrap: int = 100
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Comprehensive race/ethnicity fairness analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with race column
    model_scores : Dict[str, np.ndarray]
        Model risk scores
    y : np.ndarray
        Survival array
    race_col : str
        Race column name
    n_bootstrap : int
        Bootstrap iterations
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Detailed subgroup results and summary comparison
    """
    detailed_results = []
    
    for model_name, scores in model_scores.items():
        for race in df[race_col].unique():
            if pd.isna(race) or race == 'Unknown':
                continue
                
            mask = df[race_col] == race
            y_sub = y[mask]
            scores_sub = scores[mask]
            
            if len(y_sub) < 50:
                continue
            
            try:
                metrics = bootstrap_ci(y_sub, scores_sub, n_iterations=n_bootstrap)
                
                detailed_results.append({
                    'model': model_name,
                    'race': race,
                    'n': len(y_sub),
                    'n_events': y_sub['event'].sum(),
                    'c_index': metrics['c_index'],
                    'ci_lower': metrics['ci_lower'],
                    'ci_upper': metrics['ci_upper']
                })
            except:
                continue
    
    detailed_df = pd.DataFrame(detailed_results)
    
    # Summary comparison
    summary = compare_model_fairness(df, model_scores, y, race_col, n_bootstrap)
    
    return detailed_df, summary


def age_fairness_analysis(
    df: pd.DataFrame,
    model_scores: Dict[str, np.ndarray],
    y: np.ndarray,
    age_col: str = 'age_group',
    n_bootstrap: int = 100
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Age group fairness analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with age group column
    model_scores : Dict[str, np.ndarray]
        Model risk scores
    y : np.ndarray
        Survival array
    age_col : str
        Age group column name
    n_bootstrap : int
        Bootstrap iterations
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Detailed and summary results
    """
    # Create age groups if not present
    if age_col not in df.columns:
        bins = [0, 40, 60, 70, 80, 120]
        labels = ['<40', '40-59', '60-69', '70-79', '80+']
        df = df.copy()
        df[age_col] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    
    detailed_results = []
    
    for model_name, scores in model_scores.items():
        for age_grp in df[age_col].unique():
            if pd.isna(age_grp):
                continue
                
            mask = df[age_col] == age_grp
            y_sub = y[mask]
            scores_sub = scores[mask]
            
            if len(y_sub) < 50:
                continue
            
            try:
                metrics = bootstrap_ci(y_sub, scores_sub, n_iterations=n_bootstrap)
                
                detailed_results.append({
                    'model': model_name,
                    'age_group': str(age_grp),
                    'n': len(y_sub),
                    'n_events': y_sub['event'].sum(),
                    'c_index': metrics['c_index'],
                    'ci_lower': metrics['ci_lower'],
                    'ci_upper': metrics['ci_upper']
                })
            except:
                continue
    
    detailed_df = pd.DataFrame(detailed_results)
    summary = compare_model_fairness(df, model_scores, y, age_col, n_bootstrap)
    
    return detailed_df, summary


def within_age_group_analysis(
    df: pd.DataFrame,
    model_scores: Dict[str, np.ndarray],
    y: np.ndarray,
    age_col: str = 'age_group'
) -> pd.DataFrame:
    """
    Calculate model performance WITHIN each age group to demonstrate
    that age IS the prediction.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with age group column
    model_scores : Dict[str, np.ndarray]
        Model risk scores
    y : np.ndarray
        Survival array
    age_col : str
        Age group column name
        
    Returns
    -------
    pd.DataFrame
        Within-group performance demonstrating age dominance
    """
    # Create age groups if not present
    if age_col not in df.columns:
        bins = [0, 40, 60, 70, 80, 120]
        labels = ['<40', '40-59', '60-69', '70-79', '80+']
        df = df.copy()
        df[age_col] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    
    results = []
    
    for model_name, scores in model_scores.items():
        # Overall C-index
        overall_cindex = calculate_cindex(y, scores)
        
        # Within-group C-indices
        within_cindexes = []
        for age_grp in df[age_col].unique():
            if pd.isna(age_grp):
                continue
                
            mask = df[age_col] == age_grp
            y_sub = y[mask]
            scores_sub = scores[mask]
            
            if len(y_sub) < 50:
                continue
            
            try:
                within_cindex = calculate_cindex(y_sub, scores_sub)
                within_cindexes.append(within_cindex)
            except:
                continue
        
        mean_within = np.mean(within_cindexes) if within_cindexes else np.nan
        drop_pct = ((overall_cindex - mean_within) / overall_cindex * 100) if mean_within else np.nan
        
        results.append({
            'model': model_name,
            'overall_cindex': overall_cindex,
            'mean_within_cindex': mean_within,
            'drop_percentage': drop_pct,
            'interpretation': 'Age IS prediction' if drop_pct > 10 else 'Other factors matter'
        })
    
    return pd.DataFrame(results)


def comprehensive_fairness_report(
    df: pd.DataFrame,
    model_scores: Dict[str, np.ndarray],
    y: np.ndarray,
    disease_name: str = 'Disease'
) -> Dict:
    """
    Generate comprehensive fairness report across all demographic factors.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with demographic columns
    model_scores : Dict[str, np.ndarray]
        Model risk scores
    y : np.ndarray
        Survival array
    disease_name : str
        Name of disease for labeling
        
    Returns
    -------
    Dict
        Comprehensive fairness report with all analyses
    """
    report = {
        'disease': disease_name,
        'n_patients': len(df),
        'n_events': y['event'].sum()
    }
    
    # Race analysis
    if 'race_clean' in df.columns:
        race_detailed, race_summary = race_fairness_analysis(
            df, model_scores, y, 'race_clean'
        )
        report['race_detailed'] = race_detailed
        report['race_summary'] = race_summary
    
    # Sex analysis
    if 'sex_binary' in df.columns:
        df_temp = df.copy()
        df_temp['sex'] = df_temp['sex_binary'].map({0: 'Female', 1: 'Male'})
        sex_summary = compare_model_fairness(df_temp, model_scores, y, 'sex')
        report['sex_summary'] = sex_summary
    
    # Age analysis
    age_detailed, age_summary = age_fairness_analysis(df, model_scores, y)
    report['age_detailed'] = age_detailed
    report['age_summary'] = age_summary
    
    # Within-age analysis (proves age dominance)
    within_age = within_age_group_analysis(df, model_scores, y)
    report['within_age_analysis'] = within_age
    
    return report
