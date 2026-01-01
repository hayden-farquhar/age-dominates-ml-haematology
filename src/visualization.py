"""
Visualization Module
====================

Functions for creating publication-quality figures:
- Kaplan-Meier curves
- Model comparison plots
- Forest plots
- Fairness visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from lifelines import KaplanMeierFitter

# Set publication style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Color palettes
MODEL_COLORS = {
    'Cox': '#5B8FA8',
    'Cox Regression': '#5B8FA8',
    'RSF': '#B55A8F',
    'Random Survival Forest': '#B55A8F',
    'XGBoost': '#E8A87C',
    'DeepSurv': '#C38D9E'
}

RACE_COLORS = {
    'White': '#5B8FA8',
    'Black': '#E8766E',
    'Hispanic': '#7BC17E',
    'Asian/PI': '#F4A259'
}


def plot_kaplan_meier(
    df: pd.DataFrame,
    time_col: str = 'survival_months',
    event_col: str = 'event',
    group_col: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    title: str = 'Kaplan-Meier Survival Curve',
    xlabel: str = 'Time (months)',
    ylabel: str = 'Survival Probability',
    colors: Optional[Dict] = None
) -> plt.Axes:
    """
    Plot Kaplan-Meier survival curves.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with survival columns
    time_col : str
        Time column name
    event_col : str
        Event column name
    group_col : str, optional
        Stratification column
    ax : plt.Axes, optional
        Axes to plot on
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    colors : Dict, optional
        Color mapping for groups
        
    Returns
    -------
    plt.Axes
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    kmf = KaplanMeierFitter()
    
    if group_col is None:
        kmf.fit(df[time_col], df[event_col], label='Overall')
        kmf.plot_survival_function(ax=ax, ci_show=True)
    else:
        for group in sorted(df[group_col].unique()):
            if pd.isna(group):
                continue
            mask = df[group_col] == group
            n = mask.sum()
            
            kmf.fit(df.loc[mask, time_col], df.loc[mask, event_col], 
                   label=f'{group} (n={n:,})')
            
            color = colors.get(group) if colors else None
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color)
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_model_comparison_bars(
    results_df: pd.DataFrame,
    x_col: str = 'disease',
    y_col: str = 'c_index',
    hue_col: str = 'model',
    ax: Optional[plt.Axes] = None,
    title: str = 'Model Performance Comparison',
    colors: Optional[Dict] = None
) -> plt.Axes:
    """
    Plot grouped bar chart comparing model performance.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        Results with columns for disease, model, and C-index
    x_col : str
        X-axis column (e.g., disease)
    y_col : str
        Y-axis column (e.g., C-index)
    hue_col : str
        Grouping column (e.g., model)
    ax : plt.Axes, optional
        Axes to plot on
    title : str
        Plot title
    colors : Dict, optional
        Color mapping for models
        
    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    if colors is None:
        colors = MODEL_COLORS
    
    palette = [colors.get(m, '#666666') for m in results_df[hue_col].unique()]
    
    sns.barplot(
        data=results_df, x=x_col, y=y_col, hue=hue_col,
        palette=palette, ax=ax, edgecolor='black', linewidth=0.5
    )
    
    ax.set_xlabel('')
    ax.set_ylabel('C-index')
    ax.set_title(title)
    ax.axhline(y=0.7, color='gray', linestyle='--', alpha=0.5, label='0.7 threshold')
    ax.legend(title='Model', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.set_ylim(0.5, 0.85)
    
    return ax


def plot_forest_plot(
    comparisons_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    title: str = 'ML vs Cox Regression',
    xlabel: str = 'Δ C-index vs Cox (percentage points)'
) -> plt.Axes:
    """
    Create forest plot for pairwise model comparisons.
    
    Parameters
    ----------
    comparisons_df : pd.DataFrame
        Pairwise comparison results with difference and CI columns
    ax : plt.Axes, optional
        Axes to plot on
    title : str
        Plot title
    xlabel : str
        X-axis label
        
    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create label from disease + model
    comparisons_df = comparisons_df.copy()
    comparisons_df['label'] = comparisons_df['disease'] + ' - ' + comparisons_df['model']
    
    # Sort by difference
    comparisons_df = comparisons_df.sort_values('difference_pp', ascending=True)
    
    y_pos = np.arange(len(comparisons_df))
    
    # Color by significance
    colors = []
    for _, row in comparisons_df.iterrows():
        if row['significant']:
            if row['difference_pp'] > 0:
                colors.append('#7BC17E')  # Green - ML better
            else:
                colors.append('#E8766E')  # Red - ML worse
        else:
            colors.append('#5B8FA8')  # Blue - No difference
    
    # Plot points
    ax.scatter(comparisons_df['difference_pp'], y_pos, c=colors, s=60, zorder=3)
    
    # Plot error bars
    xerr_lower = comparisons_df['difference_pp'] - comparisons_df['ci_lower_pp']
    xerr_upper = comparisons_df['ci_upper_pp'] - comparisons_df['difference_pp']
    ax.errorbar(
        comparisons_df['difference_pp'], y_pos,
        xerr=[xerr_lower, xerr_upper],
        fmt='none', color='gray', capsize=3, zorder=2
    )
    
    # Reference line at 0
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    
    # Shaded region for "negligible" differences
    ax.axvspan(-0.5, 0.5, color='gray', alpha=0.1, label='±0.5 pp (negligible)')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comparisons_df['label'])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#E8766E', label='ML significantly worse'),
        Patch(facecolor='#7BC17E', label='ML significantly better'),
        Patch(facecolor='#5B8FA8', label='No significant difference')
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    return ax


def plot_age_dominance(
    importance_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    title: str = 'Age Dominance (Permutation Importance)'
) -> plt.Axes:
    """
    Plot horizontal bar chart showing age dominance across diseases.
    
    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame with 'disease' and 'age_importance_pct' columns
    ax : plt.Axes, optional
        Axes to plot on
    title : str
        Plot title
        
    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort by importance
    importance_df = importance_df.sort_values('age_importance_pct', ascending=True)
    
    y_pos = np.arange(len(importance_df))
    colors = plt.cm.RdYlGn(importance_df['age_importance_pct'] / 100)
    
    bars = ax.barh(y_pos, importance_df['age_importance_pct'], color=colors, edgecolor='black')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df['disease'])
    ax.set_xlabel('Age Contribution to Prediction (%)')
    ax.set_title(title)
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (bar, pct) in enumerate(zip(bars, importance_df['age_importance_pct'])):
        ax.text(pct + 1, bar.get_y() + bar.get_height()/2, 
               f'{pct:.1f}%', va='center', fontsize=9)
    
    # Add 80% threshold line
    ax.axvline(x=80, color='red', linestyle='--', alpha=0.7, label='80% threshold')
    ax.legend(loc='lower right')
    
    # Add mean annotation
    mean_pct = importance_df['age_importance_pct'].mean()
    ax.text(0.02, 0.98, f'Mean: {mean_pct:.1f}%', transform=ax.transAxes,
           fontsize=10, fontweight='bold', va='top')
    
    return ax


def plot_fairness_comparison(
    fairness_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    title: str = 'Fairness: Racial Performance Gaps'
) -> plt.Axes:
    """
    Plot grouped bar chart comparing fairness gaps across models.
    
    Parameters
    ----------
    fairness_df : pd.DataFrame
        DataFrame with disease, model, and gap columns
    ax : plt.Axes, optional
        Axes to plot on
    title : str
        Plot title
        
    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    # Pivot for grouped bars
    pivot_df = fairness_df.pivot(index='disease', columns='model', values='gap_pp')
    
    x = np.arange(len(pivot_df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, pivot_df['Cox'], width, label='Cox Regression',
                   color=MODEL_COLORS['Cox'], edgecolor='black')
    bars2 = ax.bar(x + width/2, pivot_df['RSF'], width, label='Random Survival Forest',
                   color=MODEL_COLORS['RSF'], edgecolor='black')
    
    ax.set_xlabel('')
    ax.set_ylabel('C-index Gap (percentage points)')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot_df.index)
    ax.legend()
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    
    # Mark which model has larger gap
    for i, disease in enumerate(pivot_df.index):
        cox_gap = pivot_df.loc[disease, 'Cox']
        rsf_gap = pivot_df.loc[disease, 'RSF']
        if rsf_gap > cox_gap + 0.5:  # RSF notably worse
            ax.annotate('*', (x[i] + width/2, rsf_gap + 0.3),
                       ha='center', color='red', fontsize=14)
    
    return ax


def create_multi_panel_figure(
    results: Dict,
    disease_name: str = 'AML',
    figsize: Tuple[int, int] = (16, 12)
) -> plt.Figure:
    """
    Create multi-panel publication figure.
    
    Parameters
    ----------
    results : Dict
        Dictionary containing all analysis results
    disease_name : str
        Disease name for labeling
    figsize : Tuple
        Figure size
        
    Returns
    -------
    plt.Figure
    """
    fig = plt.figure(figsize=figsize)
    
    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Panel A: Model comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title('A. Model Performance', fontweight='bold')
    
    # Panel B: Age dominance
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title('B. Age Dominance', fontweight='bold')
    
    # Panel C: ML vs Cox differences
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title('C. ML vs Cox Regression', fontweight='bold')
    
    # Panel D: Fairness by race
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_title('D. Fairness: Race/Ethnicity', fontweight='bold')
    
    # Panel E: Fairness by age
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_title('E. Fairness: Age Groups', fontweight='bold')
    
    # Panel F: Within-age analysis
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_title('F. Within-Age Performance', fontweight='bold')
    
    plt.suptitle(f'{disease_name} - Machine Learning vs Traditional Models', 
                fontsize=14, fontweight='bold', y=1.02)
    
    return fig


def save_figure(
    fig: plt.Figure,
    filename: str,
    formats: List[str] = ['png', 'pdf', 'svg'],
    dpi: int = 300
):
    """
    Save figure in multiple formats.
    
    Parameters
    ----------
    fig : plt.Figure
        Figure to save
    filename : str
        Base filename (without extension)
    formats : List[str]
        Output formats
    dpi : int
        Resolution for raster formats
    """
    for fmt in formats:
        fig.savefig(f'{filename}.{fmt}', format=fmt, dpi=dpi, 
                   bbox_inches='tight', facecolor='white')
    print(f"Saved: {filename} in formats: {formats}")
