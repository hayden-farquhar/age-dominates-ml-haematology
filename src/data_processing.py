"""
Data Processing Module
======================

Functions for loading and preprocessing SEER haematological malignancy data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict

# SEER variable definitions
SEER_COLUMNS = [
    'patient_id', 'registry', 'marital_status', 'race_ethnicity', 
    'spanish_origin', 'sex', 'age_dx', 'year_dx', 'sequence_number',
    'month_dx', 'primary_site', 'laterality', 'histology', 'behavior',
    'grade', 'dx_confirm', 'tumor_size', 'eod_extension', 'eod_lymph_node',
    'eod_mets', 'cs_tumor_size', 'regional_nodes_positive', 
    'regional_nodes_examined', 'cs_mets_at_dx', 'derived_ajcc_stage',
    'derived_ajcc_t', 'derived_ajcc_n', 'derived_ajcc_m', 'cs_site_specific_1',
    'cs_site_specific_2', 'first_malignant_indicator', 'state_county',
    'cause_of_death', 'icd_revision', 'autopsy', 'place_of_death',
    'sequence_central', 'year_follow_up', 'follow_up_source',
    'vital_status_recode', 'survival_months', 'survival_flag',
    'surv_months_presume_alive', 'cod_to_site_recode', 'seer_cause_specific',
    'seer_other_cod', 'type_of_reporting', 'insurance', 'chemotherapy', 
    'radiation'
]

# Race/ethnicity mapping
RACE_MAP = {
    'White': 'White',
    'Black': 'Black', 
    'Hispanic': 'Hispanic',
    'Asian or Pacific Islander': 'Asian/PI',
    'American Indian/Alaska Native': 'Other',
    'Unknown': 'Unknown'
}


def load_seer_data(
    filepath: str,
    columns: Optional[List[str]] = None,
    delimiter: str = '\t'
) -> pd.DataFrame:
    """
    Load SEER data from text file.
    
    Parameters
    ----------
    filepath : str
        Path to the SEER data file (tab or comma delimited)
    columns : list, optional
        Column names. If None, uses SEER_COLUMNS
    delimiter : str
        File delimiter (default: tab)
        
    Returns
    -------
    pd.DataFrame
        Loaded SEER data
    """
    if columns is None:
        columns = SEER_COLUMNS
    
    # Try loading with specified delimiter
    try:
        df = pd.read_csv(filepath, delimiter=delimiter, names=columns, 
                         low_memory=False, on_bad_lines='skip')
    except:
        # Try comma delimiter if tab fails
        df = pd.read_csv(filepath, delimiter=',', names=columns,
                         low_memory=False, on_bad_lines='skip')
    
    print(f"Loaded {len(df):,} records from {filepath}")
    return df


def preprocess_data(
    df: pd.DataFrame,
    min_survival_months: float = 0.5
) -> Tuple[pd.DataFrame, Dict]:
    """
    Preprocess SEER data for survival analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw SEER data
    min_survival_months : float
        Minimum survival time to include (default: 0.5 months)
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        Preprocessed data and summary statistics
    """
    df_clean = df.copy()
    stats = {'initial_n': len(df_clean)}
    
    # Convert age to numeric
    df_clean['age'] = pd.to_numeric(df_clean['age_dx'], errors='coerce')
    df_clean = df_clean[df_clean['age'] >= 18]
    stats['after_age_filter'] = len(df_clean)
    
    # Convert survival months to numeric
    df_clean['survival_months'] = pd.to_numeric(
        df_clean['survival_months'], errors='coerce'
    )
    df_clean = df_clean[df_clean['survival_months'] >= min_survival_months]
    stats['after_survival_filter'] = len(df_clean)
    
    # Create binary event indicator
    df_clean['event'] = (df_clean['vital_status_recode'] == 'Dead').astype(int)
    
    # Create sex binary variable
    df_clean['sex_binary'] = (df_clean['sex'] == 'Male').astype(int)
    
    # Process race/ethnicity
    df_clean['race_clean'] = df_clean['race_ethnicity'].map(
        lambda x: RACE_MAP.get(str(x), 'Unknown')
    )
    
    # Handle Hispanic origin
    df_clean.loc[
        df_clean['spanish_origin'].str.contains('Spanish', na=False), 
        'race_clean'
    ] = 'Hispanic'
    
    # Create race dummy variables
    df_clean['black'] = (df_clean['race_clean'] == 'Black').astype(int)
    df_clean['hispanic'] = (df_clean['race_clean'] == 'Hispanic').astype(int)
    df_clean['asian'] = (df_clean['race_clean'] == 'Asian/PI').astype(int)
    
    # Process chemotherapy
    df_clean['chemotherapy'] = df_clean['chemotherapy'].apply(
        lambda x: 1 if str(x).lower() in ['yes', '1', 'true'] else 0
    )
    
    # Remove remaining missing values
    required_cols = ['age', 'survival_months', 'event', 'sex_binary', 
                     'black', 'hispanic', 'asian', 'chemotherapy']
    df_clean = df_clean.dropna(subset=required_cols)
    stats['final_n'] = len(df_clean)
    stats['events'] = df_clean['event'].sum()
    stats['event_rate'] = df_clean['event'].mean()
    
    print(f"Preprocessing complete: {stats['final_n']:,} patients, "
          f"{stats['events']:,} events ({stats['event_rate']:.1%})")
    
    return df_clean, stats


def prepare_features(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare feature matrix and survival outcome for modeling.
    
    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data
    feature_cols : list, optional
        Feature columns to use. Default: age, sex, race dummies, chemotherapy
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Feature matrix X and structured survival array y
    """
    if feature_cols is None:
        feature_cols = ['age', 'sex_binary', 'black', 'hispanic', 
                        'asian', 'chemotherapy']
    
    X = df[feature_cols].values
    
    # Create structured array for survival
    y = np.array(
        [(bool(e), t) for e, t in zip(df['event'], df['survival_months'])],
        dtype=[('event', bool), ('time', float)]
    )
    
    return X, y


def create_age_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create age group categories for stratified analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with 'age' column
        
    Returns
    -------
    pd.DataFrame
        Data with added 'age_group' column
    """
    bins = [0, 40, 60, 70, 80, 120]
    labels = ['<40', '40-59', '60-69', '70-79', '80+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    return df


def train_test_split_survival(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and test sets with stratification by event.
    
    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data
    test_size : float
        Proportion for test set (default: 0.2)
    random_state : int
        Random seed for reproducibility
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Training and test DataFrames
    """
    from sklearn.model_selection import train_test_split
    
    train_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df['event'],
        random_state=random_state
    )
    
    print(f"Train set: {len(train_df):,} patients ({train_df['event'].mean():.1%} events)")
    print(f"Test set: {len(test_df):,} patients ({test_df['event'].mean():.1%} events)")
    
    return train_df, test_df
