"""
Models Module
=============

Functions for training survival prediction models:
- Cox Proportional Hazards Regression
- Random Survival Forest (RSF)
- XGBoost (Accelerated Failure Time)
- DeepSurv (Neural Network)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


def train_cox(
    train_df: pd.DataFrame,
    feature_cols: list,
    duration_col: str = 'survival_months',
    event_col: str = 'event'
) -> Tuple[Any, Dict]:
    """
    Train Cox Proportional Hazards Regression model.
    
    Parameters
    ----------
    train_df : pd.DataFrame
        Training data
    feature_cols : list
        Feature column names
    duration_col : str
        Survival time column
    event_col : str
        Event indicator column
        
    Returns
    -------
    Tuple[CoxPHFitter, Dict]
        Fitted model and training info
    """
    from lifelines import CoxPHFitter
    
    # Prepare data
    cox_data = train_df[feature_cols + [duration_col, event_col]].copy()
    
    # Fit model
    cph = CoxPHFitter()
    cph.fit(cox_data, duration_col=duration_col, event_col=event_col)
    
    info = {
        'model_type': 'Cox Proportional Hazards',
        'n_samples': len(train_df),
        'n_events': train_df[event_col].sum(),
        'concordance_train': cph.concordance_index_
    }
    
    return cph, info


def train_rsf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    min_samples_leaf: int = 5,
    max_features: str = 'sqrt',
    random_state: int = 42,
    **kwargs
) -> Tuple[Any, Dict]:
    """
    Train Random Survival Forest model.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Structured survival array
    n_estimators : int
        Number of trees (default: 100)
    min_samples_leaf : int
        Minimum samples per leaf (default: 5)
    max_features : str
        Features to consider at each split (default: 'sqrt')
    random_state : int
        Random seed
        
    Returns
    -------
    Tuple[RandomSurvivalForest, Dict]
        Fitted model and training info
    """
    from sksurv.ensemble import RandomSurvivalForest
    
    rsf = RandomSurvivalForest(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=-1,
        **kwargs
    )
    rsf.fit(X_train, y_train)
    
    info = {
        'model_type': 'Random Survival Forest',
        'n_estimators': n_estimators,
        'min_samples_leaf': min_samples_leaf,
        'max_features': max_features,
        'n_samples': len(X_train)
    }
    
    return rsf, info


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    random_state: int = 42,
    **kwargs
) -> Tuple[Any, Dict]:
    """
    Train Gradient Boosting Survival Analysis (Cox-based).
    
    Note: Uses scikit-survival implementation which optimizes Cox Partial Likelihood.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Structured survival array
    n_estimators : int
        Number of boosting rounds (default: 200)
    max_depth : int
        Maximum tree depth (default: 6)
    learning_rate : float
        Learning rate (default: 0.1)
    random_state : int
        Random seed
        
    Returns
    -------
    Tuple[GradientBoostingSurvivalAnalysis, Dict]
        Fitted model and training info
    """
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis
    
    # Use scikit-survival's gradient boosting (Cox-based)
    xgb = GradientBoostingSurvivalAnalysis(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        **kwargs
    )
    xgb.fit(X_train, y_train)
    
    info = {
        'model_type': 'Gradient Boosting Survival Analysis (Cox)',
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'learning_rate': learning_rate,
        'n_samples': len(X_train)
    }
    
    return xgb, info


def train_deepsurv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    num_nodes: list = [32, 32],
    dropout: float = 0.1,
    learning_rate: float = 0.001,
    epochs: int = 100,
    batch_size: int = 256,
    random_state: int = 42
) -> Tuple[Any, Dict]:
    """
    Train DeepSurv neural network model.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Structured survival array
    X_val : np.ndarray, optional
        Validation features
    y_val : np.ndarray, optional
        Validation survival array
    num_nodes : list
        Number of nodes in hidden layers (default: [32, 32])
    dropout : float
        Dropout rate (default: 0.1)
    learning_rate : float
        Learning rate (default: 0.001)
    epochs : int
        Number of training epochs (default: 100)
    batch_size : int
        Batch size (default: 256)
    random_state : int
        Random seed
        
    Returns
    -------
    Tuple[DeepSurv, Dict]
        Fitted model and training info
    """
    import torch
    from pycox.models import CoxPH
    from pycox.preprocessing import label_transforms
    import torchtuples as tt
    
    # Set random seed
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    
    # Prepare data
    X_train_tensor = X_train.astype('float32')
    durations_train = y_train['time'].astype('float32')
    events_train = y_train['event'].astype('float32')
    
    # Build network
    in_features = X_train.shape[1]
    net = tt.practical.MLPVanilla(
        in_features, 
        num_nodes, 
        1,
        batch_norm=True,
        dropout=dropout
    )
    
    # Create model
    model = CoxPH(net, tt.optim.Adam(lr=learning_rate))
    
    # Prepare labels
    y_train_transformed = (durations_train, events_train)
    
    # Train
    if X_val is not None and y_val is not None:
        X_val_tensor = X_val.astype('float32')
        durations_val = y_val['time'].astype('float32')
        events_val = y_val['event'].astype('float32')
        val_data = (X_val_tensor, (durations_val, events_val))
        
        log = model.fit(
            X_train_tensor, y_train_transformed,
            batch_size=batch_size,
            epochs=epochs,
            val_data=val_data,
            verbose=False
        )
    else:
        log = model.fit(
            X_train_tensor, y_train_transformed,
            batch_size=batch_size,
            epochs=epochs,
            verbose=False
        )
    
    # Compute baseline hazards for prediction
    _ = model.compute_baseline_hazards()
    
    info = {
        'model_type': 'DeepSurv',
        'architecture': num_nodes,
        'dropout': dropout,
        'learning_rate': learning_rate,
        'epochs': epochs,
        'n_samples': len(X_train)
    }
    
    return model, info


def predict_risk(model, X: np.ndarray, model_type: str) -> np.ndarray:
    """
    Predict risk scores from a fitted model.
    
    Parameters
    ----------
    model : fitted model object
        Trained survival model
    X : np.ndarray
        Feature matrix
    model_type : str
        Type of model ('cox', 'rsf', 'xgboost', 'deepsurv')
        
    Returns
    -------
    np.ndarray
        Risk scores (higher = higher risk)
    """
    if model_type == 'cox':
        # Cox returns log partial hazard
        X_df = pd.DataFrame(X, columns=model.params_.index)
        return model.predict_partial_hazard(X_df).values
    
    elif model_type in ['rsf', 'xgboost']:
        # scikit-survival models return risk scores directly
        return model.predict(X)
    
    elif model_type == 'deepsurv':
        # DeepSurv returns log hazard ratio
        X_tensor = X.astype('float32')
        return model.predict(X_tensor).flatten()
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_feature_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list,
    model_type: str
) -> pd.DataFrame:
    """
    Calculate permutation feature importance.
    
    Parameters
    ----------
    model : fitted model object
        Trained survival model
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Structured survival array
    feature_names : list
        Names of features
    model_type : str
        Type of model
        
    Returns
    -------
    pd.DataFrame
        Feature importance scores
    """
    from sksurv.metrics import concordance_index_censored
    
    # Baseline C-index
    risk_scores = predict_risk(model, X, model_type)
    baseline_cindex = concordance_index_censored(
        y['event'], y['time'], risk_scores
    )[0]
    
    # Permutation importance
    importances = []
    for i, feat in enumerate(feature_names):
        X_permuted = X.copy()
        np.random.shuffle(X_permuted[:, i])
        
        risk_permuted = predict_risk(model, X_permuted, model_type)
        permuted_cindex = concordance_index_censored(
            y['event'], y['time'], risk_permuted
        )[0]
        
        importance = baseline_cindex - permuted_cindex
        importances.append({
            'feature': feat,
            'importance': importance,
            'importance_pct': 0  # Will calculate after
        })
    
    df_imp = pd.DataFrame(importances)
    total_imp = df_imp['importance'].sum()
    df_imp['importance_pct'] = (df_imp['importance'] / total_imp * 100).round(1)
    df_imp = df_imp.sort_values('importance', ascending=False)
    
    return df_imp
