"""
Data Loading Module
===================
Functions for loading and validating Titanic dataset.

Features:
- Load train and test data
- Missing value summary
- Train/validation splitting with stratification
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

# Get the data directory relative to this file
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_train_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load Titanic training data.

    Parameters
    ----------
    filepath : str, optional
        Path to train.csv. If None, uses default location.

    Returns
    -------
    df : pd.DataFrame
        Training data with all columns
    """
    if filepath is None:
        filepath = os.path.join(DATA_DIR, 'train.csv')

    return pd.read_csv(filepath)


def load_test_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load Titanic test data (for Kaggle submission).

    Parameters
    ----------
    filepath : str, optional
        Path to test.csv. If None, uses default location.

    Returns
    -------
    df : pd.DataFrame
        Test data without Survived column
    """
    if filepath is None:
        filepath = os.path.join(DATA_DIR, 'test.csv')

    return pd.read_csv(filepath)


def get_missing_summary(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Get summary of missing values in DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame

    Returns
    -------
    summary : dict
        Dictionary with column names as keys and missing info as values
    """
    summary = {}

    for col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            summary[col] = {
                'count': missing_count,
                'percentage': missing_count / len(df) * 100
            }

    return summary


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    stratify: bool = True,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and validation sets.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target array
    test_size : float
        Proportion of data for validation
    stratify : bool
        Whether to maintain class distribution
    random_state : int, optional
        Random seed for reproducibility

    Returns
    -------
    X_train, X_val, y_train, y_val : tuple of np.ndarray
        Split data arrays
    """
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = len(y)
    n_test = int(n_samples * test_size)
    n_train = n_samples - n_test

    if stratify:
        # Stratified split
        train_indices = []
        test_indices = []

        for class_val in np.unique(y):
            class_indices = np.where(y == class_val)[0]
            np.random.shuffle(class_indices)

            n_class_test = int(len(class_indices) * test_size)

            test_indices.extend(class_indices[:n_class_test])
            train_indices.extend(class_indices[n_class_test:])

        train_indices = np.array(train_indices)
        test_indices = np.array(test_indices)

        np.random.shuffle(train_indices)
        np.random.shuffle(test_indices)
    else:
        # Random split
        indices = np.random.permutation(n_samples)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_val = X[test_indices]
    y_train = y[train_indices]
    y_val = y[test_indices]

    return X_train, X_val, y_train, y_val


def load_and_prepare_data(
    train_path: Optional[str] = None,
    test_path: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and prepare both train and test datasets.

    Parameters
    ----------
    train_path : str, optional
        Path to training data
    test_path : str, optional
        Path to test data

    Returns
    -------
    train_df, test_df : tuple of pd.DataFrame
        Loaded datasets
    """
    train_df = load_train_data(train_path)
    test_df = load_test_data(test_path)

    return train_df, test_df
