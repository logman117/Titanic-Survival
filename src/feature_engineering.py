"""
Feature Engineering Module
==========================
Comprehensive feature engineering for Titanic dataset.

Features Created:
- Title: Extracted from Name
- FamilySize: SibSp + Parch + 1
- IsAlone: Binary indicator for solo travelers
- Deck: Extracted from Cabin
- HasCabin: Binary indicator for cabin presence
- FarePerPerson: Fare divided by family size
- AgeBin: Age groups
- FareBin: Fare groups
"""

import re
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional


def extract_title(name: str) -> str:
    """
    Extract title from passenger name.

    Parameters
    ----------
    name : str
        Full passenger name (e.g., "Braund, Mr. Owen Harris")

    Returns
    -------
    title : str
        Extracted title (e.g., "Mr")
    """
    # Match title pattern: word followed by period
    match = re.search(r',\s*([A-Za-z]+)\.', name)
    if match:
        return match.group(1)
    return "Unknown"


def add_title_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Title column to DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Name column

    Returns
    -------
    df : pd.DataFrame
        DataFrame with Title column added
    """
    df = df.copy()
    df['Title'] = df['Name'].apply(extract_title)
    return df


def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add family-related features.

    Features:
    - FamilySize: Total family members including self
    - IsAlone: 1 if traveling alone, 0 otherwise
    - FamilySizeCategory: Alone, Small, or Large

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with SibSp and Parch columns

    Returns
    -------
    df : pd.DataFrame
        DataFrame with family features added
    """
    df = df.copy()

    # Family size including self
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Is traveling alone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Family size category
    def categorize_family_size(size):
        if size == 1:
            return 'Alone'
        elif size <= 4:
            return 'Small'
        else:
            return 'Large'

    df['FamilySizeCategory'] = df['FamilySize'].apply(categorize_family_size)

    return df


def impute_age(df: pd.DataFrame, method: str = 'median') -> pd.DataFrame:
    """
    Impute missing Age values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Age column
    method : str
        Imputation method: 'median' or 'group'

    Returns
    -------
    df : pd.DataFrame
        DataFrame with imputed Age values
    """
    df = df.copy()

    if method == 'median':
        median_age = df['Age'].median()
        df['Age'] = df['Age'].fillna(median_age)

    elif method == 'group':
        # Impute by Pclass and Sex group medians
        for pclass in df['Pclass'].unique():
            for sex in df['Sex'].unique():
                mask = (df['Pclass'] == pclass) & (df['Sex'] == sex)
                group_median = df.loc[mask, 'Age'].median()

                # Fill missing ages in this group
                missing_mask = mask & df['Age'].isnull()
                df.loc[missing_mask, 'Age'] = group_median

        # Fill any remaining with overall median
        df['Age'] = df['Age'].fillna(df['Age'].median())

    return df


def create_age_bins(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create age bin categories.

    Bins:
    - Child: 0-12
    - Teen: 13-19
    - Young Adult: 20-35
    - Adult: 36-60
    - Senior: 60+

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Age column

    Returns
    -------
    df : pd.DataFrame
        DataFrame with AgeBin column added
    """
    df = df.copy()

    def categorize_age(age):
        if age <= 12:
            return 'Child'
        elif age <= 19:
            return 'Teen'
        elif age <= 35:
            return 'Young Adult'
        elif age <= 60:
            return 'Adult'
        else:
            return 'Senior'

    df['AgeBin'] = df['Age'].apply(categorize_age)

    return df


def extract_cabin_deck(cabin) -> str:
    """
    Extract deck letter from Cabin number.

    Parameters
    ----------
    cabin : str or None
        Cabin value (e.g., "C85", "B57 B59")

    Returns
    -------
    deck : str
        Deck letter or "Unknown"
    """
    if pd.isna(cabin) or cabin is None:
        return "Unknown"

    # Get first character (deck letter)
    return str(cabin)[0]


def add_cabin_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cabin-related features.

    Features:
    - Deck: Deck letter from cabin
    - HasCabin: Binary indicator

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Cabin column

    Returns
    -------
    df : pd.DataFrame
        DataFrame with cabin features added
    """
    df = df.copy()

    df['Deck'] = df['Cabin'].apply(extract_cabin_deck)
    df['HasCabin'] = df['Cabin'].notna().astype(int)

    return df


def add_fare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add fare-related features.

    Features:
    - FarePerPerson: Fare divided by family size
    - FareBin: Fare category

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Fare, SibSp, Parch columns

    Returns
    -------
    df : pd.DataFrame
        DataFrame with fare features added
    """
    df = df.copy()

    # Calculate family size if not present
    if 'FamilySize' not in df.columns:
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']

    # Fare bins
    def categorize_fare(fare):
        if fare <= 10:
            return 'Low'
        elif fare <= 50:
            return 'Medium'
        elif fare <= 100:
            return 'High'
        else:
            return 'VeryHigh'

    df['FareBin'] = df['Fare'].apply(categorize_fare)

    return df


def impute_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing Embarked values with mode.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Embarked column

    Returns
    -------
    df : pd.DataFrame
        DataFrame with imputed Embarked
    """
    df = df.copy()
    mode_embarked = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(mode_embarked)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply complete feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Titanic DataFrame

    Returns
    -------
    df : pd.DataFrame
        DataFrame with all engineered features
    """
    df = df.copy()

    # Add title
    if 'Name' in df.columns:
        df = add_title_feature(df)

    # Add family features
    if 'SibSp' in df.columns and 'Parch' in df.columns:
        df = add_family_features(df)

    # Impute age
    if 'Age' in df.columns:
        df = impute_age(df, method='group')
        df = create_age_bins(df)

    # Add cabin features
    if 'Cabin' in df.columns:
        df = add_cabin_features(df)

    # Add fare features
    if 'Fare' in df.columns:
        # Fill missing fare with median first
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        df = add_fare_features(df)

    # Impute embarked
    if 'Embarked' in df.columns:
        df = impute_embarked(df)

    return df


def encode_categorical(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Encode categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with categorical columns
    columns : list of str, optional
        Columns to encode. If None, encode all object columns.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with encoded columns
    """
    df = df.copy()

    if columns is None:
        columns = df.select_dtypes(include=['object']).columns.tolist()

    for col in columns:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df.drop(col, axis=1), dummies], axis=1)

    return df


def get_feature_matrix(
    df: pd.DataFrame,
    target_col: str = 'Survived',
    feature_names: Optional[List[str]] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Get numeric feature matrix for modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Engineered DataFrame
    target_col : str
        Target column name (will be excluded)
    feature_names : list of str, optional
        Expected feature names (for ensuring consistency between train/test)

    Returns
    -------
    X : np.ndarray
        Feature matrix
    feature_names : list of str
        Names of features in X
    """
    # Drop non-feature columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', target_col]
    drop_cols = [c for c in drop_cols if c in df.columns]

    df_features = df.drop(columns=drop_cols, errors='ignore')

    # Encode categorical
    df_encoded = encode_categorical(df_features)

    # Convert to numeric, coercing errors
    for col in df_encoded.columns:
        df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')

    # Fill any remaining NaN with 0
    df_encoded = df_encoded.fillna(0)

    # If feature_names provided, ensure consistency
    if feature_names is not None:
        # Add missing columns with 0s
        for col in feature_names:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        # Reorder to match expected features and drop extras
        df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)

    out_feature_names = df_encoded.columns.tolist()
    X = df_encoded.values.astype(np.float64)

    return X, out_feature_names


def drop_low_variance(df: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    """
    Drop columns with low variance.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (numeric columns only)
    threshold : float
        Minimum variance to keep column

    Returns
    -------
    df : pd.DataFrame
        DataFrame with low variance columns removed
    """
    df = df.copy()

    # Only consider numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    low_var_cols = []
    for col in numeric_cols:
        if df[col].var() < threshold:
            low_var_cols.append(col)

    return df.drop(columns=low_var_cols)


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get correlation matrix for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame

    Returns
    -------
    corr : pd.DataFrame
        Correlation matrix
    """
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr()
