"""
Test Data Loading Module
========================
TDD tests for Titanic data loading and validation.
Tests written FIRST to define expected behavior.

Tests:
- Data loading from CSV
- Column validation
- Missing value detection
- Data type validation
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestDataLoading:
    """Test data loading functionality."""

    def test_load_train_data(self):
        """Test loading training data."""
        from data_loader import load_train_data

        df = load_train_data()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 891
        assert 'Survived' in df.columns

    def test_load_test_data(self):
        """Test loading test data."""
        from data_loader import load_test_data

        df = load_test_data()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 418
        assert 'Survived' not in df.columns

    def test_required_columns_present(self):
        """Test that required columns are present."""
        from data_loader import load_train_data

        df = load_train_data()
        required_columns = [
            'PassengerId', 'Survived', 'Pclass', 'Name', 'Sex',
            'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'
        ]

        for col in required_columns:
            assert col in df.columns, f"Missing column: {col}"

    def test_target_is_binary(self):
        """Test that Survived is binary (0/1)."""
        from data_loader import load_train_data

        df = load_train_data()

        assert set(df['Survived'].unique()) == {0, 1}

    def test_passenger_class_values(self):
        """Test Pclass has valid values (1, 2, 3)."""
        from data_loader import load_train_data

        df = load_train_data()

        assert set(df['Pclass'].unique()) == {1, 2, 3}

    def test_sex_values(self):
        """Test Sex has valid values."""
        from data_loader import load_train_data

        df = load_train_data()

        assert set(df['Sex'].unique()) == {'male', 'female'}


class TestMissingValues:
    """Test missing value detection and handling."""

    def test_age_has_missing_values(self):
        """Test that Age column has missing values."""
        from data_loader import load_train_data

        df = load_train_data()

        assert df['Age'].isnull().sum() > 0
        assert df['Age'].isnull().sum() == 177  # Known value

    def test_cabin_has_missing_values(self):
        """Test that Cabin column has missing values."""
        from data_loader import load_train_data

        df = load_train_data()

        assert df['Cabin'].isnull().sum() > 0
        assert df['Cabin'].isnull().sum() == 687  # Known value

    def test_embarked_has_missing_values(self):
        """Test that Embarked column has a few missing values."""
        from data_loader import load_train_data

        df = load_train_data()

        assert df['Embarked'].isnull().sum() == 2  # Known value

    def test_get_missing_summary(self):
        """Test getting missing value summary."""
        from data_loader import get_missing_summary

        df = pd.DataFrame({
            'A': [1, 2, None, 4],
            'B': [None, None, 3, 4],
            'C': [1, 2, 3, 4]
        })

        summary = get_missing_summary(df)

        assert 'A' in summary
        assert 'B' in summary
        assert 'C' not in summary  # No missing values
        assert summary['A']['count'] == 1
        assert summary['B']['count'] == 2


class TestDataValidation:
    """Test data validation functionality."""

    def test_age_range(self):
        """Test Age values are in reasonable range."""
        from data_loader import load_train_data

        df = load_train_data()
        valid_ages = df['Age'].dropna()

        assert valid_ages.min() >= 0
        assert valid_ages.max() <= 100

    def test_fare_positive(self):
        """Test Fare values are non-negative."""
        from data_loader import load_train_data

        df = load_train_data()

        assert (df['Fare'] >= 0).all()

    def test_sibsp_parch_non_negative(self):
        """Test SibSp and Parch are non-negative integers."""
        from data_loader import load_train_data

        df = load_train_data()

        assert (df['SibSp'] >= 0).all()
        assert (df['Parch'] >= 0).all()

    def test_passenger_id_unique(self):
        """Test PassengerId is unique."""
        from data_loader import load_train_data

        df = load_train_data()

        assert df['PassengerId'].nunique() == len(df)


class TestDataSplitting:
    """Test train/validation splitting."""

    def test_split_data_shapes(self):
        """Test data split produces correct shapes."""
        from data_loader import split_data

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.2, random_state=42)

        # Check total samples preserved
        assert len(X_train) + len(X_val) == 100
        assert len(y_train) + len(y_val) == 100
        # Check approximate split (stratification may cause slight variance)
        assert 15 <= len(X_val) <= 25
        assert 75 <= len(X_train) <= 85

    def test_split_data_stratification(self):
        """Test split maintains class distribution."""
        from data_loader import split_data

        X = np.random.randn(100, 5)
        y = np.array([0] * 60 + [1] * 40)  # 60% class 0, 40% class 1

        X_train, X_val, y_train, y_val = split_data(
            X, y, test_size=0.2, stratify=True, random_state=42
        )

        # Check proportions are maintained
        train_ratio = y_train.mean()
        val_ratio = y_val.mean()

        assert abs(train_ratio - 0.4) < 0.1
        assert abs(val_ratio - 0.4) < 0.1

    def test_split_reproducibility(self):
        """Test split is reproducible with random_state."""
        from data_loader import split_data

        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        X_train1, X_val1, _, _ = split_data(X, y, test_size=0.2, random_state=42)
        X_train2, X_val2, _, _ = split_data(X, y, test_size=0.2, random_state=42)

        np.testing.assert_array_equal(X_train1, X_train2)
        np.testing.assert_array_equal(X_val1, X_val2)
