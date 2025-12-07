"""
Test Feature Engineering Module
===============================
TDD tests for Titanic feature engineering.
Tests written FIRST to define expected behavior.

Feature Engineering:
- Title extraction from Name
- Family size calculation
- Age imputation
- Cabin deck extraction
- Fare binning
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestTitleExtraction:
    """Test title extraction from Name column."""

    def test_extract_mr(self):
        """Test extracting Mr. title."""
        from feature_engineering import extract_title

        name = "Braund, Mr. Owen Harris"
        title = extract_title(name)

        assert title == "Mr"

    def test_extract_mrs(self):
        """Test extracting Mrs. title."""
        from feature_engineering import extract_title

        name = "Cumings, Mrs. John Bradley (Florence Briggs Thayer)"
        title = extract_title(name)

        assert title == "Mrs"

    def test_extract_miss(self):
        """Test extracting Miss. title."""
        from feature_engineering import extract_title

        name = "Heikkinen, Miss. Laina"
        title = extract_title(name)

        assert title == "Miss"

    def test_extract_master(self):
        """Test extracting Master title."""
        from feature_engineering import extract_title

        name = "Palsson, Master. Gosta Leonard"
        title = extract_title(name)

        assert title == "Master"

    def test_extract_rare_title(self):
        """Test extracting rare titles like Dr., Rev., etc."""
        from feature_engineering import extract_title

        assert extract_title("Byles, Rev. Thomas Roussel Davids") == "Rev"
        assert extract_title("Minahan, Dr. William Edward") == "Dr"

    def test_add_title_column(self):
        """Test adding Title column to DataFrame."""
        from feature_engineering import add_title_feature

        df = pd.DataFrame({
            'Name': [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley",
                "Heikkinen, Miss. Laina"
            ]
        })

        df = add_title_feature(df)

        assert 'Title' in df.columns
        assert list(df['Title']) == ['Mr', 'Mrs', 'Miss']


class TestFamilyFeatures:
    """Test family-related feature engineering."""

    def test_family_size(self):
        """Test FamilySize calculation."""
        from feature_engineering import add_family_features

        df = pd.DataFrame({
            'SibSp': [1, 0, 2],
            'Parch': [0, 0, 1]
        })

        df = add_family_features(df)

        assert 'FamilySize' in df.columns
        # FamilySize = SibSp + Parch + 1 (self)
        assert list(df['FamilySize']) == [2, 1, 4]

    def test_is_alone(self):
        """Test IsAlone feature."""
        from feature_engineering import add_family_features

        df = pd.DataFrame({
            'SibSp': [1, 0, 2],
            'Parch': [0, 0, 1]
        })

        df = add_family_features(df)

        assert 'IsAlone' in df.columns
        assert list(df['IsAlone']) == [0, 1, 0]

    def test_family_size_category(self):
        """Test FamilySizeCategory feature."""
        from feature_engineering import add_family_features

        df = pd.DataFrame({
            'SibSp': [0, 1, 4, 6],
            'Parch': [0, 1, 2, 4]
        })

        df = add_family_features(df)

        assert 'FamilySizeCategory' in df.columns
        # 1 = Alone, 2-4 = Small, 5+ = Large
        expected = ['Alone', 'Small', 'Large', 'Large']
        assert list(df['FamilySizeCategory']) == expected


class TestAgeImputation:
    """Test age imputation strategies."""

    def test_impute_age_median(self):
        """Test median age imputation."""
        from feature_engineering import impute_age

        df = pd.DataFrame({
            'Age': [25.0, 30.0, None, 35.0, None],
            'Pclass': [1, 2, 1, 3, 2],
            'Sex': ['male', 'female', 'male', 'female', 'male']
        })

        df_imputed = impute_age(df, method='median')

        assert df_imputed['Age'].isnull().sum() == 0
        assert df_imputed['Age'].iloc[2] == 30.0  # Median

    def test_impute_age_by_group(self):
        """Test group-based age imputation (by Pclass, Sex)."""
        from feature_engineering import impute_age

        df = pd.DataFrame({
            'Age': [25.0, 30.0, None, 35.0, None, 40.0],
            'Pclass': [1, 1, 1, 2, 2, 2],
            'Sex': ['male', 'male', 'male', 'female', 'female', 'female']
        })

        df_imputed = impute_age(df, method='group')

        assert df_imputed['Age'].isnull().sum() == 0
        # Should use group median: Pclass=1, Sex=male -> median(25, 30) = 27.5
        assert df_imputed['Age'].iloc[2] == 27.5

    def test_age_bin_creation(self):
        """Test creating age bins."""
        from feature_engineering import create_age_bins

        df = pd.DataFrame({
            'Age': [5, 15, 25, 45, 65]
        })

        df = create_age_bins(df)

        assert 'AgeBin' in df.columns
        expected = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
        assert list(df['AgeBin']) == expected


class TestCabinFeatures:
    """Test cabin-related feature engineering."""

    def test_extract_cabin_deck(self):
        """Test extracting deck from Cabin."""
        from feature_engineering import extract_cabin_deck

        assert extract_cabin_deck("C85") == "C"
        assert extract_cabin_deck("E46") == "E"
        assert extract_cabin_deck("B57 B59 B63 B66") == "B"  # Multiple cabins

    def test_handle_missing_cabin(self):
        """Test handling missing Cabin values."""
        from feature_engineering import extract_cabin_deck

        assert extract_cabin_deck(None) == "Unknown"
        assert extract_cabin_deck(np.nan) == "Unknown"

    def test_add_deck_feature(self):
        """Test adding Deck column to DataFrame."""
        from feature_engineering import add_cabin_features

        df = pd.DataFrame({
            'Cabin': ['C85', None, 'E46', 'B57 B59']
        })

        df = add_cabin_features(df)

        assert 'Deck' in df.columns
        assert list(df['Deck']) == ['C', 'Unknown', 'E', 'B']

    def test_has_cabin_feature(self):
        """Test HasCabin binary feature."""
        from feature_engineering import add_cabin_features

        df = pd.DataFrame({
            'Cabin': ['C85', None, 'E46', None]
        })

        df = add_cabin_features(df)

        assert 'HasCabin' in df.columns
        assert list(df['HasCabin']) == [1, 0, 1, 0]


class TestFareFeatures:
    """Test fare-related feature engineering."""

    def test_fare_per_person(self):
        """Test FarePerPerson calculation."""
        from feature_engineering import add_fare_features

        df = pd.DataFrame({
            'Fare': [100.0, 50.0, 200.0],
            'SibSp': [1, 0, 3],
            'Parch': [0, 0, 1]
        })

        df = add_fare_features(df)

        assert 'FarePerPerson' in df.columns
        # FarePerPerson = Fare / FamilySize
        expected = [50.0, 50.0, 40.0]  # 100/2, 50/1, 200/5
        np.testing.assert_array_almost_equal(df['FarePerPerson'], expected)

    def test_fare_binning(self):
        """Test fare binning."""
        from feature_engineering import add_fare_features

        df = pd.DataFrame({
            'Fare': [5.0, 15.0, 60.0, 200.0],
            'SibSp': [0, 0, 0, 0],
            'Parch': [0, 0, 0, 0]
        })

        df = add_fare_features(df)

        assert 'FareBin' in df.columns
        # Low (<= 10), Medium (10-50), High (50-100), VeryHigh (> 100)
        expected = ['Low', 'Medium', 'High', 'VeryHigh']
        assert list(df['FareBin']) == expected

    def test_fare_zero_handling(self):
        """Test handling zero fare."""
        from feature_engineering import add_fare_features

        df = pd.DataFrame({
            'Fare': [0.0, 10.0],
            'SibSp': [0, 0],
            'Parch': [0, 0]
        })

        df = add_fare_features(df)

        # Zero fare should still work
        assert not df['FarePerPerson'].isnull().any()


class TestEmbarkedFeatures:
    """Test embarked-related feature engineering."""

    def test_impute_embarked(self):
        """Test imputing missing Embarked values."""
        from feature_engineering import impute_embarked

        df = pd.DataFrame({
            'Embarked': ['S', 'C', None, 'S', 'Q']
        })

        df_imputed = impute_embarked(df)

        assert df_imputed['Embarked'].isnull().sum() == 0
        assert df_imputed['Embarked'].iloc[2] == 'S'  # Most common


class TestFeaturePipeline:
    """Test complete feature engineering pipeline."""

    def test_engineer_all_features(self):
        """Test complete feature engineering pipeline."""
        from feature_engineering import engineer_features

        df = pd.DataFrame({
            'PassengerId': [1, 2, 3],
            'Pclass': [3, 1, 3],
            'Name': [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley",
                "Heikkinen, Miss. Laina"
            ],
            'Sex': ['male', 'female', 'female'],
            'Age': [22.0, 38.0, None],
            'SibSp': [1, 1, 0],
            'Parch': [0, 0, 0],
            'Ticket': ['A/5 21171', 'PC 17599', 'STON/O2. 3101282'],
            'Fare': [7.25, 71.28, 7.92],
            'Cabin': [None, 'C85', None],
            'Embarked': ['S', 'C', 'S']
        })

        df_engineered = engineer_features(df)

        # Check new features exist
        expected_features = ['Title', 'FamilySize', 'IsAlone', 'Deck', 'HasCabin']
        for feat in expected_features:
            assert feat in df_engineered.columns, f"Missing feature: {feat}"

        # Check no missing ages after imputation
        assert df_engineered['Age'].isnull().sum() == 0

    def test_get_feature_matrix(self):
        """Test getting numeric feature matrix for modeling."""
        from feature_engineering import get_feature_matrix

        df = pd.DataFrame({
            'Pclass': [1, 2, 3],
            'Sex': ['male', 'female', 'male'],
            'Age': [25.0, 30.0, 35.0],
            'Fare': [100.0, 50.0, 20.0],
            'Title': ['Mr', 'Mrs', 'Mr'],
            'FamilySize': [1, 2, 1]
        })

        X, feature_names = get_feature_matrix(df)

        assert isinstance(X, np.ndarray)
        assert X.shape[0] == 3
        assert len(feature_names) == X.shape[1]

    def test_encode_categorical(self):
        """Test encoding categorical variables."""
        from feature_engineering import encode_categorical

        df = pd.DataFrame({
            'Sex': ['male', 'female', 'male'],
            'Embarked': ['S', 'C', 'Q']
        })

        df_encoded = encode_categorical(df, columns=['Sex', 'Embarked'])

        # Sex should be encoded (original column dropped, dummy added)
        # With drop_first=True, we get Sex_male (female is dropped)
        has_sex_dummy = any('Sex_' in col for col in df_encoded.columns)
        assert has_sex_dummy, f"Expected Sex dummy column, got: {df_encoded.columns.tolist()}"


class TestFeatureSelection:
    """Test feature selection utilities."""

    def test_drop_low_variance(self):
        """Test dropping low variance features."""
        from feature_engineering import drop_low_variance

        df = pd.DataFrame({
            'A': [1, 1, 1, 1, 1],  # Zero variance
            'B': [1, 2, 3, 4, 5],  # High variance
            'C': [1, 1, 1, 1, 2]   # Low variance
        })

        df_filtered = drop_low_variance(df, threshold=0.1)

        assert 'A' not in df_filtered.columns
        assert 'B' in df_filtered.columns

    def test_get_correlation_matrix(self):
        """Test getting correlation matrix."""
        from feature_engineering import get_correlation_matrix

        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': [2, 4, 6, 8, 10],  # Perfectly correlated with A
            'C': [5, 4, 3, 2, 1]   # Negatively correlated with A
        })

        corr = get_correlation_matrix(df)

        assert corr.loc['A', 'B'] == pytest.approx(1.0)
        assert corr.loc['A', 'C'] == pytest.approx(-1.0)
