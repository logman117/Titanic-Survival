"""
Test Integration / End-to-End Pipeline
=======================================
Integration tests running the full Titanic pipeline on real data.

Tests:
- Full pipeline: load -> engineer -> train -> predict
- Feature consistency between train and test
- Submission format validation
- Engineered features have no NaN
- Feature matrix is all numeric
- All model types work end-to-end
- AUC and accuracy above thresholds
- Cross-validation on real data
- Feature importance length matches features
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture(scope="module")
def train_df():
    """Load raw training data."""
    from data_loader import load_train_data
    return load_train_data()


@pytest.fixture(scope="module")
def test_df():
    """Load raw test data."""
    from data_loader import load_test_data
    return load_test_data()


@pytest.fixture(scope="module")
def engineered_train(train_df):
    """Engineer features on training data."""
    from feature_engineering import engineer_features
    return engineer_features(train_df)


@pytest.fixture(scope="module")
def engineered_test(test_df):
    """Engineer features on test data."""
    from feature_engineering import engineer_features
    return engineer_features(test_df)


@pytest.fixture(scope="module")
def train_matrix(engineered_train):
    """Get feature matrix and target from training data."""
    from feature_engineering import get_feature_matrix
    y = engineered_train['Survived'].values
    X, feature_names = get_feature_matrix(engineered_train)
    return X, y, feature_names


class TestFullPipeline:
    """Test the complete pipeline end-to-end."""

    def test_full_pipeline_load_to_predict(self, train_matrix):
        """Full pipeline: load -> engineer -> train -> predict."""
        from model import TitanicClassifier

        X, y, _ = train_matrix

        clf = TitanicClassifier(model_type='random_forest', n_estimators=50, random_state=42)
        clf.fit(X, y)
        predictions = clf.predict(X)

        assert len(predictions) == len(y)
        assert set(predictions).issubset({0, 1})

    def test_feature_consistency_train_test(self, engineered_train, engineered_test):
        """Train and test get the same feature columns after encoding."""
        from feature_engineering import get_feature_matrix

        X_train, train_features = get_feature_matrix(engineered_train)
        X_test, test_features = get_feature_matrix(
            engineered_test, target_col='Survived', feature_names=train_features
        )

        assert train_features == test_features
        assert X_train.shape[1] == X_test.shape[1]

    def test_submission_format_valid(self, engineered_train, engineered_test):
        """Generated submission has correct format (418 rows, binary predictions)."""
        from feature_engineering import get_feature_matrix
        from model import TitanicClassifier
        from evaluation import create_submission, validate_submission

        X_train, train_features = get_feature_matrix(engineered_train)
        y_train = engineered_train['Survived'].values
        X_test, _ = get_feature_matrix(
            engineered_test, target_col='Survived', feature_names=train_features
        )

        clf = TitanicClassifier(model_type='logistic', random_state=42)
        clf.fit(X_train, y_train)
        predictions = clf.predict(X_test)

        passenger_ids = engineered_test['PassengerId'].values
        submission = create_submission(passenger_ids, predictions)

        assert validate_submission(submission)
        assert len(submission) == 418
        assert set(submission['Survived'].unique()).issubset({0, 1})


class TestFeatureQuality:
    """Test quality of engineered features."""

    def test_engineered_features_no_nulls(self, train_matrix):
        """No NaN values in feature matrix after full pipeline."""
        X, _, _ = train_matrix

        assert not np.isnan(X).any(), "Feature matrix contains NaN values"

    def test_feature_matrix_all_numeric(self, train_matrix):
        """Feature matrix contains only numeric values."""
        X, _, _ = train_matrix

        assert X.dtype in [np.float64, np.float32, np.int64, np.int32], (
            f"Feature matrix dtype is {X.dtype}, expected numeric"
        )
        assert np.isfinite(X).all(), "Feature matrix contains infinite values"


class TestAllModelTypes:
    """Test all model types work end-to-end on real data."""

    @pytest.mark.parametrize("model_type,kwargs", [
        ("logistic", {"random_state": 42}),
        ("random_forest", {"n_estimators": 50, "random_state": 42}),
        ("xgboost", {"n_estimators": 50, "random_state": 42}),
    ])
    def test_pipeline_with_all_model_types(self, train_matrix, model_type, kwargs):
        """Each model type works through the full pipeline."""
        from model import TitanicClassifier
        from data_loader import split_data
        from evaluation import calculate_accuracy

        X, y, _ = train_matrix
        X_train, X_test, y_train, y_test = split_data(
            X, y, test_size=0.2, stratify=True, random_state=42
        )

        clf = TitanicClassifier(model_type=model_type, **kwargs)
        clf.fit(X_train, y_train)
        predictions = clf.predict(X_test)

        acc = calculate_accuracy(y_test, predictions)
        assert acc > 0.5, f"{model_type} accuracy ({acc:.3f}) below random chance"


class TestPerformanceThresholds:
    """Test that model achieves minimum performance on real data."""

    def test_real_data_auc_above_threshold(self, train_matrix):
        """AUC > 0.75 on validation split (sanity check)."""
        from model import TitanicClassifier
        from data_loader import split_data
        from evaluation import calculate_auc

        X, y, _ = train_matrix
        X_train, X_test, y_train, y_test = split_data(
            X, y, test_size=0.2, stratify=True, random_state=42
        )

        clf = TitanicClassifier(model_type='random_forest', n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        y_proba = clf.predict_proba(X_test)[:, 1]

        auc = calculate_auc(y_test, y_proba)
        assert auc > 0.75, f"AUC ({auc:.3f}) below 0.75 threshold"

    def test_real_data_accuracy_above_threshold(self, train_matrix):
        """Accuracy > 0.75 on validation split."""
        from model import TitanicClassifier
        from data_loader import split_data
        from evaluation import calculate_accuracy

        X, y, _ = train_matrix
        X_train, X_test, y_train, y_test = split_data(
            X, y, test_size=0.2, stratify=True, random_state=42
        )

        clf = TitanicClassifier(model_type='random_forest', n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        acc = calculate_accuracy(y_test, clf.predict(X_test))

        assert acc > 0.75, f"Accuracy ({acc:.3f}) below 0.75 threshold"


class TestCrossValidationReal:
    """Test cross-validation on real data."""

    def test_cross_validate_on_real_data(self, train_matrix):
        """CV on real data produces 5 valid fold scores."""
        from model import TitanicClassifier, cross_validate_model

        X, y, _ = train_matrix

        np.random.seed(42)
        clf = TitanicClassifier(model_type='logistic', random_state=42)
        scores = cross_validate_model(clf, X, y, cv=5)

        assert len(scores['accuracy']) == 5
        assert len(scores['auc']) == 5
        for acc in scores['accuracy']:
            assert 0.0 <= acc <= 1.0
        for auc in scores['auc']:
            assert 0.0 <= auc <= 1.0


class TestFeatureImportance:
    """Test feature importance on real data."""

    def test_feature_importance_matches_features(self, train_matrix):
        """Feature importance length matches feature count."""
        from model import TitanicClassifier

        X, y, feature_names = train_matrix

        clf = TitanicClassifier(model_type='random_forest', n_estimators=50, random_state=42)
        clf.fit(X, y)

        importance = clf.get_feature_importance()
        assert len(importance) == len(feature_names), (
            f"Importance length ({len(importance)}) != feature count ({len(feature_names)})"
        )
