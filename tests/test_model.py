"""
Test Model Module
=================
TDD tests for Titanic classification models.
Tests written FIRST to define expected behavior.

Models:
- Logistic Regression (baseline)
- Random Forest
- XGBoost (with GPU support)
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestTitanicClassifier:
    """Test TitanicClassifier base functionality."""

    def test_classifier_initialization(self):
        """Test classifier initializes correctly."""
        from model import TitanicClassifier

        clf = TitanicClassifier(model_type='logistic')

        assert clf is not None
        assert clf.model_type == 'logistic'

    def test_classifier_fit(self):
        """Test classifier fit method."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X, y)

        assert clf.is_fitted

    def test_classifier_predict(self):
        """Test classifier predict method."""
        from model import TitanicClassifier

        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.randn(20, 5)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X_train, y_train)
        predictions = clf.predict(X_test)

        assert len(predictions) == 20
        assert set(predictions).issubset({0, 1})

    def test_classifier_predict_proba(self):
        """Test classifier predict_proba method."""
        from model import TitanicClassifier

        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.randn(20, 5)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)

        assert proba.shape == (20, 2)
        assert (proba >= 0).all() and (proba <= 1).all()
        np.testing.assert_array_almost_equal(proba.sum(axis=1), np.ones(20))


class TestLogisticRegression:
    """Test Logistic Regression model."""

    def test_logistic_basic_fit(self):
        """Test basic logistic regression fit."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)  # Simple linear boundary

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X, y)

        accuracy = (clf.predict(X) == y).mean()
        assert accuracy > 0.7  # Should do well on simple problem

    def test_logistic_with_regularization(self):
        """Test logistic regression with regularization."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='logistic', C=0.1)  # Strong regularization
        clf.fit(X, y)

        assert clf.is_fitted


class TestRandomForest:
    """Test Random Forest model."""

    def test_rf_basic_fit(self):
        """Test basic Random Forest fit."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='random_forest', n_estimators=10)
        clf.fit(X, y)

        assert clf.is_fitted

    def test_rf_feature_importance(self):
        """Test Random Forest feature importance."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)  # Only first feature matters

        clf = TitanicClassifier(model_type='random_forest', n_estimators=50)
        clf.fit(X, y)

        importance = clf.get_feature_importance()

        assert len(importance) == 5
        assert importance[0] > importance[1]  # First feature most important

    def test_rf_parallel_training(self):
        """Test Random Forest with parallel training."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='random_forest', n_estimators=10, n_jobs=-1)
        clf.fit(X, y)

        assert clf.is_fitted


class TestXGBoost:
    """Test XGBoost model."""

    def test_xgb_basic_fit(self):
        """Test basic XGBoost fit."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='xgboost', n_estimators=10)
        clf.fit(X, y)

        assert clf.is_fitted

    def test_xgb_early_stopping(self):
        """Test XGBoost with early stopping."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(200, 5)
        y = np.random.randint(0, 2, 200)

        clf = TitanicClassifier(
            model_type='xgboost',
            n_estimators=1000,
            early_stopping_rounds=10
        )
        clf.fit(X, y, eval_set=[(X[:50], y[:50])])

        # Should stop before 1000 iterations
        assert clf.is_fitted

    def test_xgb_feature_importance(self):
        """Test XGBoost feature importance."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)

        clf = TitanicClassifier(model_type='xgboost', n_estimators=50)
        clf.fit(X, y)

        importance = clf.get_feature_importance()

        assert len(importance) == 5


class TestModelSelection:
    """Test model selection and comparison."""

    def test_compare_models(self):
        """Test comparing multiple models."""
        from model import compare_models

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        results = compare_models(X, y, cv=3)

        assert 'logistic' in results
        assert 'random_forest' in results
        assert 'xgboost' in results

        for model_name, scores in results.items():
            assert 'accuracy' in scores
            assert 'auc' in scores

    def test_cross_validate_model(self):
        """Test cross-validation for a model."""
        from model import cross_validate_model, TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='logistic')
        scores = cross_validate_model(clf, X, y, cv=5)

        assert 'accuracy' in scores
        assert 'auc' in scores
        assert len(scores['accuracy']) == 5


class TestModelPersistence:
    """Test model saving and loading."""

    def test_save_model(self, tmp_path):
        """Test saving model to file."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X, y)

        filepath = tmp_path / "model.pkl"
        clf.save(str(filepath))

        assert filepath.exists()

    def test_load_model(self, tmp_path):
        """Test loading model from file."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X, y)
        original_preds = clf.predict(X[:10])

        filepath = tmp_path / "model.pkl"
        clf.save(str(filepath))

        loaded_clf = TitanicClassifier.load(str(filepath))
        loaded_preds = loaded_clf.predict(X[:10])

        np.testing.assert_array_equal(original_preds, loaded_preds)


class TestEnsemble:
    """Test ensemble methods."""

    def test_voting_classifier(self):
        """Test voting ensemble classifier."""
        from model import create_ensemble

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        ensemble = create_ensemble(voting='soft')
        ensemble.fit(X, y)

        predictions = ensemble.predict(X)
        assert len(predictions) == 100

    def test_stacking_classifier(self):
        """Test stacking ensemble classifier."""
        from model import create_stacking_ensemble

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        stacking = create_stacking_ensemble()
        stacking.fit(X, y)

        predictions = stacking.predict(X)
        assert len(predictions) == 100


class TestModelEdgeCases:
    """Test edge cases in model module."""

    def test_invalid_model_type(self):
        """Raises ValueError for unknown model type."""
        from model import TitanicClassifier

        with pytest.raises(ValueError, match="Unknown model type"):
            TitanicClassifier(model_type='nonexistent_model')

    def test_get_params(self):
        """Returns correct param dict including model_type and kwargs."""
        from model import TitanicClassifier

        clf = TitanicClassifier(model_type='random_forest', n_estimators=200, max_depth=10)
        params = clf.get_params()

        assert params['model_type'] == 'random_forest'
        assert params['n_estimators'] == 200
        assert params['max_depth'] == 10

    def test_set_params(self):
        """Updates model params and recreates model."""
        from model import TitanicClassifier

        clf = TitanicClassifier(model_type='logistic', C=1.0)
        clf.set_params(C=0.01)

        params = clf.get_params()
        assert params['C'] == 0.01
        # Model should be recreated (not fitted)
        assert clf.is_fitted is False

    def test_logistic_feature_importance(self):
        """Logistic regression returns absolute coefficient values."""
        from model import TitanicClassifier

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)

        clf = TitanicClassifier(model_type='logistic')
        clf.fit(X, y)

        importance = clf.get_feature_importance()
        assert len(importance) == 5
        assert (importance >= 0).all(), "Feature importance should be non-negative (abs values)"
