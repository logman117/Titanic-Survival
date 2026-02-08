"""
Test Bayesian Optimizer Module
==============================
TDD tests for Bayesian hyperparameter optimization using Optuna.

Tests:
- cross_validate_with_params() returns valid AUC
- BayesianOptimizer initialization
- optimize() returns valid params
- get_best_model() returns a TitanicClassifier
- get_optimization_history() returns trial data
- get_feature_importance_cv() returns importance dict
- Error handling for premature calls
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture
def simple_dataset():
    """Create a simple binary classification dataset."""
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


@pytest.fixture
def feature_names():
    """Feature names for the simple dataset."""
    return ['feat_0', 'feat_1', 'feat_2', 'feat_3', 'feat_4']


class TestCrossValidateWithParams:
    """Test the cross_validate_with_params function."""

    def test_returns_mean_and_std(self, simple_dataset):
        """Test that cross_validate_with_params returns mean and std AUC."""
        from bayesian_optimizer import cross_validate_with_params

        X, y = simple_dataset
        params = {'model_type': 'logistic', 'random_state': 42}

        mean_auc, std_auc = cross_validate_with_params(X, y, params, n_folds=3)

        assert isinstance(mean_auc, float)
        assert isinstance(std_auc, float)
        assert 0.0 <= mean_auc <= 1.0
        assert std_auc >= 0.0

    def test_good_model_has_high_auc(self, simple_dataset):
        """Test that a good model achieves high AUC on separable data."""
        from bayesian_optimizer import cross_validate_with_params

        X, y = simple_dataset
        params = {'model_type': 'random_forest', 'n_estimators': 50, 'random_state': 42}

        mean_auc, _ = cross_validate_with_params(X, y, params, n_folds=3)

        assert mean_auc > 0.7

    def test_different_folds(self, simple_dataset):
        """Test cross-validation with different fold counts."""
        from bayesian_optimizer import cross_validate_with_params

        X, y = simple_dataset
        params = {'model_type': 'logistic', 'random_state': 42}

        mean_3, _ = cross_validate_with_params(X, y, params, n_folds=3)
        mean_5, _ = cross_validate_with_params(X, y, params, n_folds=5)

        # Both should be valid AUC scores
        assert 0.0 <= mean_3 <= 1.0
        assert 0.0 <= mean_5 <= 1.0


class TestBayesianOptimizerInit:
    """Test BayesianOptimizer initialization."""

    def test_initialization(self, simple_dataset):
        """Test BayesianOptimizer initializes correctly."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)

        assert optimizer.X is not None
        assert optimizer.y is not None
        assert optimizer.n_folds == 3
        assert optimizer.random_state == 42
        assert optimizer.best_params is None
        assert optimizer.study is None

    def test_initialization_without_optuna_check(self, simple_dataset):
        """Test that optimizer stores data as numpy arrays."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y)

        assert isinstance(optimizer.X, np.ndarray)
        assert isinstance(optimizer.y, np.ndarray)


class TestBayesianOptimizerOptimize:
    """Test the optimize method."""

    def test_optimize_returns_params(self, simple_dataset):
        """Test optimize() runs and returns a params dict."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)

        best_params = optimizer.optimize(n_trials=5, verbose=False)

        assert isinstance(best_params, dict)
        assert 'model_type' in best_params

    def test_optimize_sets_best_score(self, simple_dataset):
        """Test that optimize sets best_score."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        assert optimizer.best_score is not None
        assert 0.0 <= optimizer.best_score <= 1.0

    def test_optimize_creates_study(self, simple_dataset):
        """Test that optimize creates an Optuna study."""
        from bayesian_optimizer import BayesianOptimizer
        import optuna

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        assert optimizer.study is not None
        assert isinstance(optimizer.study, optuna.Study)


class TestGetBestModel:
    """Test get_best_model method."""

    def test_returns_titanic_classifier(self, simple_dataset):
        """Test get_best_model() returns a TitanicClassifier."""
        from bayesian_optimizer import BayesianOptimizer
        from model import TitanicClassifier

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        model = optimizer.get_best_model()

        assert isinstance(model, TitanicClassifier)

    def test_best_model_can_fit_predict(self, simple_dataset):
        """Test that the best model can fit and predict."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        model = optimizer.get_best_model()
        model.fit(X, y)
        predictions = model.predict(X)

        assert len(predictions) == len(y)
        assert set(predictions).issubset({0, 1})

    def test_raises_before_optimize(self, simple_dataset):
        """Test get_best_model() raises ValueError before optimize()."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)

        with pytest.raises(ValueError, match="Must run optimize"):
            optimizer.get_best_model()


class TestGetOptimizationHistory:
    """Test get_optimization_history method."""

    def test_returns_history_dict(self, simple_dataset):
        """Test get_optimization_history() returns trial/value/best_value lists."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        history = optimizer.get_optimization_history()

        assert 'trial' in history
        assert 'value' in history
        assert 'best_value' in history
        assert len(history['trial']) == len(history['value']) == len(history['best_value'])
        assert len(history['trial']) > 0

    def test_best_values_monotonically_increasing(self, simple_dataset):
        """Test that best_value is monotonically non-decreasing."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=8, verbose=False)

        history = optimizer.get_optimization_history()
        best_values = history['best_value']

        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i - 1]

    def test_raises_before_optimize(self, simple_dataset):
        """Test get_optimization_history() raises ValueError before optimize()."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)

        with pytest.raises(ValueError, match="Must run optimize"):
            optimizer.get_optimization_history()


class TestGetFeatureImportanceCV:
    """Test get_feature_importance_cv method."""

    def test_returns_importance_dict(self, simple_dataset, feature_names):
        """Test get_feature_importance_cv() returns a dict of feature importances."""
        from bayesian_optimizer import BayesianOptimizer

        X, y = simple_dataset
        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        importance = optimizer.get_feature_importance_cv(feature_names)

        assert isinstance(importance, dict)
        assert len(importance) == len(feature_names)
        for name in feature_names:
            assert name in importance
            assert isinstance(importance[name], (int, float, np.floating))
