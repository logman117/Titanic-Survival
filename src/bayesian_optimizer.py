"""
Bayesian Optimization for Titanic Classifier
=============================================
Uses Optuna for hyperparameter optimization.

Optimizes:
- Model type selection
- Model-specific hyperparameters
- Feature selection
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple, List

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from model import TitanicClassifier
from evaluation import calculate_accuracy, calculate_auc


def cross_validate_with_params(
    X: np.ndarray,
    y: np.ndarray,
    params: Dict[str, Any],
    n_folds: int = 5
) -> Tuple[float, float]:
    """
    Cross-validate a model with given parameters.

    Returns
    -------
    mean_auc, std_auc : tuple of float
        Mean and std of AUC scores
    """
    n_samples = len(y)
    fold_size = n_samples // n_folds
    indices = np.random.permutation(n_samples)

    auc_scores = []

    for i in range(n_folds):
        val_idx = indices[i * fold_size:(i + 1) * fold_size]
        train_idx = np.concatenate([
            indices[:i * fold_size],
            indices[(i + 1) * fold_size:]
        ])

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = TitanicClassifier(**params)
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_val)[:, 1]
        auc = calculate_auc(y_val, y_proba)
        auc_scores.append(auc)

    return np.mean(auc_scores), np.std(auc_scores)


class BayesianOptimizer:
    """
    Bayesian optimization for Titanic classifier.

    Uses Optuna's TPE sampler for efficient hyperparameter search.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
        random_state: Optional[int] = None
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError(
                "Optuna required for Bayesian optimization. "
                "Install with: pip install optuna"
            )

        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.n_folds = n_folds
        self.random_state = random_state

        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: Optional[float] = None
        self.study: Optional[optuna.Study] = None

    def _objective(self, trial: optuna.Trial) -> float:
        """Optuna objective function."""
        # Select model type
        model_type = trial.suggest_categorical(
            'model_type', ['logistic', 'random_forest', 'xgboost']
        )

        params = {'model_type': model_type}

        if model_type == 'logistic':
            params['C'] = trial.suggest_float('C', 0.01, 10.0, log=True)

        elif model_type == 'random_forest':
            params['n_estimators'] = trial.suggest_int('n_estimators', 50, 300)
            params['max_depth'] = trial.suggest_int('max_depth', 3, 15)
            params['min_samples_split'] = trial.suggest_int('min_samples_split', 2, 20)
            params['min_samples_leaf'] = trial.suggest_int('min_samples_leaf', 1, 10)

        elif model_type == 'xgboost':
            params['n_estimators'] = trial.suggest_int('xgb_n_estimators', 50, 300)
            params['max_depth'] = trial.suggest_int('xgb_max_depth', 3, 10)
            params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
            params['subsample'] = trial.suggest_float('subsample', 0.6, 1.0)
            params['colsample_bytree'] = trial.suggest_float('colsample_bytree', 0.6, 1.0)

        params['random_state'] = self.random_state

        # Cross-validate
        mean_auc, _ = cross_validate_with_params(
            self.X, self.y, params, n_folds=self.n_folds
        )

        return mean_auc

    def optimize(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run Bayesian optimization.

        Parameters
        ----------
        n_trials : int
            Number of optimization trials
        timeout : int, optional
            Maximum time in seconds
        verbose : bool
            Whether to show progress

        Returns
        -------
        best_params : dict
            Best hyperparameters found
        """
        sampler = TPESampler(seed=self.random_state)

        self.study = optuna.create_study(
            direction='maximize',  # Maximize AUC
            sampler=sampler
        )

        if not verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        self.study.optimize(
            self._objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=verbose
        )

        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        # Clean up parameter names for XGBoost
        clean_params = {'random_state': self.random_state}
        for key, value in self.best_params.items():
            if key.startswith('xgb_'):
                clean_params[key[4:]] = value  # Remove 'xgb_' prefix
            else:
                clean_params[key] = value

        self.best_params = clean_params

        return self.best_params

    def get_best_model(self) -> TitanicClassifier:
        """Get model with best hyperparameters."""
        if self.best_params is None:
            raise ValueError("Must run optimize() first")

        return TitanicClassifier(**self.best_params)

    def get_optimization_history(self) -> Dict[str, list]:
        """Get optimization history for visualization."""
        if self.study is None:
            raise ValueError("Must run optimize() first")

        trials = []
        values = []
        best_values = []

        best_so_far = 0
        for trial in self.study.trials:
            if trial.value is not None:
                trials.append(trial.number)
                values.append(trial.value)
                best_so_far = max(best_so_far, trial.value)
                best_values.append(best_so_far)

        return {
            'trial': trials,
            'value': values,
            'best_value': best_values
        }

    def get_feature_importance_cv(
        self,
        feature_names: List[str]
    ) -> Dict[str, float]:
        """
        Get feature importance with cross-validation.

        Parameters
        ----------
        feature_names : list of str
            Names of features

        Returns
        -------
        importance : dict
            Feature name to importance score mapping
        """
        if self.best_params is None:
            raise ValueError("Must run optimize() first")

        # Fit model on full data to get feature importance
        model = self.get_best_model()
        model.fit(self.X, self.y)

        importance = model.get_feature_importance()

        return dict(zip(feature_names, importance))
