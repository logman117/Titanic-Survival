"""
Model Module
============
Classification models for Titanic survival prediction.

Models:
- Logistic Regression (baseline)
- Random Forest
- XGBoost (with GPU support)
- Ensemble methods
"""

import numpy as np
import pickle
from typing import Dict, List, Optional, Tuple, Any

# Import sklearn models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier

# Try to import XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False


class TitanicClassifier:
    """
    Unified classifier interface for Titanic prediction.

    Parameters
    ----------
    model_type : str
        Type of model: 'logistic', 'random_forest', 'xgboost'
    **kwargs
        Model-specific parameters
    """

    def __init__(
        self,
        model_type: str = 'logistic',
        **kwargs
    ):
        self.model_type = model_type
        self.kwargs = kwargs
        self.model = None
        self.is_fitted = False
        self._create_model()

    def _create_model(self):
        """Create the underlying model based on type."""
        if self.model_type == 'logistic':
            # Extract relevant parameters
            C = self.kwargs.get('C', 1.0)
            max_iter = self.kwargs.get('max_iter', 1000)
            random_state = self.kwargs.get('random_state', None)

            self.model = LogisticRegression(
                C=C,
                max_iter=max_iter,
                random_state=random_state,
                solver='lbfgs'
            )

        elif self.model_type == 'random_forest':
            n_estimators = self.kwargs.get('n_estimators', 100)
            max_depth = self.kwargs.get('max_depth', None)
            min_samples_split = self.kwargs.get('min_samples_split', 2)
            min_samples_leaf = self.kwargs.get('min_samples_leaf', 1)
            n_jobs = self.kwargs.get('n_jobs', None)
            random_state = self.kwargs.get('random_state', None)

            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                n_jobs=n_jobs,
                random_state=random_state
            )

        elif self.model_type == 'xgboost':
            if not XGB_AVAILABLE:
                raise ImportError("XGBoost not installed. Install with: pip install xgboost")

            n_estimators = self.kwargs.get('n_estimators', 100)
            max_depth = self.kwargs.get('max_depth', 6)
            learning_rate = self.kwargs.get('learning_rate', 0.1)
            subsample = self.kwargs.get('subsample', 1.0)
            colsample_bytree = self.kwargs.get('colsample_bytree', 1.0)
            random_state = self.kwargs.get('random_state', None)
            n_jobs = self.kwargs.get('n_jobs', None)
            use_gpu = self.kwargs.get('use_gpu', False)

            # GPU settings
            tree_method = 'hist'
            device = 'cpu'
            if use_gpu:
                tree_method = 'hist'
                device = 'cuda'

            self.model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=random_state,
                n_jobs=n_jobs,
                tree_method=tree_method,
                device=device,
                eval_metric='logloss',
                use_label_encoder=False
            )

            # Store early stopping parameter
            self.early_stopping_rounds = self.kwargs.get('early_stopping_rounds', None)

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[List[Tuple]] = None,
        **fit_kwargs
    ):
        """
        Fit the model.

        Parameters
        ----------
        X : np.ndarray
            Training features
        y : np.ndarray
            Training labels
        eval_set : list of tuples, optional
            Validation set for early stopping (XGBoost)
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if self.model_type == 'xgboost' and eval_set is not None:
            early_stopping = self.kwargs.get('early_stopping_rounds', None)
            if early_stopping:
                self.model.set_params(early_stopping_rounds=early_stopping)
            self.model.fit(X, y, eval_set=eval_set, verbose=False, **fit_kwargs)
        else:
            self.model.fit(X, y, **fit_kwargs)

        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X = np.asarray(X)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        X = np.asarray(X)
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance scores."""
        if self.model_type == 'logistic':
            return np.abs(self.model.coef_[0])
        elif self.model_type in ['random_forest', 'xgboost']:
            return self.model.feature_importances_
        else:
            raise ValueError(f"Feature importance not available for {self.model_type}")

    def get_params(self, deep: bool = True) -> Dict:
        """Get model parameters."""
        params = {'model_type': self.model_type}
        params.update(self.kwargs)
        return params

    def set_params(self, **params):
        """Set model parameters."""
        if 'model_type' in params:
            self.model_type = params.pop('model_type')
        self.kwargs.update(params)
        self._create_model()
        return self

    def save(self, filepath: str):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> 'TitanicClassifier':
        """Load model from file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


def compare_models(
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5
) -> Dict[str, Dict[str, float]]:
    """
    Compare multiple models using cross-validation.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target array
    cv : int
        Number of CV folds

    Returns
    -------
    results : dict
        Model names mapped to metric scores
    """
    from evaluation import calculate_accuracy, calculate_auc

    models = {
        'logistic': TitanicClassifier(model_type='logistic'),
        'random_forest': TitanicClassifier(model_type='random_forest', n_estimators=50),
    }

    if XGB_AVAILABLE:
        models['xgboost'] = TitanicClassifier(model_type='xgboost', n_estimators=50)

    results = {}

    for name, model in models.items():
        cv_results = cross_validate_model(model, X, y, cv=cv)
        results[name] = {
            'accuracy': np.mean(cv_results['accuracy']),
            'auc': np.mean(cv_results['auc'])
        }

    return results


def cross_validate_model(
    model: TitanicClassifier,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5
) -> Dict[str, List[float]]:
    """
    Cross-validate a model.

    Parameters
    ----------
    model : TitanicClassifier
        Model to evaluate
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target array
    cv : int
        Number of folds

    Returns
    -------
    scores : dict
        Dictionary with accuracy and auc lists
    """
    from evaluation import calculate_accuracy, calculate_auc

    n_samples = len(y)
    fold_size = n_samples // cv
    indices = np.random.permutation(n_samples)

    accuracy_scores = []
    auc_scores = []

    for i in range(cv):
        val_idx = indices[i * fold_size:(i + 1) * fold_size]
        train_idx = np.concatenate([
            indices[:i * fold_size],
            indices[(i + 1) * fold_size:]
        ])

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Clone model
        model_clone = TitanicClassifier(**model.get_params())
        model_clone.fit(X_train, y_train)

        y_pred = model_clone.predict(X_val)
        y_proba = model_clone.predict_proba(X_val)[:, 1]

        accuracy_scores.append(calculate_accuracy(y_val, y_pred))
        auc_scores.append(calculate_auc(y_val, y_proba))

    return {
        'accuracy': accuracy_scores,
        'auc': auc_scores
    }


def create_ensemble(voting: str = 'soft') -> VotingClassifier:
    """
    Create voting ensemble classifier.

    Parameters
    ----------
    voting : str
        'hard' or 'soft' voting

    Returns
    -------
    ensemble : VotingClassifier
        Voting ensemble
    """
    estimators = [
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
    ]

    if XGB_AVAILABLE:
        estimators.append(
            ('xgb', xgb.XGBClassifier(n_estimators=50, use_label_encoder=False, eval_metric='logloss'))
        )

    return VotingClassifier(estimators=estimators, voting=voting)


def create_stacking_ensemble() -> StackingClassifier:
    """
    Create stacking ensemble classifier.

    Returns
    -------
    stacking : StackingClassifier
        Stacking ensemble
    """
    estimators = [
        ('lr', LogisticRegression(max_iter=1000)),
        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
    ]

    if XGB_AVAILABLE:
        estimators.append(
            ('xgb', xgb.XGBClassifier(n_estimators=50, use_label_encoder=False, eval_metric='logloss'))
        )

    final_estimator = LogisticRegression(max_iter=1000)

    return StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5
    )
