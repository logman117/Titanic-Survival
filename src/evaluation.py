"""
Evaluation Module
=================
Model evaluation metrics and overfitting detection.

Metrics:
- Accuracy, Precision, Recall, F1
- AUC-ROC
- Confusion Matrix

Overfitting Detection:
- Train/test gap check
- CV variance check
- Learning curves
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


def calculate_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate accuracy score."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return (y_true == y_pred).mean()


def calculate_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate precision score (for positive class)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    true_positives = ((y_true == 1) & (y_pred == 1)).sum()
    predicted_positives = (y_pred == 1).sum()

    if predicted_positives == 0:
        return 0.0

    return true_positives / predicted_positives


def calculate_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate recall score (for positive class)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    true_positives = ((y_true == 1) & (y_pred == 1)).sum()
    actual_positives = (y_true == 1).sum()

    if actual_positives == 0:
        return 0.0

    return true_positives / actual_positives


def calculate_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate F1 score."""
    precision = calculate_precision(y_true, y_pred)
    recall = calculate_recall(y_true, y_pred)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def calculate_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Calculate AUC-ROC score.

    Uses the trapezoidal rule for AUC calculation.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    # Sort by predicted probability
    sorted_indices = np.argsort(y_proba)[::-1]
    y_true_sorted = y_true[sorted_indices]

    # Calculate TPR and FPR at each threshold
    n_pos = (y_true == 1).sum()
    n_neg = (y_true == 0).sum()

    if n_pos == 0 or n_neg == 0:
        return 0.5

    tpr = np.cumsum(y_true_sorted) / n_pos
    fpr = np.cumsum(1 - y_true_sorted) / n_neg

    # Add starting point
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])

    # Calculate AUC using trapezoidal rule
    auc = np.trapezoid(tpr, fpr)

    return auc


def get_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate ROC curve points.

    Returns
    -------
    fpr, tpr, thresholds : tuple of np.ndarray
        False positive rate, true positive rate, and thresholds
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    # Get unique thresholds
    thresholds = np.unique(y_proba)
    thresholds = np.concatenate([[thresholds.max() + 1], thresholds, [thresholds.min() - 1]])
    thresholds = np.sort(thresholds)[::-1]

    n_pos = (y_true == 1).sum()
    n_neg = (y_true == 0).sum()

    tpr_list = []
    fpr_list = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()

        tpr_list.append(tp / n_pos if n_pos > 0 else 0)
        fpr_list.append(fp / n_neg if n_neg > 0 else 0)

    return np.array(fpr_list), np.array(tpr_list), thresholds


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Calculate confusion matrix.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    normalize : str, optional
        Normalization mode: 'true', 'pred', 'all', or None

    Returns
    -------
    cm : np.ndarray
        Confusion matrix of shape (2, 2)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tp = ((y_true == 1) & (y_pred == 1)).sum()

    cm = np.array([[tn, fp], [fn, tp]])

    if normalize == 'true':
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    elif normalize == 'pred':
        cm = cm.astype(float) / cm.sum(axis=0, keepdims=True)
    elif normalize == 'all':
        cm = cm.astype(float) / cm.sum()

    return cm


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate all classification metrics.

    Returns
    -------
    metrics : dict
        Dictionary with accuracy, precision, recall, f1, and optionally auc
    """
    metrics = {
        'accuracy': calculate_accuracy(y_true, y_pred),
        'precision': calculate_precision(y_true, y_pred),
        'recall': calculate_recall(y_true, y_pred),
        'f1': calculate_f1(y_true, y_pred)
    }

    if y_proba is not None:
        metrics['auc'] = calculate_auc(y_true, y_proba)

    return metrics


def check_overfitting(
    train_score: float,
    test_score: float,
    threshold: float = 0.10
) -> Dict:
    """
    Check for overfitting based on train/test gap.

    Parameters
    ----------
    train_score : float
        Training set score
    test_score : float
        Test set score
    threshold : float
        Maximum acceptable gap

    Returns
    -------
    result : dict
        Dictionary with is_overfit flag and gap value
    """
    gap = train_score - test_score

    return {
        'is_overfit': gap > threshold,
        'gap': gap,
        'train_score': train_score,
        'test_score': test_score,
        'threshold': threshold
    }


def check_cv_variance(
    cv_scores: np.ndarray,
    threshold: float = 0.05
) -> Dict:
    """
    Check cross-validation score variance.

    Parameters
    ----------
    cv_scores : np.ndarray
        Array of CV fold scores
    threshold : float
        Maximum acceptable standard deviation

    Returns
    -------
    result : dict
        Dictionary with is_stable flag and variance stats
    """
    cv_scores = np.asarray(cv_scores)

    return {
        'is_stable': cv_scores.std() < threshold,
        'mean': cv_scores.mean(),
        'std': cv_scores.std(),
        'min': cv_scores.min(),
        'max': cv_scores.max(),
        'threshold': threshold
    }


def get_learning_curve(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    train_sizes: Optional[np.ndarray] = None,
    cv: int = 5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate learning curve data.

    Parameters
    ----------
    estimator : classifier
        Model with fit and score methods
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target array
    train_sizes : np.ndarray, optional
        Training set sizes to evaluate
    cv : int
        Number of cross-validation folds

    Returns
    -------
    train_sizes, train_scores, val_scores : tuple of np.ndarray
        Learning curve data
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)

    n_samples = len(y)
    train_sizes_abs = (train_sizes * n_samples * (cv - 1) / cv).astype(int)
    train_sizes_abs = np.unique(np.clip(train_sizes_abs, 10, n_samples))

    train_scores = []
    val_scores = []

    for size in train_sizes_abs:
        fold_train_scores = []
        fold_val_scores = []

        indices = np.random.permutation(n_samples)
        fold_size = n_samples // cv

        for i in range(cv):
            val_idx = indices[i * fold_size:(i + 1) * fold_size]
            train_idx = np.concatenate([
                indices[:i * fold_size],
                indices[(i + 1) * fold_size:]
            ])

            # Use only 'size' samples for training
            train_idx = train_idx[:size]

            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]

            # Clone and fit
            from model import TitanicClassifier
            model_clone = TitanicClassifier(**estimator.get_params())
            model_clone.fit(X_train_fold, y_train_fold)

            # Score
            train_score = calculate_accuracy(y_train_fold, model_clone.predict(X_train_fold))
            val_score = calculate_accuracy(y_val_fold, model_clone.predict(X_val_fold))

            fold_train_scores.append(train_score)
            fold_val_scores.append(val_score)

        train_scores.append(fold_train_scores)
        val_scores.append(fold_val_scores)

    return train_sizes_abs, np.array(train_scores), np.array(val_scores)


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    """
    Generate classification report.

    Returns
    -------
    report : dict
        Classification metrics for each class
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    report = {
        'accuracy': calculate_accuracy(y_true, y_pred)
    }

    for class_val in [0, 1]:
        # Treat this class as positive
        y_true_binary = (y_true == class_val).astype(int)
        y_pred_binary = (y_pred == class_val).astype(int)

        report[str(class_val)] = {
            'precision': calculate_precision(y_true_binary, y_pred_binary),
            'recall': calculate_recall(y_true_binary, y_pred_binary),
            'f1-score': calculate_f1(y_true_binary, y_pred_binary),
            'support': (y_true == class_val).sum()
        }

    return report


def get_classification_report_df(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> pd.DataFrame:
    """
    Generate classification report as DataFrame.
    """
    report = get_classification_report(y_true, y_pred)

    rows = []
    for class_val in ['0', '1']:
        rows.append({
            'class': class_val,
            'precision': report[class_val]['precision'],
            'recall': report[class_val]['recall'],
            'f1-score': report[class_val]['f1-score'],
            'support': report[class_val]['support']
        })

    return pd.DataFrame(rows)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = 'f1'
) -> float:
    """
    Find optimal classification threshold.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_proba : np.ndarray
        Predicted probabilities
    metric : str
        Metric to optimize ('f1', 'accuracy')

    Returns
    -------
    threshold : float
        Optimal threshold
    """
    thresholds = np.linspace(0.1, 0.9, 81)
    best_threshold = 0.5
    best_score = 0

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        if metric == 'f1':
            score = calculate_f1(y_true, y_pred)
        else:
            score = calculate_accuracy(y_true, y_pred)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold


def apply_threshold(
    y_proba: np.ndarray,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Apply threshold to probabilities.

    Parameters
    ----------
    y_proba : np.ndarray
        Predicted probabilities
    threshold : float
        Classification threshold

    Returns
    -------
    y_pred : np.ndarray
        Binary predictions
    """
    return (y_proba >= threshold).astype(int)


def create_submission(
    passenger_ids: np.ndarray,
    predictions: np.ndarray
) -> pd.DataFrame:
    """
    Create Kaggle submission DataFrame.

    Parameters
    ----------
    passenger_ids : np.ndarray
        Passenger IDs from test set
    predictions : np.ndarray
        Survival predictions (0/1)

    Returns
    -------
    submission : pd.DataFrame
        Submission DataFrame with PassengerId and Survived columns
    """
    return pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': predictions
    })


def validate_submission(submission: pd.DataFrame) -> bool:
    """
    Validate submission format.

    Parameters
    ----------
    submission : pd.DataFrame
        Submission DataFrame

    Returns
    -------
    is_valid : bool
        Whether submission has correct format
    """
    required_columns = ['PassengerId', 'Survived']

    for col in required_columns:
        if col not in submission.columns:
            return False

    return True
