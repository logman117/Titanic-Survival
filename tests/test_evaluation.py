"""
Test Evaluation Module
======================
TDD tests for model evaluation and overfitting detection.
Tests written FIRST to define expected behavior.

Metrics:
- Accuracy, Precision, Recall, F1
- AUC-ROC
- Confusion Matrix
- Overfitting detection
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestMetrics:
    """Test evaluation metrics."""

    def test_accuracy(self):
        """Test accuracy calculation."""
        from evaluation import calculate_accuracy

        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])

        accuracy = calculate_accuracy(y_true, y_pred)

        assert accuracy == 0.8  # 4/5 correct

    def test_precision(self):
        """Test precision calculation."""
        from evaluation import calculate_precision

        y_true = np.array([0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        precision = calculate_precision(y_true, y_pred)

        # TP=2, FP=1, Precision = 2/3
        assert precision == pytest.approx(2/3)

    def test_recall(self):
        """Test recall calculation."""
        from evaluation import calculate_recall

        y_true = np.array([0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        recall = calculate_recall(y_true, y_pred)

        # TP=2, FN=1, Recall = 2/3
        assert recall == pytest.approx(2/3)

    def test_f1_score(self):
        """Test F1 score calculation."""
        from evaluation import calculate_f1

        y_true = np.array([0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        f1 = calculate_f1(y_true, y_pred)

        # F1 = 2 * (precision * recall) / (precision + recall)
        expected_f1 = 2 * (2/3 * 2/3) / (2/3 + 2/3)
        assert f1 == pytest.approx(expected_f1)

    def test_all_metrics(self):
        """Test getting all metrics at once."""
        from evaluation import calculate_all_metrics

        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8])

        metrics = calculate_all_metrics(y_true, y_pred, y_proba)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'auc' in metrics


class TestAUCROC:
    """Test AUC-ROC calculation."""

    def test_auc_perfect_classifier(self):
        """Test AUC for perfect classifier."""
        from evaluation import calculate_auc

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        auc = calculate_auc(y_true, y_proba)

        assert auc == 1.0

    def test_auc_random_classifier(self):
        """Test AUC for random classifier is around 0.5."""
        from evaluation import calculate_auc

        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_proba = np.random.rand(1000)

        auc = calculate_auc(y_true, y_proba)

        assert abs(auc - 0.5) < 0.1  # Should be around 0.5

    def test_roc_curve(self):
        """Test ROC curve calculation."""
        from evaluation import get_roc_curve

        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.4, 0.35, 0.8])

        fpr, tpr, thresholds = get_roc_curve(y_true, y_proba)

        assert len(fpr) == len(tpr) == len(thresholds)
        assert fpr[0] == 0  # Starts at (0, 0)
        assert fpr[-1] == 1  # Ends at (1, 1)


class TestConfusionMatrix:
    """Test confusion matrix calculation."""

    def test_confusion_matrix(self):
        """Test confusion matrix calculation."""
        from evaluation import get_confusion_matrix

        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        cm = get_confusion_matrix(y_true, y_pred)

        assert cm.shape == (2, 2)
        # TN=2, FP=1, FN=1, TP=2
        expected = np.array([[2, 1], [1, 2]])
        np.testing.assert_array_equal(cm, expected)

    def test_confusion_matrix_normalized(self):
        """Test normalized confusion matrix."""
        from evaluation import get_confusion_matrix

        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        cm = get_confusion_matrix(y_true, y_pred, normalize='true')

        # Rows should sum to 1
        np.testing.assert_array_almost_equal(cm.sum(axis=1), [1.0, 1.0])


class TestOverfittingDetection:
    """Test overfitting detection functionality."""

    def test_train_test_gap(self):
        """Test train/test accuracy gap detection."""
        from evaluation import check_overfitting

        train_score = 0.95
        test_score = 0.80

        result = check_overfitting(train_score, test_score, threshold=0.10)

        assert result['is_overfit'] == True
        assert abs(result['gap'] - 0.15) < 0.001

    def test_no_overfitting(self):
        """Test when model is not overfitting."""
        from evaluation import check_overfitting

        train_score = 0.85
        test_score = 0.82

        result = check_overfitting(train_score, test_score, threshold=0.10)

        assert result['is_overfit'] == False
        assert abs(result['gap'] - 0.03) < 0.001

    def test_cv_variance_check(self):
        """Test cross-validation variance check."""
        from evaluation import check_cv_variance

        cv_scores = np.array([0.80, 0.82, 0.81, 0.79, 0.83])

        result = check_cv_variance(cv_scores, threshold=0.05)

        assert result['is_stable'] == True
        assert result['std'] < 0.05

    def test_cv_high_variance(self):
        """Test detection of high CV variance."""
        from evaluation import check_cv_variance

        cv_scores = np.array([0.70, 0.90, 0.65, 0.85, 0.75])

        result = check_cv_variance(cv_scores, threshold=0.05)

        assert result['is_stable'] == False
        assert result['std'] > 0.05

    def test_learning_curve(self):
        """Test learning curve generation."""
        from evaluation import get_learning_curve

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        from model import TitanicClassifier
        clf = TitanicClassifier(model_type='logistic')

        train_sizes, train_scores, val_scores = get_learning_curve(clf, X, y)

        assert len(train_sizes) > 0
        assert train_scores.shape[0] == len(train_sizes)
        assert val_scores.shape[0] == len(train_sizes)


class TestClassificationReport:
    """Test classification report generation."""

    def test_classification_report(self):
        """Test generating classification report."""
        from evaluation import get_classification_report

        y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1])

        report = get_classification_report(y_true, y_pred)

        assert 'accuracy' in report
        assert '0' in report  # Class 0
        assert '1' in report  # Class 1

    def test_classification_report_dataframe(self):
        """Test classification report as DataFrame."""
        from evaluation import get_classification_report_df

        y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1])

        df = get_classification_report_df(y_true, y_pred)

        assert isinstance(df, pd.DataFrame)
        assert 'precision' in df.columns
        assert 'recall' in df.columns
        assert 'f1-score' in df.columns


class TestThresholdOptimization:
    """Test classification threshold optimization."""

    def test_find_optimal_threshold(self):
        """Test finding optimal classification threshold."""
        from evaluation import find_optimal_threshold

        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.2, 0.3, 0.4, 0.6, 0.7, 0.8])

        optimal_threshold = find_optimal_threshold(y_true, y_proba)

        assert 0 < optimal_threshold < 1

    def test_apply_threshold(self):
        """Test applying custom threshold to probabilities."""
        from evaluation import apply_threshold

        y_proba = np.array([0.3, 0.5, 0.7])

        # Default threshold 0.5
        preds_default = apply_threshold(y_proba, threshold=0.5)
        assert list(preds_default) == [0, 1, 1]

        # Higher threshold
        preds_high = apply_threshold(y_proba, threshold=0.6)
        assert list(preds_high) == [0, 0, 1]


class TestKaggleSubmission:
    """Test Kaggle submission file generation."""

    def test_create_submission(self):
        """Test creating Kaggle submission file."""
        from evaluation import create_submission

        passenger_ids = np.array([892, 893, 894, 895])
        predictions = np.array([0, 1, 0, 1])

        submission = create_submission(passenger_ids, predictions)

        assert isinstance(submission, pd.DataFrame)
        assert list(submission.columns) == ['PassengerId', 'Survived']
        assert len(submission) == 4

    def test_validate_submission(self):
        """Test validating submission format."""
        from evaluation import validate_submission

        # Valid submission
        submission = pd.DataFrame({
            'PassengerId': [892, 893, 894],
            'Survived': [0, 1, 0]
        })

        assert validate_submission(submission) == True

    def test_validate_submission_invalid(self):
        """Test detecting invalid submission."""
        from evaluation import validate_submission

        # Invalid - missing column
        submission = pd.DataFrame({
            'PassengerId': [892, 893, 894]
        })

        assert validate_submission(submission) == False


class TestEdgeCases:
    """Test edge cases in evaluation metrics."""

    def test_precision_no_positive_predictions(self):
        """Precision returns 0.0 when no positives predicted."""
        from evaluation import calculate_precision

        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([0, 0, 0, 0])  # No positive predictions

        assert calculate_precision(y_true, y_pred) == 0.0

    def test_recall_no_actual_positives(self):
        """Recall returns 0.0 when no actual positives."""
        from evaluation import calculate_recall

        y_true = np.array([0, 0, 0, 0])  # No actual positives
        y_pred = np.array([1, 0, 1, 0])

        assert calculate_recall(y_true, y_pred) == 0.0

    def test_f1_zero_precision_recall(self):
        """F1 returns 0.0 when both precision and recall are 0."""
        from evaluation import calculate_f1

        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])  # No positives at all

        assert calculate_f1(y_true, y_pred) == 0.0

    def test_confusion_matrix_normalize_pred(self):
        """Confusion matrix normalized by predicted column sums."""
        from evaluation import get_confusion_matrix

        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        cm = get_confusion_matrix(y_true, y_pred, normalize='pred')

        # Columns should sum to 1
        np.testing.assert_array_almost_equal(cm.sum(axis=0), [1.0, 1.0])

    def test_confusion_matrix_normalize_all(self):
        """Confusion matrix normalized by total count."""
        from evaluation import get_confusion_matrix

        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])

        cm = get_confusion_matrix(y_true, y_pred, normalize='all')

        # All cells should sum to 1
        assert cm.sum() == pytest.approx(1.0)

    def test_auc_single_class(self):
        """AUC returns 0.5 when only one class present."""
        from evaluation import calculate_auc

        y_true = np.array([1, 1, 1, 1])  # Only one class
        y_proba = np.array([0.3, 0.5, 0.7, 0.9])

        auc = calculate_auc(y_true, y_proba)
        assert auc == 0.5
