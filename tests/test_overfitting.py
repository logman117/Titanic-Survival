"""
Test Overfitting Prevention
===========================
CLAUDE.md-mandated overfitting detection tests on real Titanic data.

Tests:
- Train/test gap < 10% for each model type
- CV AUC stability (std < 0.05)
- Multi-seed stability (std < 0.08)
- Model beats majority baseline
- Model predicts both classes
- No perfect training accuracy (memorization check)
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture(scope="module")
def real_data():
    """Load and prepare real Titanic data for overfitting tests."""
    from data_loader import load_train_data
    from feature_engineering import engineer_features, get_feature_matrix

    df = load_train_data()
    df = engineer_features(df)
    y = df['Survived'].values
    X, feature_names = get_feature_matrix(df)

    return X, y, feature_names


def _train_test_split(X, y, seed=42, test_size=0.2):
    """Deterministic stratified train/test split."""
    from data_loader import split_data
    return split_data(X, y, test_size=test_size, stratify=True, random_state=seed)


class TestTrainTestGap:
    """Test that train/test accuracy gap < 10% for each model type."""

    def test_not_overfitting_logistic(self, real_data):
        """Logistic regression train/test gap < 10%."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        clf = TitanicClassifier(model_type='logistic', random_state=42)
        clf.fit(X_train, y_train)

        train_acc = calculate_accuracy(y_train, clf.predict(X_train))
        test_acc = calculate_accuracy(y_test, clf.predict(X_test))
        gap = train_acc - test_acc

        assert gap < 0.10, f"Overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_not_overfitting_random_forest(self, real_data):
        """Random forest train/test gap < 10%."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        clf = TitanicClassifier(
            model_type='random_forest',
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=5,
            random_state=42
        )
        clf.fit(X_train, y_train)

        train_acc = calculate_accuracy(y_train, clf.predict(X_train))
        test_acc = calculate_accuracy(y_test, clf.predict(X_test))
        gap = train_acc - test_acc

        assert gap < 0.10, f"Overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"

    def test_not_overfitting_xgboost(self, real_data):
        """XGBoost train/test gap < 10%."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        clf = TitanicClassifier(
            model_type='xgboost',
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )
        clf.fit(X_train, y_train)

        train_acc = calculate_accuracy(y_train, clf.predict(X_train))
        test_acc = calculate_accuracy(y_test, clf.predict(X_test))
        gap = train_acc - test_acc

        assert gap < 0.10, f"Overfitting: train={train_acc:.3f}, test={test_acc:.3f}, gap={gap:.3f}"


class TestCVStability:
    """Test cross-validation stability on real data."""

    def test_cv_stability(self, real_data):
        """CV AUC standard deviation < 0.05 across 5 folds."""
        from model import TitanicClassifier, cross_validate_model

        X, y, _ = real_data

        np.random.seed(42)
        clf = TitanicClassifier(model_type='random_forest', n_estimators=100, random_state=42)
        scores = cross_validate_model(clf, X, y, cv=5)

        auc_std = np.std(scores['auc'])
        assert auc_std < 0.05, f"High CV variance: std={auc_std:.3f}"


class TestSeedStability:
    """Test model stability across different random seeds."""

    def test_seed_stability(self, real_data):
        """Accuracy std < 0.08 across seeds [42, 123, 456, 789, 2024]."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy
        from data_loader import split_data

        X, y, _ = real_data
        seeds = [42, 123, 456, 789, 2024]
        accuracies = []

        for seed in seeds:
            X_train, X_test, y_train, y_test = split_data(
                X, y, test_size=0.2, stratify=True, random_state=seed
            )
            clf = TitanicClassifier(
                model_type='random_forest', n_estimators=100, random_state=seed
            )
            clf.fit(X_train, y_train)
            acc = calculate_accuracy(y_test, clf.predict(X_test))
            accuracies.append(acc)

        std = np.std(accuracies)
        assert std < 0.08, f"Unstable across seeds: std={std:.3f}, accs={accuracies}"


class TestModelSanity:
    """Sanity checks to ensure model is learning meaningfully."""

    def test_model_beats_majority_baseline(self, real_data):
        """Model accuracy > majority class rate (~61.6%)."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        # Majority class baseline
        majority_rate = max(y_test.mean(), 1 - y_test.mean())

        clf = TitanicClassifier(model_type='random_forest', n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        acc = calculate_accuracy(y_test, clf.predict(X_test))

        assert acc > majority_rate, (
            f"Model ({acc:.3f}) does not beat majority baseline ({majority_rate:.3f})"
        )

    def test_predictions_not_all_same_class(self, real_data):
        """Model actually predicts both 0 and 1."""
        from model import TitanicClassifier

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        clf = TitanicClassifier(model_type='random_forest', n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        assert len(set(preds)) > 1, "Model predicts only one class"

    def test_no_perfect_train_accuracy(self, real_data):
        """Training accuracy < 1.0 (perfect accuracy signals memorization)."""
        from model import TitanicClassifier
        from evaluation import calculate_accuracy

        X, y, _ = real_data
        X_train, X_test, y_train, y_test = _train_test_split(X, y)

        clf = TitanicClassifier(
            model_type='random_forest',
            n_estimators=100,
            max_depth=8,
            random_state=42
        )
        clf.fit(X_train, y_train)
        train_acc = calculate_accuracy(y_train, clf.predict(X_train))

        assert train_acc < 1.0, f"Perfect train accuracy ({train_acc}) suggests memorization"
