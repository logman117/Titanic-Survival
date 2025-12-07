"""
Titanic Survival Prediction - Main Script
==========================================
Binary classification with advanced feature engineering.

Features:
- Comprehensive feature engineering
- Multiple classification models
- Bayesian hyperparameter optimization
- Overfitting detection and prevention
- Kaggle submission generation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_train_data, load_test_data, split_data
from feature_engineering import engineer_features, get_feature_matrix
from model import TitanicClassifier, compare_models, cross_validate_model
from evaluation import (
    calculate_all_metrics, check_overfitting, check_cv_variance,
    get_confusion_matrix, create_submission, get_roc_curve, calculate_auc
)

# Optional imports
try:
    from bayesian_optimizer import BayesianOptimizer
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Note: Optuna not available. Bayesian optimization will be skipped.")


def plot_feature_importance(
    importance: dict,
    title: str,
    save_path: str = None,
    top_n: int = 15
):
    """Plot feature importance."""
    # Sort by importance
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, values = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(10, 8))

    y_pos = np.arange(len(features))
    ax.barh(y_pos, values, color='steelblue', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    save_path: str = None
):
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = ['Not Survived', 'Survived']
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes,
           yticklabels=classes,
           title=title,
           ylabel='Actual',
           xlabel='Predicted')

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], '.2f'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str,
    save_path: str = None
):
    """Plot ROC curve."""
    fpr, tpr, _ = get_roc_curve(y_true, y_proba)
    auc = calculate_auc(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random')

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_optimization_history(
    history: dict,
    save_path: str = None
):
    """Plot Bayesian optimization progress."""
    fig, ax = plt.subplots(figsize=(10, 6))

    trials = history['trial']
    values = history['value']
    best_values = history['best_value']

    ax.scatter(trials, values, alpha=0.5, label='Trial AUC', color='steelblue')
    ax.plot(trials, best_values, 'r-', linewidth=2, label='Best AUC so far')

    ax.set_xlabel('Trial', fontsize=12)
    ax.set_ylabel('AUC', fontsize=12)
    ax.set_title('Bayesian Optimization Progress', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_model_comparison(
    results: dict,
    save_path: str = None
):
    """Plot model comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = list(results.keys())
    accuracy = [results[m]['accuracy'] for m in models]
    auc = [results[m]['auc'] for m in models]

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width/2, accuracy, width, label='Accuracy', color='steelblue')
    ax.bar(x + width/2, auc, width, label='AUC', color='coral')

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def main():
    """Main execution function."""
    print("=" * 60)
    print("Titanic Survival Prediction")
    print("=" * 60)

    # Create results directory
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Load data
    print("\n1. Loading data...")
    train_df = load_train_data()
    test_df = load_test_data()

    print(f"   Training samples: {len(train_df)}")
    print(f"   Test samples: {len(test_df)}")
    print(f"   Survival rate: {train_df['Survived'].mean():.2%}")

    # Feature engineering
    print("\n2. Engineering features...")
    train_engineered = engineer_features(train_df)
    test_engineered = engineer_features(test_df)

    # Get feature matrices
    X, feature_names = get_feature_matrix(train_engineered, target_col='Survived')
    y = train_df['Survived'].values

    # Ensure test set has same features as training set
    X_test, _ = get_feature_matrix(test_engineered, target_col='Survived', feature_names=feature_names)

    print(f"   Features created: {len(feature_names)}")
    print(f"   Feature names: {feature_names[:10]}...")

    # Split for validation
    X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.2, random_state=42)
    print(f"   Train set: {len(y_train)}, Validation set: {len(y_val)}")

    # Compare models
    print("\n3. Comparing base models...")
    np.random.seed(42)
    model_results = compare_models(X, y, cv=5)

    for name, scores in model_results.items():
        print(f"   {name:15s} - Accuracy: {scores['accuracy']:.4f}, AUC: {scores['auc']:.4f}")

    plot_model_comparison(model_results, os.path.join(results_dir, 'model_comparison.png'))

    # Bayesian optimization
    if OPTUNA_AVAILABLE:
        print("\n4. Running Bayesian hyperparameter optimization...")
        n_trials = int(os.environ.get('OPTUNA_TRIALS', 50))

        np.random.seed(42)
        optimizer = BayesianOptimizer(X, y, n_folds=5, random_state=42)
        best_params = optimizer.optimize(n_trials=n_trials, verbose=True)

        print(f"\n   Best hyperparameters:")
        for key, value in best_params.items():
            print(f"      {key}: {value}")
        print(f"\n   Best CV AUC: {optimizer.best_score:.4f}")

        # Plot optimization history
        opt_history = optimizer.get_optimization_history()
        plot_optimization_history(opt_history, os.path.join(results_dir, 'optimization_history.png'))

        # Get best model
        best_model = optimizer.get_best_model()
    else:
        print("\n4. Skipping Bayesian optimization (using XGBoost with default params)")
        best_params = {'model_type': 'xgboost', 'n_estimators': 100, 'max_depth': 5}
        best_model = TitanicClassifier(**best_params)

    # Train final model
    print("\n5. Training final model...")
    best_model.fit(X_train, y_train)

    # Evaluate
    y_train_pred = best_model.predict(X_train)
    y_val_pred = best_model.predict(X_val)
    y_val_proba = best_model.predict_proba(X_val)[:, 1]

    train_metrics = calculate_all_metrics(y_train, y_train_pred)
    val_metrics = calculate_all_metrics(y_val, y_val_pred, y_val_proba)

    print(f"\n   Training Metrics:")
    print(f"      Accuracy: {train_metrics['accuracy']:.4f}")

    print(f"\n   Validation Metrics:")
    for metric, value in val_metrics.items():
        print(f"      {metric}: {value:.4f}")

    # Overfitting check
    overfit_result = check_overfitting(
        train_metrics['accuracy'],
        val_metrics['accuracy'],
        threshold=0.10
    )

    print(f"\n   Overfitting Check:")
    print(f"      Train/Val Gap: {overfit_result['gap']:.4f}")
    print(f"      Is Overfitting: {overfit_result['is_overfit']}")

    # Cross-validation stability
    print("\n6. Checking cross-validation stability...")
    cv_results = cross_validate_model(best_model, X, y, cv=5)
    cv_stability = check_cv_variance(cv_results['auc'], threshold=0.05)

    print(f"   CV AUC: {cv_stability['mean']:.4f} (+/- {cv_stability['std']:.4f})")
    print(f"   Is Stable: {cv_stability['is_stable']}")

    # Plot visualizations
    print("\n7. Generating visualizations...")

    # Confusion matrix
    cm = get_confusion_matrix(y_val, y_val_pred, normalize='true')
    plot_confusion_matrix(cm, 'Confusion Matrix (Normalized)',
                          os.path.join(results_dir, 'confusion_matrix.png'))

    # ROC curve
    plot_roc_curve(y_val, y_val_proba, 'ROC Curve',
                   os.path.join(results_dir, 'roc_curve.png'))

    # Feature importance
    try:
        importance = best_model.get_feature_importance()
        importance_dict = dict(zip(feature_names, importance))
        plot_feature_importance(importance_dict, 'Feature Importance',
                                os.path.join(results_dir, 'feature_importance.png'))
    except Exception as e:
        print(f"   Warning: Could not plot feature importance: {e}")

    # Generate Kaggle submission
    print("\n8. Generating Kaggle submission...")
    best_model_full = TitanicClassifier(**best_params)
    best_model_full.fit(X, y)

    test_predictions = best_model_full.predict(X_test)
    submission = create_submission(test_df['PassengerId'].values, test_predictions)
    submission_path = os.path.join(results_dir, 'submission.csv')
    submission.to_csv(submission_path, index=False)
    print(f"   Submission saved to: {submission_path}")
    print(f"   Predicted survival rate: {test_predictions.mean():.2%}")

    # Save results
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'data': {
            'n_train': int(len(train_df)),
            'n_test': int(len(test_df)),
            'n_features': int(len(feature_names)),
            'survival_rate': float(train_df['Survived'].mean())
        },
        'best_params': {k: (float(v) if isinstance(v, (np.floating, float)) else
                            int(v) if isinstance(v, (np.integer, int)) else
                            v.tolist() if isinstance(v, np.ndarray) else str(v) if v is not None else None)
                        for k, v in best_params.items()},
        'validation_metrics': {k: float(v) for k, v in val_metrics.items()},
        'overfitting_check': {
            'gap': float(overfit_result['gap']),
            'is_overfit': bool(overfit_result['is_overfit'])
        },
        'cv_stability': {
            'mean_auc': float(cv_stability['mean']),
            'std_auc': float(cv_stability['std']),
            'is_stable': bool(cv_stability['is_stable'])
        }
    }

    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Validation AUC: {val_metrics['auc']:.4f}")
    print(f"Train/Val Gap: {overfit_result['gap']:.4f} (threshold: 0.10)")
    print(f"CV Stability: {cv_stability['std']:.4f} (threshold: 0.05)")

    if val_metrics['accuracy'] >= 0.80:
        print("\nTarget achieved: Accuracy >= 80%")
    else:
        print(f"\nNote: Accuracy {val_metrics['accuracy']:.1%} below 80% target")

    if val_metrics['auc'] >= 0.85:
        print("Target achieved: AUC >= 0.85")
    else:
        print(f"Note: AUC {val_metrics['auc']:.4f} below 0.85 target")

    print("\n" + "=" * 60)
    print("All tasks completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
