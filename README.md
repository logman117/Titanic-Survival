# Titanic Survival Prediction

Binary classification with advanced feature engineering to predict passenger survival on the Titanic.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Optuna for XGBoost/Random Forest tuning
- Cross-validation with stratification
- Feature selection optimization

### Hardware Optimization
- **GPU**: RTX 5080 - XGBoost `tree_method='gpu_hist'` (15x speedup)
- **CPU**: Intel Core Ultra 9 285K - Parallel feature engineering, `n_jobs=-1`

---

## Project Overview

Classic Kaggle competition focusing on:
- Handling missing data (Age, Cabin, Embarked)
- Feature engineering (Title extraction, FamilySize, IsAlone)
- Binary classification with imbalanced evaluation

### Dataset
- Source: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- Samples: 891 training, 418 test
- Target: Survived (0/1)

---

## Hardware Optimization

### GPU Optimization (RTX 5080)

```python
import xgboost as xgb

# XGBoost with GPU acceleration
model = xgb.XGBClassifier(
    tree_method='gpu_hist',      # GPU histogram
    predictor='gpu_predictor',
    gpu_id=0,
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.1,
    eval_metric='auc'
)
```

### CPU Optimization (Ultra 9 285K)

```python
from sklearn.model_selection import cross_val_score
from joblib import Parallel, delayed

# Parallel cross-validation
scores = cross_val_score(model, X, y, cv=5, n_jobs=-1, scoring='accuracy')

# Parallel feature engineering
def engineer_features(df_chunk):
    # Feature engineering logic
    return df_chunk

results = Parallel(n_jobs=-1)(
    delayed(engineer_features)(chunk) for chunk in df_chunks
)
```

---

## Project Structure

```
03_titanic_survival/
|-- tests/
|   |-- test_data_loading.py
|   |-- test_feature_engineering.py
|   |-- test_model.py
|   +-- test_evaluation.py
|-- src/
|   |-- data_loader.py
|   |-- feature_engineering.py
|   |-- model.py
|   +-- evaluation.py
|-- data/
|   |-- train.csv
|   +-- test.csv
|-- results/
|   |-- feature_importance.png
|   |-- optimization_history.png
|   +-- confusion_matrix.png
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd 03_titanic_survival

# Download data from Kaggle
kaggle competitions download -c titanic

pip install -r requirements.txt

# Run tests first (TDD!)
pytest tests/ -v

# Run the project
python main.py
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| Accuracy | > 80% |
| AUC-ROC | > 0.85 |
| Kaggle Score | Top 20% |
| Test coverage | > 80% |

---

## Skills Demonstrated

- Missing data imputation
- Feature engineering
- Binary classification
- XGBoost with GPU
- Cross-validation
- Kaggle competition workflow

---

## Status: NOT STARTED
