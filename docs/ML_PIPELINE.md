# TelcoChurn Intelligence — Machine Learning Pipeline

## 1. Dataset & Data Quality

- **Dataset:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, `7,043` rows × `21` columns, unmodified).
- **Target (`Churn`):** `No` = `5,174` (`73.46%`), `Yes` = `1,869` (`26.54%`).
- **Identifier Excluded:** `customerID` (`7,043` unique values, zero duplicates).
- **Data Quality Rule:** `TotalCharges` contains `11` blank strings in the raw CSV—all belonging to customers with `tenure == 0`. `apply_zero_tenure_total_charges_rule()` coerces `TotalCharges` to numeric and assigns `0.0` where `tenure == 0` and `TotalCharges` is missing; any other missing values are handled by the training-fit `SimpleImputer(strategy="median")`.

## 2. Exploratory Insights (Summary)

Key empirical churn patterns across all `7,043` records (statistical associations, not causal claims):
- **Tenure:** Churned median `10.0` months (mean `17.98`) vs. retained median `38.0` months (mean `37.57`).
- **Contract:** Month-to-month `42.71%` churn vs. One year `11.27%` vs. Two year `2.83%`.
- **Payment Method:** Electronic check `45.29%` vs. Mailed check `19.11%`, Bank transfer `16.71%`, Credit card `15.24%`.
- **Internet & Support:** Fiber optic `41.89%` vs. DSL `18.96%` vs. No internet `7.40%`. Customers lacking `OnlineSecurity` (`41.77%`) or `TechSupport` (`41.64%`) churn at higher rates than subscribers with them (`14.61%`, `15.17%`).
- **Monthly Charges:** Churned median `\$79.65` (mean `\$74.44`) vs. retained median `\$64.43` (mean `\$61.27`).

## 3. Leakage-Free Splitting & Preprocessing

- **Split:** Stratified 80/20 (`random_state=42`) yielding `5,634` training rows and `1,409` untouched holdout test rows (both `26.54%` churn).
- **Pipeline (`46` transformed features):**
  - Numerical (`tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` → `StandardScaler()`.
  - Categorical (`16` features): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- All cross-validation loops nest preprocessing inside each fold so validation folds never influence imputation medians, scaling statistics, or category vocabularies.

## 4. Model Optimization & Evaluation Benchmarks

- **Baseline Model:** `LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', class_weight='balanced', random_state=42)` at threshold `0.60`.
- **Hyperparameter Search:** `GridSearchCV` across `54` solver-compatible combinations (`C`, L1/L2 penalty, `liblinear`/`lbfgs`, `class_weight` in `{None, "balanced"}`) via 5-fold `StratifiedKFold` on `X_train_raw`, optimizing PR-AUC (`average_precision`).
- **Production Model (`v1.0.0`):** `LogisticRegression(C=0.5, penalty='l1', solver='liblinear', class_weight=None, max_iter=1000, random_state=42)` with threshold `0.30` (maximizing validation F1 while prioritizing churn recall).

| Evaluation Scope | Threshold | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline L2 Balanced (Holdout Test, `1,409` rows)** | `0.60` | `0.8415` | `0.6325` | `0.7622` | `0.5399` | `0.7059` | `0.6118` |
| **Packaged v1.0.0 L1 (5-Fold OOF CV, `5,634` rows)** | `0.30` | `0.8452` | `0.6589` | `0.7662` | `0.5422` | `0.7652` | `0.6347` |
| **Packaged v1.0.0 L1 (Holdout Test, `1,409` rows)** | `0.30` | `0.8426` | `0.6369` | `0.7530` | `0.5241` | `0.7567` | `0.6193` |

- **v1.0.0 Holdout Confusion Matrix (`1,409` rows @ `0.30`):** `TP = 283`, `TN = 778`, `FP = 257`, `FN = 91` (`Balanced Accuracy = 0.7542`, `MCC = 0.4617`).
- **Tracked Evaluation Summaries:** `reports/baseline_evaluation_summary.json` and `reports/v1_0_0_evaluation_summary.json`.

![Validation ROC Curve Comparison](assets/validation-roc-comparison.png)

## 5. Explainability & Packaging

- **L1 Sparsity:** `30` non-zero coefficients (`9` churn-increasing, `21` churn-decreasing) and `16` zeroed-out coefficients across the `46` transformed features.
- **Top Churn-Increasing Coefficients:** `num__TotalCharges` (`+0.4679`, OR `1.60`), `cat__InternetService_Fiber optic` (`+0.3895`, OR `1.48`), `cat__PaymentMethod_Electronic check` (`+0.3178`, OR `1.37`), `num__MonthlyCharges` (`+0.3013`, OR `1.35`).
- **Top Churn-Decreasing Coefficients:** `cat__Contract_Two year` (`-1.2977`, OR `0.27`), `num__tenure` (`-1.2016`, OR `0.30`), `cat__Contract_One year` (`-0.6618`, OR `0.52`), `cat__PhoneService_Yes` (`-0.5077`, OR `0.60`).
- **Exploratory Permutation Importance (PR-AUC drop):** `tenure` (`0.2577`), `Contract` (`0.0554`), `TotalCharges` (`0.0436`), `MonthlyCharges` (`0.0276`), `InternetService` (`0.0237`).
- **Packaging (`models/packaged/v1.0.0/`):** Bundles the fitted preprocessor + L1 classifier (`model_pipeline.joblib`) with `manifest.json` storing hyperparameters, threshold `0.30`, `INPUT_SCHEMA`, environment versions, and SHA-256 checksums verified by `ChurnPredictor.from_package()`.

![Top 20 Feature Coefficients](assets/top-feature-coefficients.png)

## 6. Reproducible CLI Scripts

Run from the repository root (requires the raw CSV in `data/raw/`; charts and detailed explainability exports write to gitignored `reports/figures/` and `reports/explainability/`):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset.py
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe scripts\run_preprocessing.py
.\.venv\Scripts\python.exe scripts\train_and_evaluate.py
.\.venv\Scripts\python.exe scripts\run_optimization.py
.\.venv\Scripts\python.exe scripts\run_explainability.py
.\.venv\Scripts\python.exe scripts\package_model.py
.\.venv\Scripts\python.exe scripts\run_evaluation.py
```
