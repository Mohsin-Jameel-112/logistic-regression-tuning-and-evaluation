# Logistic Regression: Tuning, Regularization and Model Evaluation

A compact end-to-end study of logistic regression on synthetic data (scikit-learn's `make_classification`), covering both binary and multiclass problems.

## What's inside
- **Binary classification:** baseline model, accuracy, classification report and confusion matrix
- **Hyperparameter tuning:** GridSearchCV and RandomizedSearchCV over L1, L2 and ElasticNet penalties, using only valid penalty/solver combinations
- **Multiclass classification:** One-vs-Rest vs Multinomial, with confusion matrix and per-class ROC curves
- **Deeper evaluation:** ROC and precision-recall curves, and threshold tuning
- **Regularization path:** how L1 and L2 shrink coefficients as C changes
- **Model comparison:** Logistic Regression vs KNN, SVM, Decision Tree and Random Forest

## Key results
| Item | Result |
|---|---|
| Tuned binary model | ElasticNet, C = 0.01, l1_ratio = 0.5 |
| Binary test accuracy | 0.92 |
| Binary ROC AUC | 0.971 |
| Multiclass accuracy | about 0.79 (OvR and Multinomial) |
| L1 features kept at C = 0.1 | 3 of 10 |
| Best classifier (CV accuracy) | Random Forest 0.940 vs Logistic Regression 0.916 |

Tuning improved accuracy only slightly because the synthetic data is clean and well separated.

## Run it
pip install -r requirements.txt
Then open the notebook in Jupyter and run all cells.

## Tech
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
