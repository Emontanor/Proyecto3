"""
Step 3 - Classifier 1: Random Forest
Input : data/cardio_clean.csv (through common.py)
Output: figures/03_*.png, results/03_rf_metrics.json, results/03_rf_predictions.csv
"""
import json
import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from common import FIG_DIR, RANDOM_STATE, RESULTS_DIR, load_split, section

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------
# 1. Data (same split for every model). No scaling: trees don't need it.
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = load_split()
section("1. DATA")
print(f"Train: {X_train.shape}   Test: {X_test.shape}")
print(f"Train balance: {y_train.mean() * 100:.2f}% sick   "
      f"Test balance: {y_test.mean() * 100:.2f}% sick")

# ---------------------------------------------------------------
# 2. Hyperparameter tuning with 5-fold cross-validation
#    18 combinations x 5 folds = 90 fits (may take a few minutes)
# ---------------------------------------------------------------
section("2. GRID SEARCH (5-fold CV, scoring = ROC-AUC)")
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [8, 12, None],
    "min_samples_leaf": [1, 10, 50],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1,
)

start = time.time()
grid.fit(X_train, y_train)
search_time = time.time() - start

print(f"\nSearch time: {search_time:.1f} s")
print(f"Best parameters: {grid.best_params_}")
print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")

# Top 5 combinations, useful to show the effect of each hyperparameter
cv_results = pd.DataFrame(grid.cv_results_)
cols = ["param_n_estimators", "param_max_depth", "param_min_samples_leaf",
        "mean_test_score", "std_test_score"]
print("\nTop 5 combinations:")
print(cv_results.sort_values("rank_test_score")[cols].head().to_string(index=False))

# ---------------------------------------------------------------
# 3. Retrain the best model on the full training set (timed)
# ---------------------------------------------------------------
best_params = grid.best_params_
model = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
start = time.time()
model.fit(X_train, y_train)
train_time = time.time() - start

# ---------------------------------------------------------------
# 4. Evaluation on the test set
# ---------------------------------------------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]     # probability of "sick"

metrics = {
    "model": "Random Forest",
    "best_params": {k: (None if v is None else int(v)) for k, v in best_params.items()},
    "cv_roc_auc": round(grid.best_score_, 4),
    "train_accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "train_time_s": round(train_time, 2),
}

section("3. TEST SET RESULTS")
for k, v in metrics.items():
    print(f"{k:<16} {v}")
print("\nOverfitting check: train accuracy "
      f"{metrics['train_accuracy']} vs test accuracy {metrics['accuracy']}")

print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=["No disease", "Disease"], digits=4))

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix [rows = real, cols = predicted]:")
print(cm)

# ---------------------------------------------------------------
# 5. Feature importance: impurity-based (MDI) and permutation
# ---------------------------------------------------------------
section("4. FEATURE IMPORTANCE")
mdi = pd.Series(model.feature_importances_, index=X_train.columns)

perm = permutation_importance(model, X_test, y_test, n_repeats=5,
                              scoring="accuracy", random_state=RANDOM_STATE,
                              n_jobs=-1)
perm_imp = pd.Series(perm.importances_mean, index=X_train.columns)

importance = pd.DataFrame({"mdi": mdi, "permutation": perm_imp})
importance = importance.sort_values("mdi", ascending=False).round(4)
print(importance)
print("\nmdi        = share of impurity reduction (sums to 1)")
print("permutation = accuracy lost when the feature is shuffled")

# ---------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------
# 6a. Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Random Forest - confusion matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_confusion_matrix.png", dpi=150)
plt.close()

# 6b. ROC curve
fig, ax = plt.subplots(figsize=(5, 5))
RocCurveDisplay.from_predictions(y_test, y_proba, name="Random Forest", ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.legend()
ax.set_title("Random Forest - ROC curve")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_roc_curve.png", dpi=150)
plt.close()

# 6c. Feature importance (both methods side by side)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
order = importance.sort_values("mdi").index
axes[0].barh(order, importance.loc[order, "mdi"], color="steelblue")
axes[0].set_title("Impurity-based importance (MDI)")
order_p = importance.sort_values("permutation").index
axes[1].barh(order_p, importance.loc[order_p, "permutation"], color="darkorange")
axes[1].set_title("Permutation importance (accuracy drop)")
plt.suptitle("Random Forest - feature importance")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_feature_importance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 7. Save results for the comparison step
# ---------------------------------------------------------------
with open(RESULTS_DIR / "03_rf_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred,
              "y_proba": y_proba}).to_csv(RESULTS_DIR / "03_rf_predictions.csv",
                                          index=False)
importance.to_csv(RESULTS_DIR / "03_rf_feature_importance.csv")

section("DONE")
print(f"Figures: {FIG_DIR}   Results: {RESULTS_DIR}")
