"""
Step 4 - Classifier 2: Logistic Regression
Input : data/cardio_clean.csv (through common.py)
Output: figures/04_*.png, results/04_lr_metrics.json,
        results/04_lr_predictions.csv, results/04_lr_coefficients.csv
"""
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, RANDOM_STATE, RESULTS_DIR, load_split, section

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)

# ---------------------------------------------------------------
# 1. Data (same split as Random Forest)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = load_split()
features = X_train.columns
section("1. DATA")
print(f"Train: {X_train.shape}   Test: {X_test.shape}")

# ---------------------------------------------------------------
# 2. Multicollinearity check (VIF), computed on the training set
#    VIF_j = 1 / (1 - R^2_j), regressing feature j on all the others
# ---------------------------------------------------------------
section("2. MULTICOLLINEARITY (VIF)")
vif = {}
for col in features:
    others = X_train.drop(columns=col)
    r2 = LinearRegression().fit(others, X_train[col]).score(others, X_train[col])
    vif[col] = np.inf if r2 >= 1 else 1 / (1 - r2)
vif = pd.Series(vif).sort_values(ascending=False).round(2)
print(vif.to_string())
print("\nVIF ~1 independent | >5 notable | >10 strong multicollinearity")

# ---------------------------------------------------------------
# 3. Pipeline (scaler inside -> no data leakage) + tuning of C
# ---------------------------------------------------------------
section("3. GRID SEARCH OVER C (5-fold CV, scoring = ROC-AUC)")
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
])
param_grid = {"clf__C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)

start = time.time()
grid.fit(X_train, y_train)
search_time = time.time() - start

cv_results = pd.DataFrame(grid.cv_results_)[
    ["param_clf__C", "mean_test_score", "std_test_score"]]
print(cv_results.to_string(index=False))
print(f"\nSearch time: {search_time:.1f} s")
print(f"Best C: {grid.best_params_['clf__C']}   Best CV ROC-AUC: {grid.best_score_:.4f}")

# ---------------------------------------------------------------
# 4. Retrain best model on full training set (timed)
# ---------------------------------------------------------------
best_C = grid.best_params_["clf__C"]
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=best_C, max_iter=1000, random_state=RANDOM_STATE)),
])
start = time.time()
model.fit(X_train, y_train)
train_time = time.time() - start

# ---------------------------------------------------------------
# 5. Evaluation on the test set
# ---------------------------------------------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

metrics = {
    "model": "Logistic Regression",
    "best_params": {"C": best_C},
    "cv_roc_auc": round(grid.best_score_, 4),
    "train_accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "train_time_s": round(train_time, 2),
}

section("4. TEST SET RESULTS")
for k, v in metrics.items():
    print(f"{k:<16} {v}")
print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=["No disease", "Disease"], digits=4))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix [rows = real, cols = predicted]:")
print(cm)

# ---------------------------------------------------------------
# 6. Coefficients and odds ratios
#    beta_std : effect of +1 standard deviation (comparable between features)
#    beta_unit = beta_std / sigma : effect of +1 original unit
#    OR = exp(beta * delta) for a clinically meaningful change delta
# ---------------------------------------------------------------
section("5. COEFFICIENTS AND ODDS RATIOS")
scaler = model.named_steps["scaler"]
clf = model.named_steps["clf"]
beta_std = pd.Series(clf.coef_[0], index=features)
sigma = pd.Series(scaler.scale_, index=features)
beta_unit = beta_std / sigma

# Clinically meaningful change for each feature
delta = pd.Series(1.0, index=features)
delta[["ap_hi", "ap_lo"]] = 10      # +10 mmHg
delta["age"] = 10                   # +10 years
delta["weight"] = 10                # +10 kg
delta["height"] = 10                # +10 cm
delta["bmi"] = 5                    # +5 BMI points
# cholesterol, gluc: +1 level | gender: man vs woman | smoke/alco/active: yes vs no

coef = pd.DataFrame({
    "beta_std": beta_std,
    "OR_per_1SD": np.exp(beta_std),
    "delta": delta,
    "OR_per_delta": np.exp(beta_unit * delta),
}).sort_values("beta_std", key=abs, ascending=False).round(4)
print(f"Intercept (standardized scale): {clf.intercept_[0]:.4f}\n")
print(coef.to_string())
print("\nOR > 1 increases the odds of disease, OR < 1 decreases them")
print("delta: +10 mmHg | +10 years | +10 kg | +10 cm | +5 BMI | +1 level | yes vs no")

# ---------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------
# 7a. Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Logistic Regression - confusion matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_confusion_matrix.png", dpi=150)
plt.close()

# 7b. ROC curve
fig, ax = plt.subplots(figsize=(5, 5))
RocCurveDisplay.from_predictions(y_test, y_proba, name="Logistic Regression", ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.legend()
ax.set_title("Logistic Regression - ROC curve")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_roc_curve.png", dpi=150)
plt.close()

# 7c. Standardized coefficients (sign = direction of the effect)
order = coef["beta_std"].sort_values().index
colors = ["firebrick" if v > 0 else "seagreen" for v in coef.loc[order, "beta_std"]]
plt.figure(figsize=(7, 5))
plt.barh(order, coef.loc[order, "beta_std"], color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Logistic Regression - standardized coefficients\n"
          "(red = increases risk, green = decreases risk)")
plt.xlabel("beta (effect of +1 standard deviation on log-odds)")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_coefficients.png", dpi=150)
plt.close()

# 7d. Effect of regularization strength
plt.figure(figsize=(6, 4))
plt.errorbar(cv_results["param_clf__C"].astype(float), cv_results["mean_test_score"],
             yerr=cv_results["std_test_score"], marker="o", capsize=3)
plt.xscale("log")
plt.xlabel("C (log scale)  <- stronger regularization | weaker ->")
plt.ylabel("CV ROC-AUC")
plt.title("Logistic Regression - effect of C")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_regularization.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 8. Save results for the comparison step
# ---------------------------------------------------------------
with open(RESULTS_DIR / "04_lr_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred,
              "y_proba": y_proba}).to_csv(RESULTS_DIR / "04_lr_predictions.csv",
                                          index=False)
coef.to_csv(RESULTS_DIR / "04_lr_coefficients.csv")
vif.to_csv(RESULTS_DIR / "04_lr_vif.csv", header=["vif"])

section("DONE")
print(f"Figures: {FIG_DIR}   Results: {RESULTS_DIR}")
