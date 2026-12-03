"""
Step 6 - Comparison of the three techniques
Input : results/03_rf_*, results/04_lr_*, results/05_km_*
Output: figures/06_*.png, results/06_comparison.csv, results/06_comparison_table.tex,
        results/06_bootstrap_ci.csv, results/06_mcnemar.csv
"""
import json
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)

from common import FIG_DIR, RANDOM_STATE, RESULTS_DIR, section

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)

MODELS = {
    "Random Forest": "03_rf",
    "Logistic Regression": "04_lr",
    "K-Means": "05_km",
}
EXTRA = {   # qualitative info for the table
    "Random Forest": {"type": "Supervised", "features": 12, "interpretability": "Low-Medium"},
    "Logistic Regression": {"type": "Supervised", "features": 12, "interpretability": "High"},
    "K-Means": {"type": "Unsupervised", "features": 6, "interpretability": "High (profiles)"},
}
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
N_BOOT = 1000

# ---------------------------------------------------------------
# 1. Load results
# ---------------------------------------------------------------
metrics, preds = {}, {}
for name, prefix in MODELS.items():
    with open(RESULTS_DIR / f"{prefix}_metrics.json") as f:
        metrics[name] = json.load(f)
    preds[name] = pd.read_csv(RESULTS_DIR / f"{prefix}_predictions.csv")

# Sanity check: all models were evaluated on the same test patients
y_true = preds["Random Forest"]["y_true"].values
for name, p in preds.items():
    assert (p["y_true"].values == y_true).all(), f"{name} uses a different test set"

section("1. DATA")
print(f"Test patients: {len(y_true)}   (same for the 3 models: OK)")

# ---------------------------------------------------------------
# 2. Comparison table
# ---------------------------------------------------------------
section("2. COMPARISON TABLE (test set)")
rows = []
for name, m in metrics.items():
    row = {"model": name, **EXTRA[name]}
    row.update({c: m[c] for c in METRIC_COLS})
    row["train_time_s"] = m["train_time_s"]
    rows.append(row)
table = pd.DataFrame(rows).set_index("model")
print(table.to_string())
table.to_csv(RESULTS_DIR / "06_comparison.csv")

# LaTeX table ready for the IEEE paper
latex = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Comparison of the three techniques on the test set (13,713 patients)}",
    r"\label{tab:comparison}",
    r"\begin{tabular}{lccc}",
    r"\hline",
    r"Metric & RF & LR & K-Means \\",
    r"\hline",
]
names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
         "f1": "F1-score", "roc_auc": "ROC-AUC", "train_time_s": "Train time (s)"}
for col, label in names.items():
    vals = [table.loc[m, col] for m in MODELS]
    best = max(vals) if col != "train_time_s" else min(vals)
    cells = [rf"\textbf{{{v:.4f}}}" if v == best else f"{v:.4f}" for v in vals]
    latex.append(f"{label} & " + " & ".join(cells) + r" \\")
latex += [r"\hline", r"\end{tabular}", r"\end{table}"]
(RESULTS_DIR / "06_comparison_table.tex").write_text("\n".join(latex))
print("\nLaTeX table saved to results/06_comparison_table.tex")

# ---------------------------------------------------------------
# 3. Bootstrap 95% confidence intervals (accuracy and AUC)
# ---------------------------------------------------------------
section(f"3. BOOTSTRAP 95% CI ({N_BOOT} resamples of the test set)")
rng = np.random.default_rng(RANDOM_STATE)
n = len(y_true)
boot = {name: {"accuracy": [], "roc_auc": []} for name in MODELS}
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)          # same resample for every model
    for name, p in preds.items():
        boot[name]["accuracy"].append(accuracy_score(y_true[idx], p["y_pred"].values[idx]))
        boot[name]["roc_auc"].append(roc_auc_score(y_true[idx], p["y_proba"].values[idx]))

ci_rows = []
for name in MODELS:
    for metric in ["accuracy", "roc_auc"]:
        vals = np.array(boot[name][metric])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ci_rows.append({"model": name, "metric": metric, "value": metrics[name][metric],
                        "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
ci = pd.DataFrame(ci_rows)
print(ci.to_string(index=False))
ci.to_csv(RESULTS_DIR / "06_bootstrap_ci.csv", index=False)

# Bootstrap distribution of the RF - LR difference
diff_acc = np.array(boot["Random Forest"]["accuracy"]) - np.array(boot["Logistic Regression"]["accuracy"])
diff_auc = np.array(boot["Random Forest"]["roc_auc"]) - np.array(boot["Logistic Regression"]["roc_auc"])
print(f"\nRF - LR accuracy difference: 95% CI "
      f"[{np.percentile(diff_acc, 2.5):.4f}, {np.percentile(diff_acc, 97.5):.4f}]")
print(f"RF - LR AUC difference:      95% CI "
      f"[{np.percentile(diff_auc, 2.5):.4f}, {np.percentile(diff_auc, 97.5):.4f}]")
print("If the interval does not contain 0, the difference is significant")

# ---------------------------------------------------------------
# 4. McNemar test for every pair of models
# ---------------------------------------------------------------
section("4. McNEMAR TEST (are the accuracy differences significant?)")
mc_rows = []
for a, b in combinations(MODELS, 2):
    correct_a = preds[a]["y_pred"].values == y_true
    correct_b = preds[b]["y_pred"].values == y_true
    n_ab = int((correct_a & ~correct_b).sum())     # A right, B wrong
    n_ba = int((~correct_a & correct_b).sum())     # A wrong, B right
    p_value = binomtest(n_ab, n_ab + n_ba, 0.5).pvalue
    mc_rows.append({"model_A": a, "model_B": b, "A_right_B_wrong": n_ab,
                    "A_wrong_B_right": n_ba, "p_value": p_value,
                    "significant_5%": p_value < 0.05})
mcnemar = pd.DataFrame(mc_rows)
print(mcnemar.to_string(index=False))
mcnemar.to_csv(RESULTS_DIR / "06_mcnemar.csv", index=False)

# ---------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------
colors = {"Random Forest": "tab:green", "Logistic Regression": "tab:blue",
          "K-Means": "tab:red"}

# 5a. ROC curves together
fig, ax = plt.subplots(figsize=(6, 6))
for name, p in preds.items():
    fpr, tpr, _ = roc_curve(y_true, p["y_proba"])
    ax.plot(fpr, tpr, color=colors[name],
            label=f"{name} (AUC = {metrics[name]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.5)")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves - comparison of the three techniques")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_roc_comparison.png", dpi=150)
plt.close()

# 5c. Grouped bar chart of the metrics
plot_df = table[METRIC_COLS].reset_index().melt(id_vars="model", var_name="metric",
                                                value_name="value")
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=plot_df, x="metric", y="value", hue="model",
                 palette=[colors[m] for m in MODELS])
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
ax.set_ylim(0.5, 0.85)
ax.set_title("Test-set metrics by technique")
ax.set_ylabel("Score")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_metrics_comparison.png", dpi=150)
plt.close()

section("DONE")
print(f"Figures: {FIG_DIR}   Results: {RESULTS_DIR}")
