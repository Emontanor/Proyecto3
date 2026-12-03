"""
Step 5 - Clustering: K-Means
Input : data/cardio_clean.csv (through common.py)
Output: figures/05_*.png, results/05_km_metrics.json,
        results/05_km_predictions.csv, results/05_km_profiles.csv
"""
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score,
                             normalized_mutual_info_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, RANDOM_STATE, RESULTS_DIR, load_split, section

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)

# Features used to BUILD the clusters (continuous / ordinal clinical variables)
CLUSTER_FEATURES = ["age", "ap_hi", "ap_lo", "bmi", "cholesterol", "gluc"]
K_RANGE = range(2, 9)
K_FINAL = None          # None -> k with best silhouette; set an int to override
SIL_SAMPLE = 10_000     # silhouette is O(N^2), computed on a sample

# ---------------------------------------------------------------
# 1. Data (same split) and scaling (fit on train only)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = load_split()
scaler = StandardScaler().fit(X_train[CLUSTER_FEATURES])
Z_train = scaler.transform(X_train[CLUSTER_FEATURES])
Z_test = scaler.transform(X_test[CLUSTER_FEATURES])

section("1. DATA")
print(f"Train: {Z_train.shape}   Test: {Z_test.shape}")
print(f"Clustering features: {CLUSTER_FEATURES}")
print("cardio is NOT used to build the clusters, only to evaluate them")

# ---------------------------------------------------------------
# 2. Choosing k: elbow (inertia) and silhouette
# ---------------------------------------------------------------
section("2. CHOOSING k")
rows = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z_train)
    sil = silhouette_score(Z_train, km.labels_, sample_size=SIL_SAMPLE,
                           random_state=RANDOM_STATE)
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    print(f"k={k}   inertia={km.inertia_:>12.1f}   silhouette={sil:.4f}")
k_table = pd.DataFrame(rows)

best_k = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
k = K_FINAL if K_FINAL is not None else best_k
print(f"\nBest silhouette at k={best_k}.  Using k={k}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(k_table["k"], k_table["inertia"], marker="o")
axes[0].set_title("Elbow method")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inertia (WCSS)")
axes[1].plot(k_table["k"], k_table["silhouette"], marker="o", color="darkorange")
axes[1].axvline(k, color="gray", linestyle="--", label=f"chosen k={k}")
axes[1].set_title("Silhouette coefficient")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Mean silhouette")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "05_elbow_silhouette.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. Final model
# ---------------------------------------------------------------
start = time.time()
km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z_train)
train_time = time.time() - start
train_labels = km.labels_
test_labels = km.predict(Z_test)          # nearest centroid

# ---------------------------------------------------------------
# 4. Cluster profiles (ALL features, original units, train set)
# ---------------------------------------------------------------
section("3. CLUSTER PROFILES (train set, original units)")
profile_df = X_train.copy()
profile_df["cardio"] = y_train.values
profile_df["cluster"] = train_labels
profiles = profile_df.groupby("cluster").mean().round(2)
profiles.insert(0, "size", profile_df["cluster"].value_counts().sort_index())
profiles.insert(1, "size_%", (profiles["size"] / len(profile_df) * 100).round(1))
profiles = profiles.sort_values("cardio")          # low -> high risk
print(profiles.T.to_string())
print("\nBinary columns (gender, smoke, alco, active, cardio) show the share with value 1")

# ---------------------------------------------------------------
# 5. Clusters vs real disease
# ---------------------------------------------------------------
section("4. CLUSTERS vs cardio")
rate_train = profile_df.groupby("cluster")["cardio"].mean()   # risk per cluster

crosstab = pd.crosstab(test_labels, y_test.values,
                       rownames=["cluster"], colnames=["cardio"])
crosstab["disease_%"] = (crosstab[1] / crosstab.sum(axis=1) * 100).round(1)
print("Test set - patients per cluster and class:")
print(crosstab.loc[profiles.index].to_string())

ari = adjusted_rand_score(y_test, test_labels)
nmi = normalized_mutual_info_score(y_test, test_labels)
print(f"\nAdjusted Rand Index (ARI): {ari:.4f}")
print(f"Normalized Mutual Info (NMI): {nmi:.4f}")

# Clusters as a crude classifier: score = disease rate of the cluster (from TRAIN)
y_proba = pd.Series(test_labels).map(rate_train).values
y_pred = (y_proba > 0.5).astype(int)

sil_test = silhouette_score(Z_test, test_labels, sample_size=SIL_SAMPLE,
                            random_state=RANDOM_STATE)
metrics = {
    "model": "K-Means",
    "best_params": {"k": k, "features": CLUSTER_FEATURES},
    "silhouette_test": round(sil_test, 4),
    "ari": round(ari, 4),
    "nmi": round(nmi, 4),
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    "train_time_s": round(train_time, 2),
}
section("5. METRICS (clusters used as a risk score)")
for name, v in metrics.items():
    print(f"{name:<16} {v}")

# ---------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------
order = list(profiles.index)                       # low -> high risk
labels_txt = [f"C{c}" for c in order]

# 6a. Profile heatmap: standardized centroid of each cluster
centroids = pd.DataFrame(km.cluster_centers_, columns=CLUSTER_FEATURES).loc[order]
plt.figure(figsize=(8, 0.6 * k + 2))
sns.heatmap(centroids, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            yticklabels=labels_txt)
plt.title("K-Means centroids (standard deviations from the mean)")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_cluster_profiles.png", dpi=150)
plt.close()

# 6b. Disease rate per cluster (test set)
plt.figure(figsize=(6, 4))
rates = crosstab.loc[order, "disease_%"]
ax = sns.barplot(x=labels_txt, y=rates.values, color="indianred")
ax.axhline(y_test.mean() * 100, color="black", linestyle="--", label="overall rate")
for i, v in enumerate(rates.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_ylim(0, 100)
ax.set_ylabel("% with cardiovascular disease")
ax.set_title("Disease rate per cluster (test set)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "05_cardio_rate_by_cluster.png", dpi=150)
plt.close()

# 6c. PCA 2D projection (sample of the test set, for readability)
pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z_train)
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(Z_test), size=min(5000, len(Z_test)), replace=False)
P = pca.transform(Z_test[idx])
C = pca.transform(km.cluster_centers_)
var = pca.explained_variance_ratio_

plt.figure(figsize=(7, 6))
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=[f"C{c}" for c in test_labels[idx]],
                hue_order=labels_txt, palette="tab10", s=10, alpha=0.5)
plt.scatter(C[order, 0], C[order, 1], c="black", marker="X", s=200, label="centroids")
plt.xlabel(f"PC1 ({var[0] * 100:.1f}% variance)")
plt.ylabel(f"PC2 ({var[1] * 100:.1f}% variance)")
plt.title("K-Means clusters projected with PCA (test sample)")
plt.legend(markerscale=2)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_pca_clusters.png", dpi=150)
plt.close()

section("6. PCA")
print(f"Variance explained: PC1 {var[0] * 100:.1f}%  PC2 {var[1] * 100:.1f}%  "
      f"total {var.sum() * 100:.1f}%")
print("PCA loadings (how each feature builds each component):")
print(pd.DataFrame(pca.components_.T, index=CLUSTER_FEATURES,
                   columns=["PC1", "PC2"]).round(3).to_string())

# ---------------------------------------------------------------
# 7. Save results for the comparison step
# ---------------------------------------------------------------
with open(RESULTS_DIR / "05_km_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
pd.DataFrame({"y_true": y_test.values, "y_pred": y_pred, "y_proba": y_proba,
              "cluster": test_labels}).to_csv(RESULTS_DIR / "05_km_predictions.csv",
                                              index=False)
profiles.to_csv(RESULTS_DIR / "05_km_profiles.csv")
k_table.to_csv(RESULTS_DIR / "05_km_k_selection.csv", index=False)

section("DONE")
print(f"Figures: {FIG_DIR}   Results: {RESULTS_DIR}")
