"""
Step 1 - Exploratory Data Analysis (EDA)
Cardiovascular Disease dataset (sulianova/cardiovascular-disease-dataset)

Only inspects the data. Nothing is modified or saved except figures.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "cardio_train.csv"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

def section(title):
    """Print a visible section header in the console."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

# ---------------------------------------------------------------
# 1. Load the data (the file is separated by ';')
# ---------------------------------------------------------------
df = pd.read_csv(DATA_FILE, sep=";")

# Age comes in days; we create a years version ONLY for reading the plots.
# (The real transformation is done in Step 2.)
df["age_years"] = (df["age"] / 365.25).round(1)

# ---------------------------------------------------------------
# 2. Basic structure
# ---------------------------------------------------------------
section("1. STRUCTURE")
print(f"Rows: {df.shape[0]}   Columns: {df.shape[1] - 1} (+ age_years helper)")
print("\nFirst rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)

section("2. MISSING VALUES AND DUPLICATES")
print("Missing values per column:")
print(df.isna().sum())
print(f"\nDuplicated rows (ignoring id): {df.drop(columns='id').duplicated().sum()}")

# ---------------------------------------------------------------
# 3. Descriptive statistics
# ---------------------------------------------------------------
section("3. DESCRIPTIVE STATISTICS")
pd.set_option("display.width", 150)
print(df.drop(columns="id").describe().T.round(2))

# ---------------------------------------------------------------
# 4. Outlier inspection (medically implausible values)
# ---------------------------------------------------------------
section("4. IMPLAUSIBLE VALUES")
checks = {
    "ap_hi <= 0": df["ap_hi"] <= 0,
    "ap_lo <= 0": df["ap_lo"] <= 0,
    "ap_hi > 250": df["ap_hi"] > 250,
    "ap_lo > 200": df["ap_lo"] > 200,
    "ap_lo > ap_hi": df["ap_lo"] > df["ap_hi"],
    "height < 120 cm": df["height"] < 120,
    "height > 220 cm": df["height"] > 220,
    "weight < 30 kg": df["weight"] < 30,
    "weight > 200 kg": df["weight"] > 200,
}
any_problem = pd.Series(False, index=df.index)
for name, mask in checks.items():
    print(f"{name:<18} {mask.sum():>6} rows")
    any_problem |= mask
print(f"\nRows with at least one problem: {any_problem.sum()} "
      f"({any_problem.mean() * 100:.2f}% of the data)")

# ---------------------------------------------------------------
# 5. Target balance
# ---------------------------------------------------------------
section("5. TARGET BALANCE (cardio)")
counts = df["cardio"].value_counts().sort_index()
print(pd.DataFrame({"count": counts,
                    "percent": (counts / len(df) * 100).round(2)}))

plt.figure(figsize=(5, 4))
ax = sns.countplot(x="cardio", data=df, hue="cardio", palette="Set2", legend=False)
ax.set_xticks([0, 1], ["No disease (0)", "Disease (1)"])
ax.set_title("Target distribution")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_target_balance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 6. Distributions of numeric variables
# ---------------------------------------------------------------
numeric_cols = ["age_years", "height", "weight", "ap_hi", "ap_lo"]

fig, axes = plt.subplots(1, len(numeric_cols), figsize=(20, 4))
for ax, col in zip(axes, numeric_cols):
    sns.histplot(df[col], bins=50, ax=ax, color="steelblue")
    ax.set_title(col)
plt.suptitle("Distributions of numeric variables (raw data)")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_histograms.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, len(numeric_cols), figsize=(20, 4))
for ax, col in zip(axes, numeric_cols):
    sns.boxplot(y=df[col], ax=ax, color="lightcoral")
    ax.set_title(col)
plt.suptitle("Boxplots - outliers in raw data")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_boxplots.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 7. Correlation with the target
# ---------------------------------------------------------------
section("6. CORRELATION WITH cardio")
corr = df.drop(columns=["id", "age"]).corr()
print(corr["cardio"].drop("cardio").sort_values(ascending=False).round(3))

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_correlation.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 8. Categorical variables vs target (disease rate per category)
# ---------------------------------------------------------------
section("7. DISEASE RATE BY CATEGORY (%)")
categorical_cols = ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
for col in categorical_cols:
    rate = (df.groupby(col)["cardio"].mean() * 100).round(1)
    print(f"\n{col}:\n{rate.to_string()}")

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.flat, categorical_cols):
    rate = df.groupby(col)["cardio"].mean() * 100
    sns.barplot(x=rate.index, y=rate.values, ax=ax, color="seagreen")
    ax.set_title(f"% disease by {col}")
    ax.set_ylabel("% with cardio = 1")
    ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_categorical_vs_cardio.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 9. Age vs target
# ---------------------------------------------------------------
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="age_years", hue="cardio", bins=30,
             element="step", stat="density", common_norm=False)
plt.title("Age distribution by cardio")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_age_vs_cardio.png", dpi=150)
plt.close()

section("DONE")
print(f"Figures saved in: {FIG_DIR}")
