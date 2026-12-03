"""
Step 2 - Data cleaning
Input : data/cardio_train.csv
Output: data/cardio_clean.csv, data/cleaning_summary.csv, figures 07 and 08
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_FILE = DATA_DIR / "cardio_train.csv"
CLEAN_FILE = DATA_DIR / "cardio_clean.csv"
SUMMARY_FILE = DATA_DIR / "cleaning_summary.csv"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)

def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

# ---------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------
raw = pd.read_csv(RAW_FILE, sep=";")
df = raw.copy()
initial_rows = len(df)

# Correlation BEFORE cleaning (for the before/after comparison)
corr_before = raw.drop(columns="id").corr()["cardio"].drop("cardio")

# ---------------------------------------------------------------
# 2. Apply cleaning rules in order, logging rows removed by each
# ---------------------------------------------------------------
section("1. CLEANING RULES")
log = []

def apply_rule(data, mask_keep, description):
    """Keep rows where mask_keep is True and record how many were removed."""
    before = len(data)
    data = data[mask_keep]
    removed = before - len(data)
    log.append({"rule": description, "rows_removed": removed,
                "rows_remaining": len(data)})
    print(f"{description:<35} removed {removed:>5}   remaining {len(data)}")
    return data

# Rule 1: drop id (column, not rows)
df = df.drop(columns="id")

# Rule 2: exact duplicates
df = apply_rule(df, ~df.duplicated(), "Remove duplicates")

# Rules 3-7: plausible medical ranges
df = apply_rule(df, df["ap_hi"].between(60, 250), "60 <= ap_hi <= 250")
df = apply_rule(df, df["ap_lo"].between(40, 200), "40 <= ap_lo <= 200")
df = apply_rule(df, df["ap_lo"] < df["ap_hi"], "ap_lo < ap_hi")
df = apply_rule(df, df["height"].between(120, 220), "120 <= height <= 220")
df = apply_rule(df, df["weight"].between(30, 200), "30 <= weight <= 200")
df = apply_rule(df, (df["weight"] / (df["height"] / 100) ** 2).between(13, 60), "13 <= bmi <= 60")

total_removed = initial_rows - len(df)
print(f"\nTotal removed: {total_removed} rows "
      f"({total_removed / initial_rows * 100:.2f}%)   Final: {len(df)} rows")

# ---------------------------------------------------------------
# 3. Transformations
# ---------------------------------------------------------------
df["age"] = (df["age"] / 365.25).round(1)            # days -> years
df["gender"] = df["gender"].map({1: 0, 2: 1})        # 0 = woman, 1 = man
df["bmi"] = (df["weight"] / (df["height"] / 100) ** 2).round(2)

# Put the target as last column
cols = [c for c in df.columns if c != "cardio"] + ["cardio"]
df = df[cols].reset_index(drop=True)

# ---------------------------------------------------------------
# 4. Checks on the clean data
# ---------------------------------------------------------------
section("2. CLEAN DATA - DESCRIPTIVE STATISTICS")
print(df.describe().T.round(2))

section("3. TARGET BALANCE AFTER CLEANING")
counts = df["cardio"].value_counts().sort_index()
print(pd.DataFrame({"count": counts,
                    "percent": (counts / len(df) * 100).round(2)}))

section("4. CORRELATION WITH cardio: BEFORE vs AFTER")
corr_after = df.corr()["cardio"].drop("cardio")
comparison = pd.DataFrame({"before": corr_before, "after": corr_after}).round(3)
comparison = comparison.sort_values("after", ascending=False)
print(comparison)   # bmi has no 'before' value (it is new) -> NaN

# ---------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------
# 5a. Boxplots before vs after
box_cols = ["height", "weight", "ap_hi", "ap_lo"]
fig, axes = plt.subplots(2, len(box_cols), figsize=(16, 7))
for i, col in enumerate(box_cols):
    sns.boxplot(y=raw[col], ax=axes[0, i], color="lightcoral")
    axes[0, i].set_title(f"{col} - before")
    sns.boxplot(y=df[col], ax=axes[1, i], color="mediumseagreen")
    axes[1, i].set_title(f"{col} - after")
plt.suptitle("Outliers before and after cleaning")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_boxplots_before_after.png", dpi=150)
plt.close()

# 5b. Correlation heatmap of the clean data
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (clean data)")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_correlation_clean.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 6. Save outputs
# ---------------------------------------------------------------
df.to_csv(CLEAN_FILE, index=False)               # comma-separated now
pd.DataFrame(log).to_csv(SUMMARY_FILE, index=False)

section("DONE")
print(f"Clean data : {CLEAN_FILE}")
print(f"Summary    : {SUMMARY_FILE}")
print(f"Figures    : {FIG_DIR}")
