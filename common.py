"""
Shared helpers for all model scripts (steps 3, 4, 5 and 6).
Guarantees every technique uses the same data and the same train/test split.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "cardio_clean.csv"
FIG_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42      # fixed seed -> reproducible results
TEST_SIZE = 0.20       # 80% train / 20% test
TARGET = "cardio"

def load_data():
    """Return the clean dataset as (X, y)."""
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return X, y

def load_split():
    """Return X_train, X_test, y_train, y_test (stratified, fixed seed)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=TEST_SIZE,
                            stratify=y, random_state=RANDOM_STATE)

def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
