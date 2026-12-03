import shutil
from pathlib import Path

import kagglehub

# Project folder (where this script lives) and destination for the data
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Download the dataset (kagglehub saves it in its cache, ~/.cache/kagglehub)
cache_path = Path(kagglehub.dataset_download("sulianova/cardiovascular-disease-dataset"))
print("Downloaded to cache:", cache_path)

# Copy the files from the cache into the project
for file in cache_path.iterdir():
    if file.is_file():
        shutil.copy2(file, DATA_DIR / file.name)
        print("Copied:", DATA_DIR / file.name)
