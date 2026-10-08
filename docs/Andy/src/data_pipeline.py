from pathlib import Path
import pandas as pd 
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent

BASE_DIR = SCRIPT_DIR.parent

# 1. File paths configuration
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "malicious_phish.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Ingest raw dataset
print(f"loading raw data from: {RAW_DATA_PATH}")
df = pd.read_csv(RAW_DATA_PATH)

TEXT_COL = "url"
LABEL_COL = "type"

print(f"Initial row count: {len(df)}")

# 3. Clean missing values and drop duplicates
df = df[[TEXT_COL, LABEL_COL]].dropna()
df = df.drop_duplicates(subset=[TEXT_COL])
print(f"Row count after removing missing values & duplicates: {len(df)}")

# Filter out corrupted rows containing raw control characters                                              
df = df[~df[TEXT_COL].astype(str).str.contains(r'[\x00-\x1f\x7f-\x9f]', regex=True)]    

# 4. Standardize labels into binary integers (0 = Benign, 1 = Malicious)
# Adjust the mapping values to match the raw strings in the dataset
label_mapping = {
    "benign": 0,
    "good": 0,
    "ham": 0,
    "malicious": 1,
    "phishing": 1,
    "spam": 1,
}

# Convert label column to lower-case string before mapping
df[LABEL_COL] = df[LABEL_COL].astype(str).str.lower().map(label_mapping)

# Drop any rows where labels did not match expected classes
df = df.dropna(subset=[LABEL_COL])
df[LABEL_COL] = df[LABEL_COL].astype(int)

# 5. Inspect class balance
print("\n--- Class balance distribution ---")
balance_counts = df[LABEL_COL].value_counts()
balance_pct = df[LABEL_COL].value_counts(normalize=True) * 100
for label_val, count in balance_counts.items():
    label_name = "Malicious (1)" if label_val == 1 else "Benign (0)"
    print(f"{label_name}: {count} samples ({balance_pct[label_val]:.2f}%)")
    
# 6. Strict partitioning (70% train, 15% validation, 15% test)
# Stratify ensures each partition preserves the exact same class balance

train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42,
    stratify=df[LABEL_COL]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df[LABEL_COL]
)

# 7. Save partitioned sets to eliminate data leakage
train_path = OUTPUT_DIR / "train.csv"
val_path = OUTPUT_DIR / "val.csv"
test_path = OUTPUT_DIR / "test.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print("\n--- Data splitting complete ---")
print(f"Train partition: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%) -> {train_path}")
print(f"Validation partition: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%) -> {val_path}")
print(f"Test partition: {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%) -> {test_path}")
