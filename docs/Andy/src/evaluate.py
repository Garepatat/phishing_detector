import os
import sys

# Force UTF-8 runtime encoding across Windows
os.environ["PYTHONUTF8"] = "1"
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras.layers import StringLookup
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)

# 1. Configure paths
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
TEST_CSV_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "phishing_dense_model.keras"

# 2. Register custom URL standardization (required for Keras model deserialization)
@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")
def custom_url_standardize(input_data):
    lowercase = tf.strings.lower(input_data)
    # Strip protocol schemes (http://, https://), leading www., and trailing slashes
    cleaned = tf.strings.regex_replace(lowercase, r"^https?:\/\/", "")
    cleaned = tf.strings.regex_replace(cleaned, r"^www\.", "")
    cleaned = tf.strings.regex_replace(cleaned, r"\/+$", "")
    # Replace underscores in raw URL with spaces first so path params like 'nav_logo' split cleanly
    cleaned = tf.strings.regex_replace(cleaned, r"_", " ")
    # Flag structural spoofing indicators inside the hostname (before first /, ?, or #):
    # 1) Hyphenated hostnames (e.g., 'amazon-prirne.com')
    cleaned = tf.strings.regex_replace(
        cleaned, r"^([^\/\?\#]*-[^\/\?\#]*)", r"feat_hyphen_host \1"
    )
    # 2) Deep subdomain chains (3+ dots in hostname, e.g., 'amazon.de.newssend0.com')
    cleaned = tf.strings.regex_replace(
        cleaned, r"^([^\/\?\#]*\.[^\/\?\#]*\.[^\/\?\#]*\.[^\/\?\#]*)", r"feat_deep_sub \1"
    )
    # Extract TLD-independent registered host ('host_amazon') and TLD ('tld_nl', 'tld_com')
    # tokens at the start of the URL so legitimate international domains ('amazon.nl',
    # 'amazon.co.uk', 'amazon.com', 'github.com') share the same safe 'host_<brand>' token,
    # while brand names in paths or hyphenated spoofs remain bare tokens ('amazon').
    cleaned = tf.strings.regex_replace(
        cleaned,
        r"^([a-z0-9]+)\.(co|com|org|net|edu|gov|ac)\.([a-z]{2})([\/\?\#]|$)",
        r"host_\1 tld_\2_\3 \4"
    )
    cleaned = tf.strings.regex_replace(
        cleaned,
        r"^([a-z0-9]+)\.([a-z0-9]+)\.(co|com|org|net|edu|gov|ac)\.([a-z]{2})([\/\?\#]|$)",
        r"sub_\1 host_\2 tld_\3_\4 \5"
    )
    cleaned = tf.strings.regex_replace(
        cleaned,
        r"^([a-z0-9]+)\.(com|org|net|edu|gov|nl|de|uk|fr|es|it|eu|be|ca|au|jp|us|io|co|info)([\/\?\#]|$)",
        r"host_\1 tld_\2 \3"
    )
    cleaned = tf.strings.regex_replace(
        cleaned,
        r"^([a-z0-9]+)\.([a-z0-9]+)\.(com|org|net|edu|gov|nl|de|uk|fr|es|it|eu|be|ca|au|jp|us|io|co|info)([\/\?\#]|$)",
        r"sub_\1 host_\2 tld_\3 \4"
    )
    # Convert all non-alphanumeric delimiters (except underscore in synthetic tokens) to spaces
    cleaned = tf.strings.regex_replace(cleaned, r"[^a-z0-9_]", " ")
    # Remove standalone protocol and boilerplate stopwords ('http', 'https', 'www')
    cleaned = tf.strings.regex_replace(cleaned, r"\b(http|https|www)\b", " ")
    return cleaned

# 3. Load holdout test dataset
if not TEST_CSV_PATH.exists():
    raise FileNotFoundError(f"Test dataset not found at: {TEST_CSV_PATH}")

test_df = pd.read_csv(TEST_CSV_PATH)
test_df = test_df[~test_df["url"].astype(str).str.contains(r"[\x00-\x1f\x7f-\x9f]", regex=True)]
X_test = test_df["url"].astype(str).tolist()
y_test = test_df["type"].astype(np.float32).values

print(f"Loaded holdout test dataset: {len(X_test)} samples.")

# 4. Load trained model with UTF-8 safe StringLookup vocabulary loader
original_load_assets = StringLookup.load_assets

def safe_load_assets(self, dir_path):
    if self.input_vocabulary is not None:
        return
    vocabulary_filepath = tf.io.gfile.join(dir_path, "vocabulary.txt")
    with open(vocabulary_filepath, "r", encoding="utf-8") as f:
        content = f.read()
        lines = content.split("\r\n") if "\r\n" in content else content.split("\n")
        while lines and lines[-1] == "":
            lines.pop()
        values = [str(line) for line in lines]
        self.set_vocabulary(values)

try:
    StringLookup.load_assets = safe_load_assets
    model = tf.keras.models.load_model(str(MODEL_PATH))
finally:
    StringLookup.load_assets = original_load_assets

# 5. Generate batch predictions over the holdout test set
print("Running inference on holdout test set...")
test_dataset = tf.data.Dataset.from_tensor_slices(X_test).batch(256).prefetch(tf.data.AUTOTUNE)
raw_probabilities = model.predict(test_dataset, verbose=1).flatten()

# 6. Evaluate at default decision threshold (tau = 0.50)
tau = 0.50
y_pred = (raw_probabilities >= tau).astype(int)

cm = confusion_matrix(y_test, y_pred)
auc = roc_auc_score(y_test, raw_probabilities)

print("\n" + "=" * 65)
print(f"PART 1: HOLDOUT TEST SET EVALUATION REPORT (Threshold = {tau:.2f})")
print("=" * 65)
print(f"ROC-AUC Score: {auc:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Benign (0)", "Phishing (1)"], digits=4))

print("Confusion Matrix:")
print(f"True Negatives  (Safe correctly allowed):      {cm[0][0]}")
print(f"False Positives (False alarm on safe URL):     {cm[0][1]}")
print(f"False Negatives (Missed phishing attack):      {cm[1][0]}")
print(f"True Positives  (Phishing correctly blocked):  {cm[1][1]}")

# 7. Decision Threshold Trade-Off Analysis (Core variation from Exploration Plan)
print("\n" + "=" * 65)
print("PART 2: DECISION THRESHOLD TRADE-OFF ANALYSIS (PRECISION VS. RECALL)")
print("=" * 65)
print(f"{'Threshold':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'False Positives':<16} | {'Missed Phishing (FN)'}")
print("-" * 85)
for t in [0.20, 0.35, 0.50, 0.65, 0.80]:
    preds_t = (raw_probabilities >= t).astype(int)
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, preds_t).ravel()
    prec_t = precision_score(y_test, preds_t, zero_division=0)
    rec_t = recall_score(y_test, preds_t, zero_division=0)
    f1_t = f1_score(y_test, preds_t, zero_division=0)
    print(f"{t:<12.2f} | {prec_t:<10.4f} | {rec_t:<10.4f} | {f1_t:<10.4f} | {fp_t:<16d} | {fn_t}")

# 8. Behavioral Test / Golden Test Suite (Real-World Safe & Spoofing Edge Cases)
print("\n" + "=" * 65)
print("PART 3: BEHAVIORAL SANITY CHECK (GOLDEN TEST SUITE)")
print("=" * 65)
golden_cases = [
    # (URL, Expected label: 0 = Benign/Safe, 1 = Malicious/Phishing)
    ("https://www.amazon.com", 0),
    ("https://www.amazon.nl", 0),
    ("https://www.amazon.nl/ref=nav_logo", 0),
    ("https://www.amazon.com/dp/B08N5WRWNW", 0),
    ("https://github.com/addyosmani/agent-skills/blob/main/docs/adoption-guide.md", 0),
    ("https://www.google.com/search?q=machine+learning", 0),
    ("https://en.wikipedia.org/wiki/Deep_learning", 0),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", 0),
    ("http://amazon-prirne.com/login", 1),
    ("http://amazon.de.newssend0.com/ap/signin", 1),
    ("http://paypal.com-confirm-account-login.tk/webscr", 1),
    ("http://appleid.apple.co.uk.verify8.srv-woa1.com/login.php", 1),
]

golden_urls = [c[0] for c in golden_cases]
golden_expected = [c[1] for c in golden_cases]
golden_scores = model.predict(tf.constant(golden_urls, dtype=tf.string), verbose=0).flatten()

passed = 0
for url, exp, score in zip(golden_urls, golden_expected, golden_scores):
    pred_label = 1 if score >= 0.50 else 0
    ok = pred_label == exp
    passed += int(ok)
    status = "PASS" if ok else "FAIL"
    exp_str = "PHISHING" if exp == 1 else "SAFE"
    print(f"[{status}] Score: {score:.4f} (Expected: {exp_str:<8}) | {url}")

print("-" * 65)
print(f"Golden Test Suite Result: {passed}/{len(golden_cases)} passed.")
print("=" * 65)
