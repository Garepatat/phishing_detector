import os
import sys

# Force UTF-8 encoding across Windows runtime
os.environ["PYTHONUTF8"] = "1"
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics

# 1. File paths configuration
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed" 
MODEL_DIR = BASE_DIR / "models" 
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Ingest preprocessed splits
print(f"Loading datasets from: {PROCESSED_DIR}")
train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
val_df = pd.read_csv(PROCESSED_DIR / "val.csv")

# Column mapping
TEXT_COL = "url"
LABEL_COL = "type"

# Filter out corrupted URLs containing raw binary/control characters
train_df = train_df[~train_df[TEXT_COL].astype(str).str.contains(r'[\x00-\x1f\x7f-\x9f]', regex=True)]
val_df = val_df[~val_df[TEXT_COL].astype(str).str.contains(r'[\x00-\x1f\x7f-\x9f]', regex=True)]

X_train = train_df[TEXT_COL].astype(str).tolist()
y_train = train_df[LABEL_COL].astype(np.float32).values

X_val = val_df[TEXT_COL].astype(str).tolist()
y_val = val_df[LABEL_COL].astype(np.float32).values

# 3. Setup TextVectorization layer (multi-hot encoding)
# Multi-hots maps token vocabulary into a binary feature presence vector
MAX_TOKENS = 20000  # Maximum number of unique tokens (including host_ and tld_ structural tokens)

# Custom URL standardizer: strips protocol and web boilerplate, extracts TLD-independent
# registered host tokens ('host_amazon') and spoofing indicators, then splits delimiters
import keras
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

vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode="multi_hot",
    standardize=custom_url_standardize,
    split="whitespace"
)

# Adapt vectorizer strictly to training data to prevent data leakage
print("Adapting TextVectorization layer to training data...")
vectorizer.adapt(X_train)

# 4. Assemble feedforward dense architecture
# Direct inclusion of the vectorizer allows end-to-end inference on raw strings
inputs = tf.keras.Input(shape=(), dtype=tf.string)
vectorized_inputs = vectorizer(inputs)

x = layers.Dense(64, activation="relu")(vectorized_inputs)
x = layers.Dropout(0.3)(x)
x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs=inputs, outputs=outputs)

# 5. Compile with binary crossentropy and Adam
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss=losses.BinaryCrossentropy(),
    metrics=[
        metrics.BinaryAccuracy(name="accuracy"),
        metrics.Precision(name="precision"),
        metrics.Recall(name="recall")
    ]
)

model.summary()

# 6. Train the neural network
EPOCHS = 10
BATCH_SIZE = 128

train_dataset = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# Use unweighted (calibrated) binary cross-entropy so output probabilities reflect
# true empirical risk and unseen/OOV tokens do not default to a 0.80+ malicious prior
class_weight = {
    0: 1.0,
    1: 1.0
}

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]

print("\nStarting model training...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight,
    verbose=1
)

# 7. Save trained model artifact for inference in Streamlit
# Safely patch StringLookup.save_assets to write vocabulary with UTF-8 on Windows
from keras.layers import StringLookup
original_save_assets = StringLookup.save_assets

def safe_save_assets(self, dir_path):
    if self.input_vocabulary is not None:
        return
    vocabulary = self.get_vocabulary(include_special_tokens=True)
    vocabulary_filepath = tf.io.gfile.join(dir_path, "vocabulary.txt")
    with open(vocabulary_filepath, "w", encoding="utf-8") as f:
        f.write("\n".join([str(w) for w in vocabulary]))

try:
    StringLookup.save_assets = safe_save_assets
    SAVE_PATH = MODEL_DIR / "phishing_dense_model.keras"
    model.save(str(SAVE_PATH))
    print(f"\nModel successfully saved to: {SAVE_PATH}")
finally:
    StringLookup.save_assets = original_save_assets
