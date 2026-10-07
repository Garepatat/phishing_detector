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

X_train = train_df[TEXT_COL].astype(str).tolist()
y_train = train_df[LABEL_COL].astype(np.float32).values

X_val = val_df[TEXT_COL].astype(str).tolist()
y_val = val_df[LABEL_COL].astype(np.float32).values

# 3. Setup TextVectorization layer (multi-hot encoding)
# Multi-hots maps token vocabulary into a binary feature presence vector
MAX_TOKENS = 10000  # Maximum number of unique tokens to consider

vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode="multi_hot"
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
    verbose=1
)

# 7. Save trained model artifact for inference in Streamlit
SAVE_PATH = MODEL_DIR / "phishing_dense_model.keras"
model.save(str(SAVE_PATH))
print(f"\nModel successfully saved to: {SAVE_PATH}")

