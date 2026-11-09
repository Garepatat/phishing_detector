"""
MNIST experimenten
==================
We trainen een simpel neural network op MNIST (handgeschreven cijfers)
en kijken wat er gebeurt als we één instelling veranderen:

  1. Aantal epochs
  2. Hoeveel trainingsdata
  3. Aantal neuronen
  4. Learning rate
  5. Dropout

Alle instellingen staan in config.json (niet in deze code).
De resultaten komen in website/data.js.
Open daarna website/index.html in je browser.

Starten:  python train.py
     of:  python train.py --config mijn_config.json
"""

import argparse
import json
import platform
import subprocess
from datetime import datetime

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------------
# Config inlezen
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train MNIST-modellen en schrijf de resultaten naar de website.")
parser.add_argument("--config", default="config.json", help="pad naar het configbestand")
args = parser.parse_args()

with open(args.config) as f:
    config = json.load(f)

SEED = config["seed"]
BASIS = config["basis"]
EPOCHS_HOOFDMODEL = config["epochs_hoofdmodel"]
EPOCHS_EXPERIMENT = config["epochs_experiment"]
REGELS = config["beoordeling"]


# ---------------------------------------------------------------------------
# Data laden
# ---------------------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Pixels van 0-255 naar 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# De laatste plaatjes van de trainingsset gebruiken we als validation set.
# De test set (10.000 plaatjes) gebruiken we niet om keuzes te maken.
val_size = config["data"]["val_size"]
x_val = x_train[-val_size:]
y_val = y_train[-val_size:]
x_train = x_train[:-val_size]
y_train = y_train[:-val_size]
TRAIN_SIZE = len(x_train)


# ---------------------------------------------------------------------------
# Hulpfuncties
# ---------------------------------------------------------------------------
def maak_model(neuronen, learning_rate, dropout):
    tf.keras.utils.set_random_seed(SEED)  # elke run dezelfde startwaarden

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(28, 28)))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(neuronen, activation="relu"))
    if dropout > 0:
        model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(10, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def bepaal_zones(val_loss):
    """De beste epoch is waar de validation loss het laagst is.
    Alle epochs eromheen met een val loss die max 5% hoger is, noemen we 'goed'.
    Daarvoor is underfitting, daarna overfitting."""
    beste = val_loss.index(min(val_loss))
    grens = val_loss[beste] * (1 + REGELS["goede_zone_marge"])

    start = beste
    while start > 0 and val_loss[start - 1] <= grens:
        start = start - 1

    eind = beste
    while eind < len(val_loss) - 1 and val_loss[eind + 1] <= grens:
        eind = eind + 1

    # +1 omdat we epochs tellen vanaf 1
    return {"beste_epoch": beste + 1, "goed_start": start + 1, "goed_eind": eind + 1}


def beoordeel(history):
    """Geeft een label aan een run: underfitting, goed of overfitting."""
    train_acc = history["accuracy"][-1]
    val_acc = history["val_accuracy"][-1]
    val_loss = history["val_loss"]

    if train_acc - val_acc > REGELS["max_verschil_train_val"]:
        return "overfitting"   # train is veel beter dan validation
    if val_loss[-1] > min(val_loss) * (1 + REGELS["max_stijging_val_loss"]):
        return "overfitting"   # val loss is weer flink gestegen
    if val_acc < REGELS["min_val_accuracy"]:
        return "underfitting"  # model is nog niet goed genoeg
    return "goed"


def git_hash():
    """De commit waarmee deze resultaten gemaakt zijn (voor de experiment-log)."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        schoon = subprocess.check_output(["git", "status", "--porcelain", "--", "train.py", args.config], text=True).strip() == ""
        return h if schoon else h + "-gewijzigd"
    except (OSError, subprocess.CalledProcessError):
        return "onbekend"


# ---------------------------------------------------------------------------
# Experiment 1: epochs (hoofdmodel)
# ---------------------------------------------------------------------------
print(f"Hoofdmodel trainen ({EPOCHS_HOOFDMODEL} epochs)...")
model = maak_model(BASIS["neuronen"], BASIS["learning_rate"], BASIS["dropout"])

history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "test_accuracy": []}
beste_loss = 999
beste_gewichten = None

# We trainen steeds 1 epoch, zodat we na elke epoch ook de test set kunnen meten.
# De test accuracy is alleen om te laten zien; we kiezen de beste epoch op val loss.
for epoch in range(EPOCHS_HOOFDMODEL):
    h = model.fit(x_train, y_train, epochs=1, batch_size=BASIS["batch_size"],
                  validation_data=(x_val, y_val), verbose=0)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    history["loss"].append(float(h.history["loss"][0]))
    history["accuracy"].append(float(h.history["accuracy"][0]))
    history["val_loss"].append(float(h.history["val_loss"][0]))
    history["val_accuracy"].append(float(h.history["val_accuracy"][0]))
    history["test_accuracy"].append(float(test_acc))

    print(f"  Epoch {epoch + 1}: train {history['accuracy'][-1]:.2%} | "
          f"val {history['val_accuracy'][-1]:.2%} | test {test_acc:.2%}")

    # Onthoud de gewichten van de epoch met de laagste validation loss
    if history["val_loss"][-1] < beste_loss:
        beste_loss = history["val_loss"][-1]
        beste_gewichten = model.get_weights()

zones = bepaal_zones(history["val_loss"])
print(f"Beste epoch: {zones['beste_epoch']} "
      f"(goede zone: {zones['goed_start']} t/m {zones['goed_eind']})")

# Het beste model gebruiken voor de minigame op de website
model.set_weights(beste_gewichten)
w1, b1, w2, b2 = model.get_weights()

# Voorbeelden uit de test set: de eerste 6 plaatjes en de eerste 6 fouten
kansen = model.predict(x_test, verbose=0)
voorspeld = kansen.argmax(axis=1)
fouten = np.where(voorspeld != y_test)[0]

voorbeelden = []
for i in list(range(6)) + list(fouten[:6]):
    voorbeelden.append({
        "pixels": (x_test[i] * 255).astype(int).flatten().tolist(),
        "echt": int(y_test[i]),
        "voorspeld": int(voorspeld[i]),
        "zekerheid": round(float(kansen[i].max()), 3),
    })


# ---------------------------------------------------------------------------
# Experiment 2 t/m 5: steeds één instelling veranderen
# ---------------------------------------------------------------------------
experimenten = config["experimenten"]

resultaten_experimenten = {}
for parameter in experimenten:
    runs = []
    for waarde in experimenten[parameter]:
        print(f"{parameter} = {waarde} ...")

        # Begin met de standaard instellingen en verander er één
        instellingen = {"train_size": TRAIN_SIZE, **BASIS}
        instellingen[parameter] = waarde
        train_size = instellingen["train_size"]

        m = maak_model(instellingen["neuronen"], instellingen["learning_rate"], instellingen["dropout"])
        h = m.fit(x_train[:train_size], y_train[:train_size],
                  epochs=EPOCHS_EXPERIMENT, batch_size=instellingen["batch_size"],
                  validation_data=(x_val, y_val), verbose=0)
        test_loss, test_acc = m.evaluate(x_test, y_test, verbose=0)

        h = {key: [float(v) for v in waarden] for key, waarden in h.history.items()}
        run = {
            "waarde": waarde,
            "history": h,
            "train": h["accuracy"][-1],
            "validation": h["val_accuracy"][-1],
            "test": float(test_acc),
            "beste_epoch": bepaal_zones(h["val_loss"])["beste_epoch"],
            "label": beoordeel(h),
        }
        runs.append(run)
        print(f"  train {run['train']:.2%} | val {run['validation']:.2%} | "
              f"test {run['test']:.2%} -> {run['label']}")

    resultaten_experimenten[parameter] = runs


# ---------------------------------------------------------------------------
# Opslaan voor de website
# ---------------------------------------------------------------------------
resultaat = {
    "basis": {"train_size": TRAIN_SIZE, **BASIS},
    "val_size": val_size,
    "epochs": {"history": history, "zones": zones},
    "model": {
        # Afronden op 4 decimalen zodat het bestand niet te groot wordt
        "w1": np.round(w1, 4).tolist(),
        "b1": np.round(b1, 4).tolist(),
        "w2": np.round(w2, 4).tolist(),
        "b2": np.round(b2, 4).tolist(),
    },
    "voorbeelden": voorbeelden,
    "fouten_totaal": len(fouten),
    "experimenten": resultaten_experimenten,
    "epochs_experiment": EPOCHS_EXPERIMENT,
    # Waarmee is dit gemaakt? Zo kan iemand anders het precies nadoen.
    "meta": {
        "commit": git_hash(),
        "datum": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "config": config,
    },
}

with open(config["output"], "w") as f:
    f.write("window.MNIST_DATA = " + json.dumps(resultaat) + ";\n")

print(f"Klaar! Resultaten staan in {config['output']}. Open website/index.html")
