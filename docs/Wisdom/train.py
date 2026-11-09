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

De resultaten komen in website/data.js.
Open daarna website/index.html in je browser.

Starten:  python train.py
"""

import json
import numpy as np
import tensorflow as tf

# Standaard instellingen
NEURONEN = 64
LEARNING_RATE = 0.001
DROPOUT = 0.0
BATCH_SIZE = 32
EPOCHS_HOOFDMODEL = 30
EPOCHS_EXPERIMENT = 20


# ---------------------------------------------------------------------------
# Data laden
# ---------------------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Pixels van 0-255 naar 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# De laatste 6000 trainingsplaatjes gebruiken we als validation set
x_val = x_train[54000:]
y_val = y_train[54000:]
x_train = x_train[:54000]
y_train = y_train[:54000]


# ---------------------------------------------------------------------------
# Hulpfuncties
# ---------------------------------------------------------------------------
def maak_model(neuronen=NEURONEN, learning_rate=LEARNING_RATE, dropout=DROPOUT):
    tf.keras.utils.set_random_seed(42)  # elke run dezelfde startwaarden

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
    grens = val_loss[beste] * 1.05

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

    if train_acc - val_acc > 0.03:
        return "overfitting"   # train is veel beter dan validation
    if val_loss[-1] > min(val_loss) * 1.25:
        return "overfitting"   # val loss is weer flink gestegen
    if val_acc < 0.97:
        return "underfitting"  # model is nog niet goed genoeg
    return "goed"


# ---------------------------------------------------------------------------
# Experiment 1: epochs (hoofdmodel)
# ---------------------------------------------------------------------------
print(f"Hoofdmodel trainen ({EPOCHS_HOOFDMODEL} epochs)...")
model = maak_model()

history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "test_accuracy": []}
beste_loss = 999
beste_gewichten = None

# We trainen steeds 1 epoch, zodat we na elke epoch ook de test set kunnen meten
for epoch in range(EPOCHS_HOOFDMODEL):
    h = model.fit(x_train, y_train, epochs=1, batch_size=BATCH_SIZE,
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
experimenten = {
    "train_size":    [500, 2000, 10000, 54000],
    "neuronen":      [4, 16, 64, 256],
    "learning_rate": [0.0001, 0.001, 0.01, 0.05],
    "dropout":       [0.0, 0.2, 0.5],
}

resultaten_experimenten = {}
for parameter in experimenten:
    runs = []
    for waarde in experimenten[parameter]:
        print(f"{parameter} = {waarde} ...")

        # Begin met de standaard instellingen en verander er één
        train_size = 54000
        neuronen = NEURONEN
        learning_rate = LEARNING_RATE
        dropout = DROPOUT
        if parameter == "train_size":
            train_size = waarde
        if parameter == "neuronen":
            neuronen = waarde
        if parameter == "learning_rate":
            learning_rate = waarde
        if parameter == "dropout":
            dropout = waarde

        m = maak_model(neuronen, learning_rate, dropout)
        h = m.fit(x_train[:train_size], y_train[:train_size],
                  epochs=EPOCHS_EXPERIMENT, batch_size=BATCH_SIZE,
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
    "basis": {
        "train_size": 54000,
        "neuronen": NEURONEN,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
    },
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
}

with open("website/data.js", "w") as f:
    f.write("window.MNIST_DATA = " + json.dumps(resultaat) + ";\n")

print("Klaar! Open website/index.html")
