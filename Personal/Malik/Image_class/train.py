from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers


# ---------- Instellingen ----------

keras.utils.set_random_seed(42)

PROJECT = Path(__file__).resolve().parent
KLASSEN = ["squat", "bench_press", "deadlift"]
FORMATEN = {".jpg", ".jpeg", ".png", ".webp"}

EPOCHS = 100
BATCH_SIZE = 5

uitvoer_map = PROJECT / "models"
uitvoer_map.mkdir(exist_ok=True)


# ---------- Foto's laden ----------

def laad_fotos(onderdeel):
    fotos = []
    labels = []

    for label, oefening in enumerate(KLASSEN):
        map_pad = PROJECT / "dataset" / onderdeel / oefening

        if not map_pad.is_dir():
            raise ValueError(f"Map ontbreekt: {map_pad}")

        bestanden = sorted(
            pad
            for pad in map_pad.iterdir()
            if pad.is_file() and pad.suffix.lower() in FORMATEN
        )

        if not bestanden:
            raise ValueError(f"Geen foto's gevonden in: {map_pad}")

        print(f"{onderdeel} / {oefening}: {len(bestanden)} foto's")

        for pad in bestanden:
            try:
                with Image.open(pad) as origineel:
                    foto = ImageOps.exif_transpose(origineel).convert("RGB")

                    foto = ImageOps.pad(
                        foto,
                        (224, 224),
                        method=Image.Resampling.LANCZOS,
                        color=(0, 0, 0),
                    )

                    # Waarden blijven tussen 0 en 255.
                    # De schaling gebeurt straks binnen het model.
                    pixels = np.array(foto, dtype=np.float32)

                fotos.append(pixels)
                labels.append(label)

            except (OSError, ValueError) as fout:
                raise ValueError(
                    f"Kan afbeelding niet verwerken: {pad}"
                ) from fout

    return (
        np.stack(fotos),
        np.array(labels, dtype=np.int32),
    )


# De testset blijft apart voor de uiteindelijke beoordeling.
x_train, y_train = laad_fotos("train")
x_val, y_val = laad_fotos("validation")

print(f"\nTotaal trainingsfoto's: {len(x_train)}")
print(f"Totaal validatiefoto's: {len(x_val)}")


# ---------- Model bouwen ----------

# De eerste uitvoering downloadt de vooraf getrainde gewichten.
basis = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)

# Alleen onze nieuwe uitvoerlaag wordt getraind.
basis.trainable = False

invoer = keras.Input(shape=(224, 224, 3))

# MobileNetV2 verwacht waarden tussen -1 en 1.
x = layers.Rescaling(
    scale=1 / 127.5,
    offset=-1,
)(invoer)

x = basis(x, training=False)
x = layers.GlobalAveragePooling2D()(x)

# De uitvoervolgorde komt overeen met KLASSEN.
uitvoer = layers.Dense(
    len(KLASSEN),
    activation="softmax",
)(x)

model = keras.Model(
    inputs=invoer,
    outputs=uitvoer,
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()


# ---------- Beste model bewaren ----------

checkpoint = keras.callbacks.ModelCheckpoint(
    filepath=str(uitvoer_map / "gym_model.keras"),
    monitor="val_loss",
    mode="min",
    save_best_only=True,
    verbose=1,
)


# ---------- Trainen ----------

geschiedenis = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=[checkpoint],
)


# ---------- Labels en resultaten opslaan ----------

(uitvoer_map / "classes.json").write_text(
    json.dumps(KLASSEN, indent=2),
    encoding="utf-8",
)

# Alle epochs blijven beschikbaar voor de grafieken.
(uitvoer_map / "history.json").write_text(
    json.dumps(geschiedenis.history, indent=2),
    encoding="utf-8",
)


# ---------- Samenvatting ----------

beste_index = int(np.argmin(geschiedenis.history["val_loss"]))
beste_epoch = beste_index + 1

beste_val_loss = geschiedenis.history["val_loss"][beste_index]
beste_val_accuracy = geschiedenis.history["val_accuracy"][beste_index]

print("\nTraining afgerond!")
print(f"Beste epoch op basis van validatieloss: {beste_epoch}")
print(f"Validatieloss: {beste_val_loss:.4f}")
print(f"Validatieaccuracy: {beste_val_accuracy:.1%}")
print(f"Beste model: {uitvoer_map / 'gym_model.keras'}")
print(f"Labelvolgorde: {uitvoer_map / 'classes.json'}")
print(f"Trainingsresultaten: {uitvoer_map / 'history.json'}")

# Geen model.save() hier:
# ModelCheckpoint heeft het beste model al opgeslagen.
# model.save() zou dat overschrijven met het laatste model.