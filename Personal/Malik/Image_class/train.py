from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers

# Vaste instellingen voor dit experiment.
keras.utils.set_random_seed(42)

PROJECT = Path(__file__).resolve().parent
KLASSEN = ["squat", "bench_press", "deadlift"]
FORMATEN = {".jpg", ".jpeg", ".png", ".webp"}


def laad_fotos(onderdeel):
    fotos = []
    labels = []

    for label, oefening in enumerate(KLASSEN):
        map_pad = PROJECT / "dataset" / onderdeel / oefening

        if not map_pad.is_dir():
            raise ValueError(f"Map ontbreekt: {map_pad}")

        bestanden = sorted(
            pad for pad in map_pad.iterdir()
            if pad.is_file() and pad.suffix.lower() in FORMATEN
        )

        if not bestanden:
            raise ValueError(f"Geen foto's gevonden in: {map_pad}")

        print(f"{onderdeel} / {oefening}: {len(bestanden)} foto's")

        for pad in bestanden:
            with Image.open(pad) as origineel:
                foto = ImageOps.exif_transpose(origineel).convert("RGB")
                foto = ImageOps.pad(
                    foto,
                    (224, 224),
                    method=Image.Resampling.LANCZOS,
                    color=(0, 0, 0),
                )
                fotos.append(np.array(foto, dtype=np.float32))

            labels.append(label)

    return np.stack(fotos), np.array(labels, dtype=np.int32)


# We gebruiken de testset pas bij de uiteindelijke beoordeling.
x_train, y_train = laad_fotos("train")
x_val, y_val = laad_fotos("validation")

# Download bij de eerste uitvoering de vooraf getrainde gewichten.
basis = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)

# De gewichten van het basismodel blijven vaststaan.
basis.trainable = False

invoer = keras.Input(shape=(224, 224, 3))

# MobileNetV2 verwacht waarden tussen -1 en 1.
x = layers.Rescaling(scale=1 / 127.5, offset=-1)(invoer)
x = basis(x, training=False)
x = layers.GlobalAveragePooling2D()(x)

# Eén uitvoer per oefening.
uitvoer = layers.Dense(len(KLASSEN), activation="softmax")(x)

model = keras.Model(invoer, uitvoer)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

geschiedenis = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=5,
    shuffle=True,
)

# Sla het model, de labelvolgorde en de trainingsresultaten op.
uitvoer_map = PROJECT / "models"
uitvoer_map.mkdir(exist_ok=True)

model.save(uitvoer_map / "gym_model.keras")

(uitvoer_map / "classes.json").write_text(
    json.dumps(KLASSEN, indent=2),
    encoding="utf-8",
)

(uitvoer_map / "history.json").write_text(
    json.dumps(geschiedenis.history, indent=2),
    encoding="utf-8",
)

print("Klaar! Het model en de resultaten staan in de map 'models'.")