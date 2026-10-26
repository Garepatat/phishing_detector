import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

import json
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps
from tensorflow import keras

st.set_page_config(page_title="Gym Exercise Classifier", page_icon="💪")

st.title("💪 Gym Exercise Classifier")
st.write("Upload een foto van een sportschooloefening.")

foto = st.file_uploader(
    "Kies een foto",
    type=["jpg", "jpeg", "png"],
)

if foto is not None:
    st.image(foto, caption="Jouw geüploade foto")
    st.info("De foto is geladen. We voegen de oefeningherkenning later toe.")
    


st.divider()
st.header("Onze dataset")

# Zoek de map 'data' naast dit Python-bestand.
data_map = Path(__file__).resolve().parent / "data"
oefeningen = ["squat", "bench_press", "deadlift"]
toegestane_formaten = {".jpg", ".jpeg", ".png", ".webp"}

for oefening in oefeningen:
    st.subheader(oefening.replace("_", " ").title())
    oefening_map = data_map / oefening

    if not oefening_map.is_dir():
        st.error(f"Map ontbreekt: {oefening_map}")
        continue

    fotos = sorted(
        bestand
        for bestand in oefening_map.iterdir()
        if bestand.is_file()
        and bestand.suffix.lower() in toegestane_formaten
    )

    st.write(f"Aantal gevonden foto's: {len(fotos)}")
    kolommen = st.columns(4)

    for nummer, foto_pad in enumerate(fotos):
        with kolommen[nummer % 4]:
            try:
                with Image.open(foto_pad) as origineel:
                    foto = ImageOps.exif_transpose(origineel).convert("RGB")
                    st.image(foto, caption=foto_pad.name)
            except (OSError, ValueError):
                st.error(f"Kan niet openen: {foto_pad.name}")
                
st.divider()
st.header("Van foto naar getallen")

voorbeeld = st.file_uploader(
    "Upload een foto om de voorbereiding te bekijken",
    type=["jpg", "jpeg", "png"],
    key="voorbereiding",
)

if voorbeeld is not None:
    with Image.open(voorbeeld) as origineel:
        afbeelding = ImageOps.exif_transpose(origineel).convert("RGB")

    # Maak de afbeelding vierkant zonder de persoon uit te rekken.
    # Waar nodig voegen we zwarte randen toe.
    verkleind = ImageOps.pad(
        afbeelding,
        (224, 224),
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
    )

    # Zet de pixels om naar kommagetallen.
    pixels = np.array(verkleind, dtype=np.float32)

    # Schaal de waarden van 0–255 naar 0–1.
    tensor = pixels / 255.0

    links, rechts = st.columns(2)

    with links:
        st.image(afbeelding, caption="Originele foto")

    with rechts:
        st.image(verkleind, caption="Voorbereid: 224 × 224 pixels")

    st.write("Vorm van de tensor:", str(tensor.shape))
    st.write("Aantal getallen:", tensor.size)
    st.write("Laagste waarde:", float(tensor.min()))
    st.write("Hoogste waarde:", float(tensor.max()))

    st.subheader("Bekijk één pixel")
    x = st.slider("Horizontale positie", 0, 223, 112)
    y = st.slider("Verticale positie", 0, 223, 112)

    st.write("RGB vóór normalisatie:", pixels[y, x].tolist())
    st.write("RGB na normalisatie:", tensor[y, x].tolist())
    
    st.divider()
st.header("Welke oefening is dit?")

project_map = Path(__file__).resolve().parent
model_pad = project_map / "models" / "gym_model.keras"
klassen_pad = project_map / "models" / "classes.json"


@st.cache_resource
def laad_oefeningenmodel(model_bestand, klassen_bestand):
    model = keras.models.load_model(model_bestand, compile=False)

    with open(klassen_bestand, encoding="utf-8") as bestand:
        klassen = json.load(bestand)

    return model, klassen


if not model_pad.is_file() or not klassen_pad.is_file():
    st.warning(
        "Het getrainde model ontbreekt. Voer eerst train.py uit "
        "om het model en classes.json aan te maken."
    )
else:
    model, klassen = laad_oefeningenmodel(
        str(model_pad),
        str(klassen_pad),
    )

    upload = st.file_uploader(
        "Upload een foto van een squat, bench press of deadlift",
        type=["jpg", "jpeg", "png"],
        key="oefening_herkennen",
    )

    if upload is not None:
        try:
            with Image.open(upload) as origineel:
                afbeelding = ImageOps.exif_transpose(origineel).convert("RGB")

            st.image(afbeelding, caption="Jouw foto", width=350)

            # Precies dezelfde voorbereiding als in train.py.
            voorbereid = ImageOps.pad(
                afbeelding,
                (224, 224),
                method=Image.Resampling.LANCZOS,
                color=(0, 0, 0),
            )

            pixels = np.array(voorbereid, dtype=np.float32)

            # Voeg een batch-as toe: één foto wordt (1, 224, 224, 3).
            invoer = np.expand_dims(pixels, axis=0)

            # Niet delen door 255!
            # Ons opgeslagen model schaalt zelf van 0–255 naar -1–1.
            with st.spinner("De foto wordt geanalyseerd..."):
                scores = model.predict(invoer, verbose=0)[0]

            beste_index = int(np.argmax(scores))
            voorspelling = klassen[beste_index].replace("_", " ").title()

            st.success(f"Voorspelde oefening: {voorspelling}")

            st.write("**Modelscores per oefening:**")

            for index in np.argsort(scores)[::-1]:
                naam = klassen[int(index)].replace("_", " ").title()
                score = float(scores[index])
                st.write(f"{naam}: {score:.1%}")
                st.progress(max(0.0, min(1.0, score)))

            st.caption(
                "Dit model is ontwikkeld met een zeer kleine dataset. "
                "De scores zijn geen garantie dat de voorspelling klopt. "
                "Het kiest altijd uit deze drie oefeningen, ook als je "
                "een foto van iets anders uploadt."
            )

        except (OSError, ValueError) as fout:
            st.error(f"De foto kon niet worden verwerkt: {fout}")