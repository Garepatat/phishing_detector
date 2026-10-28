import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras


# ---------- Instellingen ----------

st.set_page_config(
    page_title="Gym Exercise Classifier",
    page_icon="💪",
    layout="wide",
)

PROJECT = Path(__file__).resolve().parent
MODEL_PAD = PROJECT / "models" / "gym_model.keras"
KLASSEN_PAD = PROJECT / "models" / "classes.json"
DATA_MAP = PROJECT / "data"

OEFENINGEN = ["squat", "bench_press", "deadlift"]
FORMATEN = {".jpg", ".jpeg", ".png", ".webp"}

NAMEN = {
    "squat": "Squat",
    "bench_press": "Bench press",
    "deadlift": "Deadlift",
}


# ---------- Functies ----------

def bereid_foto_voor(afbeelding):
    """Gebruik dezelfde voorbereiding als in train.py."""
    voorbereid = ImageOps.pad(
        afbeelding,
        (224, 224),
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
    )

    # Bewaar waarden tussen 0 en 255.
    # Het opgeslagen model schaalt zelf naar -1 tot 1.
    pixels = np.array(voorbereid, dtype=np.float32)

    return voorbereid, pixels


@st.cache_resource
def laad_model(
    model_bestand,
    klassen_bestand,
    model_versie,
    klassen_versie,
):
    # De versies maken deel uit van de cachesleutel.
    # Een gewijzigd bestand zorgt daardoor voor opnieuw laden.
    model = keras.models.load_model(
        model_bestand,
        compile=False,
    )

    with open(klassen_bestand, encoding="utf-8") as bestand:
        klassen = json.load(bestand)

    if (
        not isinstance(klassen, list)
        or len(klassen) != 3
        or any(not isinstance(klasse, str) for klasse in klassen)
        or set(klassen) != set(OEFENINGEN)
    ):
        raise ValueError(
            "classes.json moet de drie unieke klassen bevatten: "
            "squat, bench_press en deadlift."
        )

    if model.output_shape[-1] != len(klassen):
        raise ValueError(
            "Het aantal modeluitgangen komt niet overeen "
            "met het aantal klassen in classes.json."
        )

    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError(
            "Het model verwacht niet de invoervorm (224, 224, 3)."
        )

    return model, klassen


# ---------- Titel en upload ----------

st.title("💪 Gym Exercise Classifier")
st.write(
    "Upload een foto van een squat, bench press of deadlift. "
    "Bekijk de voorspelling en ontdek hoe de foto wordt voorbereid."
)

upload = st.file_uploader(
    "Kies een foto",
    type=["jpg", "jpeg", "png", "webp"],
    key="foto_upload",
)

afbeelding = None
voorbereid = None
pixels = None

if upload is not None:
    try:
        upload.seek(0)

        with Image.open(upload) as origineel:
            afbeelding = ImageOps.exif_transpose(origineel).convert("RGB")

        voorbereid, pixels = bereid_foto_voor(afbeelding)

    except (OSError, ValueError) as fout:
        st.error(f"De afbeelding kon niet worden geopend: {fout}")
        afbeelding = None


herkennen_tab, uitleg_tab, dataset_tab = st.tabs(
    ["🏋️ Oefening herkennen", "🔎 Van foto naar getallen", "📁 Dataset"]
)


# ---------- Oefening herkennen ----------

with herkennen_tab:
    st.header("Welke oefening is dit?")

    if afbeelding is None:
        st.info("Upload bovenaan een foto om te beginnen.")

    else:
        links, rechts = st.columns(2)

        with links:
            st.image(
                afbeelding,
                caption="Jouw geüploade foto",
                width=400,
            )

        with rechts:
            if not MODEL_PAD.is_file() or not KLASSEN_PAD.is_file():
                st.warning(
                    "Het model of classes.json ontbreekt. "
                    "Voer eerst train.py uit."
                )

            else:
                # Kan ook gebruikt worden na opnieuw trainen.
                if st.button("Model opnieuw laden"):
                    laad_model.clear()

                try:
                    model, klassen = laad_model(
                        str(MODEL_PAD),
                        str(KLASSEN_PAD),
                        MODEL_PAD.stat().st_mtime_ns,
                        KLASSEN_PAD.stat().st_mtime_ns,
                    )

                    # Van één foto naar een batch met één foto:
                    # (224, 224, 3) -> (1, 224, 224, 3).
                    invoer = np.expand_dims(pixels, axis=0)

                    # Niet delen door 255.
                    # De Rescaling-laag zit al in ons getrainde model.
                    with st.spinner("De foto wordt geanalyseerd..."):
                        scores = np.asarray(
                            model.predict(invoer, verbose=0)[0]
                        )

                    if (
                        scores.shape != (len(klassen),)
                        or not np.all(np.isfinite(scores))
                    ):
                        raise ValueError(
                            "Het model geeft ongeldige scores terug."
                        )

                    beste_index = int(np.argmax(scores))
                    voorspelling = NAMEN[klassen[beste_index]]

                    st.subheader(f"Voorspelling: {voorspelling}")
                    st.write("**Modelscores per oefening:**")

                    for index in np.argsort(scores)[::-1]:
                        index = int(index)
                        naam = NAMEN[klassen[index]]
                        score = float(scores[index])

                        st.write(f"{naam}: **{score:.1%}**")
                        st.progress(float(np.clip(score, 0.0, 1.0)))

                    st.caption(
                        "Een modelscore is geen garantie dat het antwoord "
                        "klopt. Het model kiest altijd uit deze drie klassen, "
                        "ook bij een foto van iets anders."
                    )

                except Exception as fout:
                    st.error(
                        "Het laden van het model of het voorspellen is mislukt."
                    )
                    with st.expander("Bekijk de foutmelding"):
                        st.code(f"{type(fout).__name__}: {fout}")

        st.warning(
            "Dit is een leerprototype met een zeer kleine dataset. "
            "Verkeerde voorspellingen zijn mogelijk."
        )


# ---------- Uitleg over pixels ----------

with uitleg_tab:
    st.header("Van foto naar getallen")

    if afbeelding is None:
        st.info("Upload bovenaan een foto om de pixelwaarden te bekijken.")

    else:
        links, rechts = st.columns(2)

        with links:
            st.image(
                afbeelding,
                caption="Originele foto",
                width=350,
            )

        with rechts:
            st.image(
                voorbereid,
                caption="Voorbereid: 224 × 224 pixels",
                width=350,
            )

        # Deze arrays zijn alleen voor de demonstratie.
        # Ze worden niet als invoer aan model.predict gegeven.
        tensor_01 = pixels / 255.0
        tensor_model = pixels / 127.5 - 1.0

        st.write("**Vorm van de tensor:**", str(pixels.shape))
        st.write("**Aantal getallen:**", int(pixels.size))

        st.write(
            "De tensor bevat 224 rijen, 224 kolommen en 3 kleurkanalen: "
            "rood, groen en blauw."
        )

        st.subheader("Bekijk één pixel")

        x = st.slider(
            "Horizontale positie: links naar rechts",
            min_value=0,
            max_value=223,
            value=112,
        )

        y = st.slider(
            "Verticale positie: boven naar beneden",
            min_value=0,
            max_value=223,
            value=112,
        )

        st.table({
            "Kleurkanaal": ["Rood", "Groen", "Blauw"],
            "Origineel: 0–255": pixels[y, x].astype(int).tolist(),
            "Demonstratie: 0–1": np.round(
                tensor_01[y, x], 3
            ).tolist(),
            "MobileNetV2: -1–1": np.round(
                tensor_model[y, x], 3
            ).tolist(),
        })

        st.caption(
            "De schuifjes veranderen de foto niet. "
            "Ze bepalen alleen welke pixel je bekijkt."
        )

        st.info(
            "In de herkenning krijgt het opgeslagen model waarden "
            "tussen 0 en 255. De ingebouwde Rescaling-laag zet deze "
            "automatisch om naar -1 tot 1."
        )


# ---------- Dataset bekijken ----------

with dataset_tab:
    st.header("Onze verzamelde foto's")

    st.caption(
        "Dit overzicht leest de oorspronkelijke foto's uit 'data'. "
        "Het trainingsscript gebruikt de aparte map 'dataset'."
    )

    for oefening in OEFENINGEN:
        st.subheader(NAMEN[oefening])
        oefening_map = DATA_MAP / oefening

        if not oefening_map.is_dir():
            st.warning(f"Map ontbreekt: {oefening_map}")
            continue

        bestanden = sorted(
            pad
            for pad in oefening_map.iterdir()
            if pad.is_file() and pad.suffix.lower() in FORMATEN
        )

        st.write(f"Aantal foto's: {len(bestanden)}")

        if not bestanden:
            st.info("Deze map bevat geen ondersteunde afbeeldingen.")
            continue

        kolommen = st.columns(4)

        for nummer, foto_pad in enumerate(bestanden):
            with kolommen[nummer % 4]:
                try:
                    with Image.open(foto_pad) as origineel:
                        dataset_foto = ImageOps.exif_transpose(
                            origineel
                        ).convert("RGB")

                    st.image(dataset_foto, caption=foto_pad.name)

                except (OSError, ValueError):
                    st.error(f"Kan niet openen: {foto_pad.name}")