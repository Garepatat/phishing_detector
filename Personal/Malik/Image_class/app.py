import streamlit as st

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