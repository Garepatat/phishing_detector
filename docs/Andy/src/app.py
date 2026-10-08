import os
import sys
import builtins
from pathlib import Path
import streamlit as st
import tensorflow as tf

# 1. Page Configuration
st.set_page_config(
    page_title="Malicious URL Detector",
    page_icon="🛡️",
    layout="centered"
)

# 2. Dynamic Model Loading with Caching & Safe Vocabulary Loader
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "phishing_dense_model.keras"

# Custom URL preprocessors registered for Keras model deserialization
import keras
@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_split")
def custom_url_split(input_data):
    lowercase = tf.strings.lower(input_data)
    cleaned = tf.strings.regex_replace(lowercase, r"[:\/\.\-\_\?\=\&]", " ")
    return tf.strings.split(cleaned)

@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")
def custom_url_standardize(input_data):
    lowercase = tf.strings.lower(input_data)
    # Strip protocol schemes (http://, https://) and leading www.
    cleaned = tf.strings.regex_replace(lowercase, r"^https?:\/\/", "")
    cleaned = tf.strings.regex_replace(cleaned, r"^www\.", "")
    # Convert all delimiters / punctuation to spaces
    cleaned = tf.strings.regex_replace(cleaned, r"[^a-z0-9]", " ")
    # Remove standalone protocol and boilerplate stopwords ('http', 'https', 'www')
    cleaned = tf.strings.regex_replace(cleaned, r"\b(http|https|www)\b", " ")
    return cleaned

@st.cache_resource
def load_trained_model(path: Path):
    """Load and cache the trained Keras model artifact safely under Windows."""
    if not path.exists():
        st.error(f"Model file not found at: {path}. Train the model first.")
        st.stop()
        
    from keras.layers import StringLookup
    original_load_assets = StringLookup.load_assets

    def safe_load_assets(self, dir_path):
        if self.input_vocabulary is not None:
            return
        vocabulary_filepath = tf.io.gfile.join(dir_path, "vocabulary.txt")
        with open(vocabulary_filepath, "r", encoding="utf-8") as f:
            content = f.read()
            # Split only on genuine line boundaries (\r\n or \n) instead of Python's
            # splitlines() which splits on Unicode C1 control chars (\x85 NEL, etc.)
            lines = content.split("\r\n") if "\r\n" in content else content.split("\n")
            while lines and lines[-1] == "":
                lines.pop()
            if tf.as_dtype(self.vocabulary_dtype) == tf.string:
                values = [str(line) for line in lines]
            else:
                values = [int(line) for line in lines]
            if self.output_mode == "tf_idf":
                idf_weights = self.idf_weights_const.numpy()
                self.set_vocabulary(values, idf_weights=idf_weights)
            else:
                self.set_vocabulary(values)

    try:
        StringLookup.load_assets = safe_load_assets
        loaded_model = tf.keras.models.load_model(str(path))
    finally:
        StringLookup.load_assets = original_load_assets

    return loaded_model

with st.spinner("Loading neural network model..."):
    model = load_trained_model(MODEL_PATH)

# 3. User Interface Layout
st.title("🛡️ Malicious URL Phishing Detector")
st.markdown(
    "Analyze incoming URLs for malicious or phishing patterns and dynamically adjust "
    "the decision boundary to balance strict security against false alarms."
)

user_url = st.text_input(
    label="URL to analyze:",
    placeholder="https://example.com/login",
    help="Enter a complete or partial URL string to test."
)

# Operational Trade-off threshold slider
st.subheader("Operational security settings")

threshold = st.slider(
    label="Decision threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Define the cutoff boundary where URLs are classified as threats."
)

# Visual status indicators explaining the trade-off
if threshold < 0.40:
    st.info(
        "**High Recall Mode (Strict Prevention):** Flags even minor anomalies."
        "Catches almost all malicious URLs, but legitimate websites may occasionally be blocked (higher false positives)."
    )
elif threshold > 0.60:
    st.info(
        "**High Precision Mode (Low False Alarms):** Blocks only high-confidence threats."
        "Minimizes false alarms for end users, but subtle phishing attempts might slip through (higher false negatives)."
    )
else:
    st.info(
        "**Balanced Mode (Default):** Standard 0.50 cutoff balancing threat detection with daily operational usability."
    )
    
check_button = st.button("Run / Check", type="primary")

# 4. Inference and reactive classification logic
if check_button:
    stripped_url = user_url.strip()
    if not stripped_url:
        st.warning("Please enter a valid URL before running inference.")
    else:
        # Wrap into a tensor batch of size 1
        input_data = tf.constant([stripped_url], dtype=tf.string)
        raw_score = float(model.predict(input_data, verbose=0)[0][0])

        st.subheader("Analysis Result")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Malicious probability", value=f"{raw_score:.4f}")
        with col2:
            st.metric(label="Active cutoff threshold", value=f"{threshold:.2f}")
        
        st.write(f"**Raw Model Probability Score:** `{raw_score:.4f}`")
        # Visual confidence progress bar
        st.progress(raw_score)

        # Reactive decision rule based on the slider threshold
        if raw_score >= threshold:
            st.error(
                f"🛑 **[ BLOCKED / PHISHING ]**\n\n"
                f"The URL risk score of `{raw_score:.4f}` meets or exceeds the `{threshold:.2f}` threshold. "
                "Access is restricted to prevent security exposure."
            )
        else:
            st.success(
                f"✅ **[ ALLOWED / SAFE ]**\n\n"
                f"The URL risk score of `{raw_score:.4f}` is below the `{threshold:.2f}` threshold. "
                "The link is classified as safe."
            )