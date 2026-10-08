# Learning group logbook: Phishing URL detector (Sprint 1 & 2)

This logbook documents the technical obstacles, unexpected bugs, root-cause investigations, and solutions encountered during the design, training, and deployment of the deep learning phishing detector.

---

## Log Entry 1 — 08/10/2026: Windows File Encoding & Streamlit Loading Failure

### 1. Symptom & Error
When launching the Streamlit interface with `streamlit run docs/Andy/src/app.py`, the application crashed immediately during model deserialization with:
```text
UnicodeDecodeError: 'charmap' codec can't decode byte 0x81 in position 110662: character maps to <undefined>
```

### 2. Root Cause Analysis
* **Windows Locale Default**: On Windows, Python's default file encoding for `open()` is `cp1252` (`charmap`), not `utf-8`.
* **Keras 3 Asset Loading**: Inside Keras's `StringLookup.load_assets`, the layer opens the saved `vocabulary.txt` using `open(vocabulary_filepath, "r")` without passing `encoding="utf-8"`.
* When the vocabulary file contained non-ASCII characters from raw URL data, Python's `cp1252` codec failed on byte `0x81`.

### 3. Solution & Verification
In [`app.py`], patched `StringLookup.load_assets` inside the cached model loader to open `vocabulary.txt` explicitly with `encoding="utf-8"`.

---

## Log Entry 2 — 08/10/2026: Vocabulary Duplication & Python `splitlines()` Bug

### 1. Symptom & Error
After forcing `encoding="utf-8"` during model load, Keras threw another error:
```text
ValueError: A total of 2 objects could not be loaded. Example error message for object <TextVectorization name=text_vectorization, built=True>:
The passed vocabulary has at least one repeated term. Please uniquify your dataset. 
The repeated terms are: [np.str_('n'), np.str_(''), np.str_('\x87')]
```

### 2. Root Cause Analysis
* **Unicode Line Break Standards**: Python's `str.splitlines()` method splits not only on standard line feeds (`\n` and `\r\n`), but on **all Unicode boundary characters**, including C1 control characters such as `\x85` (Next Line / NEL), `\x1c` (File Separator), `\x1d` (Group Separator), and `\x1e` (Record Separator).
* **Corrupted Raw Data**: The raw dataset (`malicious_phish.csv`) contained ~100 corrupted URLs containing binary/control bytes. When adapted, these control characters entered the vocabulary.
* When Keras loaded `vocabulary.txt` using `f.read().splitlines()`, entries containing `\x85` or `\x1c` were split mid-token into multiple lines, producing duplicate fragments like `'n'`, `''`, and `'\x87'`. Keras validates that all vocabulary entries are unique, causing the load to fail.

### 3. Solution & Verification
1. **Explicit Line Parsing**: In [`app.py`], updated the vocabulary loader to split strictly on standard file line breaks (`\r\n` or `\n`) rather than Python's Unicode-wide `splitlines()`.
2. **Dataset Sanitization**: In [`data_pipeline.py`] and [`train.py`], filtered out corrupted URLs containing control characters:
   ```python
   df = df[~df[TEXT_COL].astype(str).str.contains(r'[\x00-\x1f\x7f-\x9f]', regex=True)]
   ```

---

## Log Entry 3 — 08/10/2026: Model Bias Collapse (`0.1802` on Every URL)

### 1. Symptom & Error
In the Streamlit application, entering any URL (`https://google.com`, `http://login.paypal.com`, etc.) consistently output the exact same probability:
```text
Raw Model Probability Score: 0.1802
```

### 2. Root Cause Analysis
* **Default Tokenization Flaw**: `layers.TextVectorization` defaults to `standardize="lower_and_strip_punctuation"` and `split="whitespace"`.
* Because URLs contain no whitespace, stripping all punctuation (`:`, `/`, `.`, `-`, `_`, `?`, `=`, `&`) compressed every URL into a single unbroken string (e.g. `https://google.com` $\to$ `"httpsgooglecom"`).
* When testing unseen URLs, the inputs never matched the whole-string tokens seen during training.
* Consequently, every input token mapped to Out-of-Vocabulary (`[UNK]`).
* Given an all-zero multi-hot feature vector, the neural network evaluated only its baseline final output layer bias:
  $$\hat{y} = \sigma(\text{bias}) = \sigma(-1.514) \approx 0.1802$$

### 3. Solution & Verification
* Recognized that URLs must be broken down by delimiter characters (slashes, periods, query keys, parameters) to build a vocabulary of domain names and lexical tokens.

---

## Log Entry 4 — 08/10/2026: Execution Order Trap & Flat Probability Shift (`0.4993`)

### 1. Symptom & Error
Created a custom tokenizer `custom_url_split` to split on `[:\/\.\-\_\?\=\&]` and added `class_weight`. However, upon retraining:
1. Every URL now output **`0.4993`** on every link.
2. Saving the model threw `UnicodeEncodeError: 'charmap' codec can't encode character '\x8c'` in `model.save()`.

### 2. Root Cause Analysis
* **Keras Execution Pipeline Order**: Inside `layers.TextVectorization`, the processing order is:
  $$\text{Input String} \longrightarrow \mathbf{standardize()} \longrightarrow \mathbf{split()}$$
* Because `standardize` was omitted, Keras applied default `lower_and_strip_punctuation` **before** calling `custom_url_split`.
* By the time `custom_url_split` ran, all punctuation was already gone! It received `"httpsgooglecom"` with no delimiters left to split on.
* Tokens remained unbroken URLs, so test inputs still produced all-zero vectors.
* With `class_weight` balancing the training loss, the baseline bias shifted from `-1.514` to $\approx 0.00$, yielding $\sigma(0.0047) = \mathbf{0.4993}$.
* **Save Failure**: Keras's `StringLookup.save_assets` opened `vocabulary.txt` in `cp1252` write mode on Windows. Setting `os.environ["PYTHONUTF8"] = "1"` in Python code had no effect because Python only checks this environment variable during interpreter startup.

### 3. Solution & Verification
1. **Custom Standardization**: In [`train.py`], moved preprocessing from `split` to `standardize` (`custom_url_standardize`), converting all delimiters to spaces *before* whitespace splitting:
   ```python
   @keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")
   def custom_url_standardize(input_data):
       lowercase = tf.strings.lower(input_data)
       return tf.strings.regex_replace(lowercase, r"[^a-z0-9]", " ")
   ```
2. **Keras Serialization Decorator**: Decorated the function with `@keras.saving.register_keras_serializable` in both [`train.py`] and [`app.py`] to enable model saving and loading.
3. **Save Asset Patch**: Patched `StringLookup.save_assets` in `train.py` to write `vocabulary.txt` with `encoding="utf-8"`.

---

## Log Entry 5 — 08/10/2026: Shortcut Learning (Protocol Bias) & `1.0000` Probability

### 1. Symptom & Observation
After training with `custom_url_standardize`:
1. Training stopped at **epoch 5/10** with `EarlyStopping`.
2. In the Streamlit app, almost every real-world URL tested (`https://google.com`, `https://youtube.com`, etc.) output **`1.0000` (Malicious)**.

### 2. Root Cause Analysis
* **Early Stopping**: Normal and desired ML behavior. Validation loss reached its minimum at epoch 3. With `patience=2`, epochs 4 and 5 showed no improvement, so training halted early and restored the best checkpoint from epoch 3.
* **Shortcut Learning (Spurious Correlation)**:
  Statistical analysis of the raw training dataset revealed a major data-collection artifact:
  * **Benign partition**: Only **8.2%** had `http`, and only **3.2%** had `www` (most were scraped as bare domains like `youtube.com/watch...`).
  * **Phishing partition**: **26.4%** had `http`, and **32.7%** had `www` (10x higher).
  * Because `class_weight` penalized false negatives by 2.77x, the network learned a shortcut:
    $$\text{Token } "http" \longrightarrow \hat{y} = 1.0000, \quad \text{Token } "https" \longrightarrow \hat{y} = 1.0000, \quad \text{Token } "www" \longrightarrow \hat{y} = 0.9996$$
  * When a user typed `https://google.com`, the `https` token alone forced the output to `1.0000`. In contrast, testing bare domains without protocol (`youtube.com/watch?v=123`) produced **`0.0001` (Safe)**.

### 3. Solution & Verification
Protocol schemes and `www` are web boilerplate, not valid indicators of malicious intent. Updated `custom_url_standardize` in both [`train.py`] and [`app.py`] to strip protocol prefixes and boilerplate stopwords:

```python
@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")
def custom_url_standardize(input_data):
    lowercase = tf.strings.lower(input_data)
    # Strip protocol schemes (http://, https://) and leading www.
    cleaned = tf.strings.regex_replace(lowercase, r"^https?:\/\/", "")
    cleaned = tf.strings.regex_replace(cleaned, r"^www\.", "")
    # Convert all delimiters / punctuation to spaces
    cleaned = tf.strings.regex_replace(cleaned, r"[^a-z0-9]", " ")
    # Remove standalone protocol and boilerplate stopwords
    cleaned = tf.strings.regex_replace(cleaned, r"\b(http|https|www)\b", " ")
    return cleaned
```

### 4. Outcome
* Stripping protocol prefixes places benign and phishing URLs on an identical footing.
* The model evaluates true domain names, subdomains, and suspicious path tokens (`login`, `verify`, `account`, `bank`, `xyz`).
* The system produces distinct, calibrated risk probabilities across safe and malicious inputs.

---

## Summary of Key Lessons Learned

| Topic | Key Takeaway |
| :--- | :--- |
| **Keras 3 on Windows** | Keras does not specify `encoding="utf-8"` in `save_assets`/`load_assets`. Always enforce explicit UTF-8 I/O when dealing with non-ASCII vocabularies on Windows. |
| **Unicode Line Delimiters** | Python's `str.splitlines()` breaks on Unicode C1 control characters (`\x85`). Use explicit CRLF/LF splitting when reading structured text files. |
| **Preprocessing Order** | In Keras `TextVectorization`, `standardize()` runs before `split()`. Replace delimiters in `standardize()` to preserve token structure. |
| **Custom Layer Serialization** | Custom Keras functions must be decorated with `@keras.saving.register_keras_serializable` and registered in both training and inference scripts. |
| **Responsible AI & Data Bias** | Beware of dataset collection artifacts (like protocol presence). Disproportionate superficial features lead to shortcut learning that fails in real-world deployment. |
