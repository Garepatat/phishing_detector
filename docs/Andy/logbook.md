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

## Log Entry 6 — 21/10/2026: High False-Positive Scores on Safe Root Domains (`amazon.com` $\to 0.9026$)

### 1. Symptom & Observation
When testing well-known safe root domains in the Streamlit app, the model output unexpectedly high malicious probabilities:
* `https://www.amazon.com` $\to$ **`0.9026` (Blocked)**, whereas a deep product link `https://www.amazon.com/dp/B08N5WRWNW` scored **`0.0038` (Safe)**.
* Similarly, bare root domains `google.com` (`0.9483`), `paypal.com` (`0.8181`), and `apple.com` (`0.9886`) were flagged as malicious.

### 2. Root Cause Analysis
1. **Unordered Bag-of-Words (`multi_hot`) Erased URL Hierarchy**:
   Replacing all punctuation (`[^a-z0-9]`) with spaces treated dots (`.`), hyphens (`-`), and slashes (`/`) identically:
   * Legitimate root domain: `https://www.amazon.com` $\to$ `['amazon', 'com']`
   * Hyphenated phishing domain: `http://amazon-prirne.com` (`prirne` is `[UNK]`) $\to$ `['amazon', 'com', '[UNK]']`
   * Phishing subfolder: `http://c3scripts.com/amazon/` (`c3scripts` is `[UNK]`) $\to$ `['amazon', 'com', '[UNK]']`
2. **Dataset Length Bias (Deep Links vs. Homepages)**:
   In `train.csv`, out of 3,742 benign Amazon URLs, **only 1** was the bare homepage `amazon.com/` (2 tokens); 99% were long product URLs (`8–9+ tokens`) containing `/dp/` or `/gp/`. Conversely, 2–4 token URLs containing `"amazon"` in the dataset were **70% malicious** (`amazon-prirne.com`, `amazon.de.newssend0.com`).
3. **High Baseline Prior (`0.9285`) from Class Weighting + Short-URL Skew**:
   Because 8+ token URLs in `malicious_phish.csv` were >90% benign while 2–4 token URLs were ~32% malicious—and `class_weight` weighted malicious samples **$4.55\times$** heavier ($w_1 = 2.77$ vs. $w_0 = 0.61$)—the network set its 0-token baseline bias to **`0.9285` (Malicious)** and relied on multiple benign path tokens (`dp`, `gp`, `watch`, `wiki`) to pull the score down toward `0.00`.

### 3. Solution & Verification
* Augmented `train_df` (strictly after `train_test_split` to preserve `val.csv` and `test.csv` isolation) with bare hostnames extracted from benign training URLs so short 2-token benign domains are properly represented.
* Updated `custom_url_standardize` to extract structural host indicators before stripping punctuation.

---

## Log Entry 7 — 21/10/2026: Raw Dataset Tail-Block Label Inversion & International Domain Poisoning (`amazon.nl`, `github.com`)

### 1. Symptom & Observation
Even after adding initial `host_<domain>_<tld>` tokens, testing specific real-world URLs still produced high malicious probabilities:
* `https://github.com/addyosmani/agent-skills/blob/main/docs/adoption-guide.md` $\to$ **`0.9314`**
* `https://www.amazon.nl/ref=nav_logo` $\to$ **`0.8469`**
* `https://www.amazon.nl` $\to$ **`0.9500`**

### 2. Root Cause Analysis
1. **Discovery of Inverted Labels in the Final 96,005 Rows of `malicious_phish.csv`**:
   Block-level auditing of `malicious_phish.csv` uncovered a major ground-truth corruption in the raw Kaggle dataset:
   * **Rows `555,186–603,181` (47,996 rows):** Phishing URLs from the ISCX-URL-2016 corpus (`cephtex.com/Paypal/Processing.htm`, `nobell.it/.../login.SkyPe.com/...`) were mislabeled as **`benign`**.
   * **Rows `603,182–651,190` (48,009 rows):** Legitimate DMOZ Open Directory URLs (`www.sec.gov/edgar.shtml`, `github.com/nvie/gitflow`, `github.com/SublimeText`, `rogerdudler.github.com/git-guide/`, `tools.ietf.org/html/rfc2409`, university `.edu` pages) were mislabeled as **`phishing`**!
   * Because **30 out of 32 `github.com` URLs** and hundreds of documentation paths (`docs`, `guide`, `main`, `skills`, `agent`) resided in rows `603,182–651,190`, the raw dataset explicitly taught the model that `github.com` documentation links were 90%+ phishing.
2. **Defacement Partition Poisoned `.nl` Domains**:
   In `malicious_phish.csv`, **6,000 out of 7,270 `.nl` URLs (92%)** belong to the `defacement` class (legitimate Dutch websites that had a page defaced). Mapping `"defacement": 1` caused the `.nl` TLD token alone to score **`0.9128`**.
3. **TLD-Coupled Host Token Tug-of-War & Underscore Splitting**:
   * Emitting both `host_amazon_com` and `amazon` caused the model to assign a **`+0.9773` malicious weight** to bare `amazon` (which appeared in `amazon-prirne.com`) and a large negative weight to `host_amazon_com`. When testing `amazon.nl`, `host_amazon_nl` was Out-of-Vocabulary (`[UNK]`), leaving the `+0.9773` weight on `amazon` unopposed.
   * Preserving `_` before splitting kept `nav_logo` as a single OOV token instead of splitting it into `nav` and `logo`.

### 3. Solution & Verification
1. **Repaired Inverted Tail Blocks in [`data_pipeline.py`]**:
   Reassigned rows `555,186–603,181` to `"phishing"` and rows `603,182–651,190` to `"benign"`, and excluded `"defacement"` from `label_mapping`. After this repair, the empirical malicious rate of `github` dropped from `89.5%` to `10.5%`, `guide` dropped to `1.4%`, and `skills` dropped to `0.0%`.
2. **TLD-Independent `host_<domain>` Tokenization in [`train.py`] and [`app.py`]**:
   * Replaced `_` with spaces **before** injecting synthetic tokens so `nav_logo` splits into `nav logo`.
   * Replaced clean registered hostnames with TLD-independent `host_<domain>` and `tld_<tld>` tokens (`https://www.amazon.nl/ref=nav_logo` $\to$ `host_amazon tld_nl ref nav logo`) without emitting bare `amazon`. Now `amazon.com`, `amazon.nl`, `amazon.de`, and `amazon.co.uk` all share `host_amazon`, while bare `amazon` only occurs in spoofed paths or hyphenated domains (`feat_hyphen_host amazon prirne com`).
   * Used unweighted loss (`class_weight = {0: 1.0, 1: 1.0}`) and sampled bare hosts across both common and rare (`[UNK]`) benign domains so unseen tokens remain calibrated.

---

## Log Entry 8 — 21/10/2026: Holdout Evaluation & Two-Tier Behavioral Testing (`evaluate.py`)

### 1. Symptom & Need
Manual spot-checking of individual links in Streamlit was too slow to catch regressions across both statistical metrics and real-world edge cases, and running a standalone evaluation script without registering `custom_url_standardize` fails during `tf.keras.models.load_model()`.

### 2. Solution & Implementation
Created [`evaluate.py`] in `docs/Andy/src/` with:
1. Registered `@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")` and the UTF-8 `StringLookup.load_assets` patch for standalone model loading.
2. **Part 1 — Holdout Evaluation ($\tau = 0.50$)**: Computes ROC-AUC, per-class Precision/Recall/F1 (`classification_report`), and the Confusion Matrix ($TN, FP, FN, TP$) over the isolated holdout set (`test.csv`).
3. **Part 2 — Threshold Trade-Off Sweep ($\tau \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$)**: Quantifies how Precision, Recall, F1, False Positives, and Missed Phishing Attacks vary across decision thresholds.
4. **Part 3 — Golden Test Suite**: Automated pass/fail check on 12 real-world safe links (`amazon.com`, `amazon.nl`, `amazon.nl/ref=nav_logo`, `github.com/.../adoption-guide.md`, `wikipedia.org`, `youtube.com`) and brand-spoofing phishing links (`amazon-prirne.com`, `amazon.de.newssend0.com`, `paypal.com-confirm-account-login.tk`, `appleid.apple.co.uk.verify8.srv-woa1.com`).

---

## Log Entry 9 — 22/10/2026: Peer Feedback Integration & Role-Based UI Mode Switcher (`app.py`)

### 1. Feedback & Problem Statement
During peer review, my group noted that the purpose of the **Decision threshold** slider (`0.10`–`0.90`) was not immediately obvious to everyday users who only want to know whether a link is safe or malicious, and suggested making the threshold slider an optional view for security specialists and users.

### 2. Analysis & Alignment with Exploration Plan
* In [`Exploration_plan.md`], the artefact targets two distinct audiences: **Everyday users** (who need a clear, trustworthy safety verdict without mathematical tuning) and **IT Security Operations (SecOps) / System Administrators** (who calibrate decision thresholds to trade off Recall vs. Precision across organizational policies).
* Presenting SecOps controls by default to general users added unnecessary cognitive load and obscured why threshold tuning is a specialized administrative control.

### 3. Solution & Implementation
Updated [`app.py`] to include a top-level **Interface Mode Switcher** (`st.radio`):
1. **`👤 Normal User` Mode (Default)**:
   * Hides the threshold slider and automatically applies the standard balanced cutoff ($\tau = 0.50$).
   * Displays a clean percentage risk score (`Malicious risk score`), confidence bar, and plain-language safety guidance.
2. **`🛡️ Security Specialist (SecOps)` Mode**:
   * Reveals the **Operational security settings** section with explicit context on how SecOps teams use threshold tuning for firewall and email gateway policies.
   * Exposes the interactive **Decision threshold** slider ($\tau \in [0.10, 0.90]$), operational regime callouts (`High Recall`, `Balanced`, `High Precision`), and raw probability vs. active cutoff metrics.

---

## Summary of Key Lessons Learned

| Topic | Key Takeaway |
| :--- | :--- |
| **Keras 3 on Windows** | Keras does not specify `encoding="utf-8"` in `save_assets`/`load_assets`. Always enforce explicit UTF-8 I/O when dealing with non-ASCII vocabularies on Windows. |
| **Unicode Line Delimiters** | Python's `str.splitlines()` breaks on Unicode C1 control characters (`\x85`). Use explicit CRLF/LF splitting when reading structured text files. |
| **Preprocessing Order** | In Keras `TextVectorization`, `standardize()` runs before `split()`. Replace delimiters in `standardize()` to preserve token structure. |
| **Custom Layer Serialization** | Custom Keras functions must be decorated with `@keras.saving.register_keras_serializable` and registered in training, inference, and evaluation scripts. |
| **Responsible AI & Data Bias** | Beware of dataset collection artifacts (like protocol presence or URL length). Disproportionate superficial features lead to shortcut learning that fails in real-world deployment. |
| **Benchmark Label Auditing** | Public benchmark datasets can contain severe label corruption (nearly 96,000 inverted rows in `malicious_phish.csv`). Always inspect contiguous label blocks and sample edge cases. |
| **Structural Feature Disentanglement** | Flat bag-of-words conflates host domains with paths and hyphenated spoofs. Extracting TLD-independent `host_<domain>` tokens cleanly separates legitimate brands from spoofs across international TLDs. |
| **Two-Tier Evaluation** | Combine statistical holdout evaluation (`test.csv` ROC-AUC & threshold sweeps) with a deterministic behavioral "Golden Test Suite" to verify Out-of-Distribution reliability. |
| **Progressive Disclosure in AI UX** | Tailor AI explainability and control to the user's role: provide simple, actionable verdicts for everyday users while unlocking threshold calibration for security specialists. |
