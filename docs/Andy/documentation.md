# Technical Documentation: Phishing URL Detection (Sprint 1 & 2)

This document records **what was built and when** across Sprint 1 and Sprint 2, explaining how the code in [`docs/Andy/src/`](src/) works and why each design choice was made.

> **Looking for a detailed explanation of the Deep Learning theory and math?**  
> See [**Deep Learning Components Explained (`deep_learning_explained.md`)**](deep_learning_explained.md) for a step-by-step guide to how `TextVectorization`, multi-hot encoding, `Dense` layers, `ReLU`, `Dropout`, `Sigmoid`, `BinaryCrossentropy`, `Adam`, and decision thresholds work under the hood.  
> For debugging stories and root-cause analyses of bugs encountered along the way, see [**`logbook.md`**](logbook.md).

---

## Project File Overview

| File | Purpose |
| :--- | :--- |
| [`src/data_pipeline.py`](src/data_pipeline.py) | Cleans the raw Kaggle dataset, repairs mislabeled rows, removes corrupted characters, and creates isolated `train.csv` (70%), `val.csv` (15%), and `test.csv` (15%) splits. |
| [`src/train.py`](src/train.py) | Standardizes and tokenizes URLs, builds the Keras Dense neural network, trains it with Early Stopping, and saves the model to `models/phishing_dense_model.keras`. |
| [`src/evaluate.py`](src/evaluate.py) | Evaluates the saved model on the unseen holdout set (`test.csv`), tests multiple decision thresholds, and runs a 12-URL real-world sanity check ("Golden Test Suite"). |
| [`src/app.py`](src/app.py) | Runs the interactive Streamlit web application with both a **Normal User** view and a **Security Specialist (SecOps)** view with a live decision threshold slider. |

---

# Week 3 — Sprint 1

## 07/10: Data Pipeline, URL Preprocessing, and Initial Neural Network

### 1. Data Ingestion and Splitting (`data_pipeline.py` & `train.py`)
* **Cross-Platform File Paths**:
  * Used `pathlib.Path(__file__).resolve().parent` instead of hardcoded file paths so the scripts run reliably from any terminal folder on Windows, macOS, or Linux.
* **Cleaning Corrupted Data**:
  * Removed missing values, duplicate URLs, and rows containing unprintable binary/control characters (`[\x00-\x1f\x7f-\x9f]`) that otherwise corrupt the vocabulary file.
* **Train / Validation / Test Partitioning (70% / 15% / 15%)**:
  * Split the dataset using `train_test_split(..., stratify=df["type"])` into three strictly separated files:
    * **`train.csv` (70%)**: Used to build the word vocabulary and train the neural network weights.
    * **`val.csv` (15%)**: Used *only* during training to monitor whether the model is starting to overfit.
    * **`test.csv` (15%)**: Kept completely untouched during training to evaluate final real-world performance.
  * Stratified splitting ensures all three files keep the exact same ratio of benign (`0`) vs. malicious (`1`) URLs.
* **Fast Batch Streaming (`tf.data.Dataset`)**:
  * Fed the training and validation splits into TensorFlow using `.batch(128).prefetch(tf.data.AUTOTUNE)`. While the CPU/GPU is training the network on the current batch of 128 URLs, `prefetch` prepares the next batch in the background so training never stalls waiting for data.
* **Initial Class Weighting**:
  * Because the initial raw dataset had roughly 82% benign URLs and 18% phishing URLs, we initially passed `class_weight` into `model.fit()` so mistakes on the smaller phishing class were penalized more heavily than mistakes on benign URLs. *(This was later refined on 21/10 after repairing the dataset labels.)*

---

### 2. URL Tokenization and Removing Protocol Shortcut Bias (`train.py`)
* **Fixing Keras's Preprocessing Order**:
  * In Keras's `TextVectorization` layer, `standardize()` always runs *before* `split()`.
  * By default, Keras strips all punctuation first and splits on spaces. Because URLs do not contain spaces, default settings turned `https://google.com` into a single unbroken word (`"httpsgooglecom"`), causing every new URL at test time to be treated as an unknown word (`[UNK]`).
* **Custom URL Standardizer (`custom_url_standardize`)**:
  * Wrote a custom standardization function decorated with `@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")` so Keras can save and reload the function alongside the trained model.
  * Converted punctuation and URL delimiters (`/`, `.`, `-`, `?`, `=`, `&`) into spaces *inside* `standardize()`, allowing standard whitespace splitting to break URLs into meaningful words (domain names, subdomains, paths, and query parameters).
* **Removing Protocol Shortcut Bias (`http`, `https`, `www`)**:
  * **Problem Discovered**: In the raw dataset, almost all benign URLs were stored without a protocol (`youtube.com/watch...`, only ~8% had `http`), whereas phishing URLs were stored with full prefixes (`http://...`, ~26% had `http` and ~33% had `www`).
  * Because of this artifact, the model initially learned a "shortcut": any URL typed with `http://`, `https://`, or `www.` was automatically flagged as 100% phishing (`1.0000`).
  * **Fix**: Stripped `http://`, `https://`, and `www.` in `custom_url_standardize` before tokenizing. This forces the neural network to judge a link by its actual domain name and path words rather than whether the user copied `https://`.
* **Vocabulary Adaptation**:
  * Configured `layers.TextVectorization(max_tokens=10000, output_mode="multi_hot", standardize=custom_url_standardize, split="whitespace")` and called `vectorizer.adapt(X_train)` strictly on the training URLs so no information from the validation or test sets leaks into the vocabulary.

---

### 3. Feedforward Dense Neural Network & Training Setup (`train.py`)
* **Model Architecture**:
  * Built an end-to-end Sequential/Functional model that accepts raw URL strings directly:
    1. `Input(shape=(), dtype=tf.string)` $\rightarrow$ receives the raw URL string.
    2. `TextVectorization` $\rightarrow$ converts the URL into a binary multi-hot vector of `0`s and `1`s.
    3. `Dense(64, activation="relu")` + `Dropout(0.3)` $\rightarrow$ first hidden layer with 64 neurons; randomly disables 30% of neurons during training to prevent memorization (overfitting).
    4. `Dense(32, activation="relu")` + `Dropout(0.2)` $\rightarrow$ second hidden layer with 32 neurons; disables 20% of neurons during training.
    5. `Dense(1, activation="sigmoid")` $\rightarrow$ output layer with 1 neuron that outputs a single probability score between `0.0` (Safe) and `1.0` (Phishing).
* **Loss, Optimizer, and Early Stopping**:
  * Compiled with the `Adam` optimizer (`learning_rate=0.001`) and `BinaryCrossentropy` loss.
  * Added `EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)`. During training, validation loss reached its best point at epoch 3 and stopped improving at epochs 4 and 5, so `EarlyStopping` automatically halted training at epoch 5/10 and restored the best weights from epoch 3.
* **Windows UTF-8 Saving Workaround**:
  * On Windows, Python defaults to `cp1252` file encoding, which crashed when Keras tried to save non-ASCII characters into `vocabulary.txt`. We patched `StringLookup.save_assets` in [`train.py`](src/train.py) to explicitly write `vocabulary.txt` using `encoding="utf-8"`.

---

## 08/10: Streamlit Web Application & Interactive Decision Threshold

### 1. Streamlit Inference Pipeline (`app.py`)
* **Safe Deserialization on Windows**:
  * Registered the same `@keras.saving.register_keras_serializable` function in [`app.py`](src/app.py) so Keras can reconstruct the custom preprocessing layer when loading `phishing_dense_model.keras`.
  * Applied two Windows fixes inside `StringLookup.load_assets` when loading the model:
    1. Opened `vocabulary.txt` with `encoding="utf-8"` to prevent `UnicodeDecodeError` crashes.
    2. Split lines explicitly on `\r\n` or `\n` instead of Python's `splitlines()`. (`splitlines()` also splits on rare Unicode control characters like `\x85`, which previously broke single tokens into duplicate lines and caused Keras loading to fail.)
* **Model Caching**:
  * Wrapped the model loader with `@st.cache_resource` so the neural network stays loaded in memory across user interactions instead of reloading from disk every time a button is clicked.

---

### 2. Interactive Decision Threshold Slider ($\tau \in [0.10, 0.90]$)
* **What We Built**:
  * Instead of locking the model to a fixed `0.50` cutoff, we added an interactive slider allowing the user to adjust the decision threshold $\tau$ between `0.10` and `0.90` (in steps of `0.05`).
  * Whenever a URL is checked, its predicted phishing probability $\hat{y}$ is compared against the active threshold $\tau$:
    * If $\hat{y} \ge \tau$ $\rightarrow$ **`🛑 [ BLOCKED / PHISHING ]`**
    * If $\hat{y} < \tau$ $\rightarrow$ **`✅ [ ALLOWED / SAFE ]`**
* **Operational Trade-Offs (Precision vs. Recall)**:
  * **Low Threshold ($\tau < 0.40$ — High Recall / Strict Prevention)**: Catches almost every phishing attempt (minimizes missed attacks / False Negatives), at the cost of occasionally blocking harmless websites (more False Positives).
  * **Balanced Threshold ($0.40 \le \tau \le 0.60$ — Default)**: Balances threat detection with everyday browsing convenience.
  * **High Threshold ($\tau > 0.60$ — High Precision / Low False Alarms)**: Only blocks links when the model is very confident they are malicious (minimizes False Positives), at the risk of letting subtle phishing links slip through (more False Negatives).

---

# Week 1 — Sprint 2

## 21/10: Dataset Label Repair, Structural Host Tokens, and Holdout Evaluation

### 1. Auditing and Repairing the Raw Dataset (`data_pipeline.py`)
* **Repairing 96,005 Mislabeled Rows in `malicious_phish.csv`**:
  * While investigating why safe links like `github.com` were getting high phishing scores, we audited contiguous row blocks in the raw Kaggle CSV and discovered a major dataset corruption in the final 96,005 rows:
    * **Rows `555,186–603,181` (47,996 rows)**: Real phishing URLs from the ISCX corpus (e.g., `cephtex.com/Paypal/Processing.htm`) were wrongly labeled `"benign"`.
    * **Rows `603,182–651,190` (48,009 rows)**: Legitimate websites from the DMOZ Open Directory (e.g., `github.com/nvie/gitflow`, `www.sec.gov/edgar.shtml`) were wrongly labeled `"phishing"`.
  * We repaired both blocks in [`data_pipeline.py`](src/data_pipeline.py) before deduplication and splitting. Fixing these swapped labels immediately dropped the false malicious rate on legitimate words like `github` from **89.5% down to 10.5%**.
* **Excluding the `"defacement"` Category**:
  * In `malicious_phish.csv`, the `"defacement"` category consists of normal, legitimate websites (including over 6,000 Dutch `.nl` websites) that had a web page defaced, rather than phishing domains. Including `"defacement"` as malicious taught the model that `.nl` domains were 92% malicious. Excluding `"defacement"` and keeping `"benign": 0`, `"phishing": 1`, and `"malware": 1` fixed this bias.
* **Balancing Short Root Domains in the Training Split**:
  * Nearly 99% of benign URLs in the dataset were long deep links (e.g., `amazon.com/Book-Title/dp/B08...` with 8+ words), while short 2-word URLs were mostly malicious domains. As a result, typing a bare homepage like `amazon.com` or `google.com` previously looked suspicious to the model.
  * Strictly inside `train_df` (*after* `train_test_split`, so `val.csv` and `test.csv` remain completely untouched), we extracted bare hostnames from a 20% sample of benign training URLs plus major international domains so the model sees plenty of short, legitimate homepages during training.
* **Using Unweighted Loss (`class_weight = {0: 1.0, 1: 1.0}`)**:
  * After restoring the mislabeled phishing block and balancing short benign domains, we removed the aggressive `2.77x` class weight so the model's output probability reflects true empirical risk rather than defaulting to a high malicious baseline on unfamiliar words.

---

### 2. Structural Host Tokenization & Spoofing Indicators (`train.py` & `app.py`)
* **Why Flat Bag-of-Words Was Not Enough**:
  * Because `multi_hot` encoding only checks *which* words appear in a URL and ignores word order, stripping all punctuation treated `"amazon"` identically in all three of these URLs:
    * Legitimate domain: `https://www.amazon.nl` $\rightarrow$ `["amazon", "nl"]`
    * Hyphenated phishing spoof: `http://amazon-prirne.com` $\rightarrow$ `["amazon", "prirne", "com"]`
    * Phishing path spoof: `http://evil-login.com/amazon/signin` $\rightarrow$ `["evil", "login", "com", "amazon", "signin"]`
* **How We Upgraded `custom_url_standardize` (and expanded `MAX_TOKENS` to `20,000`)**:
  1. **Underscore Splitting**: Replaced `_` with spaces first so query parameters like `ref=nav_logo` split cleanly into `nav` and `logo`.
  2. **Explicit Spoofing Flags**: Before removing punctuation, checked the hostname (the part before the first `/`, `?`, or `#`) and injected special warning tokens:
     * `feat_hyphen_host` if the domain contains a hyphen (e.g., `amazon-prirne.com`).
     * `feat_deep_sub` if the domain has 3 or more dots (e.g., `amazon.de.newssend0.com`).
  3. **TLD-Independent Registered Domain Tokens (`host_<brand>` and `tld_<tld>`)**:
     * Converted clean domains at the start of a URL into dedicated `host_<domain>` and `tld_<tld>` tokens (plus `sub_<subdomain>` if there is a single subdomain).
     * **Concrete Example**:
       * `https://www.amazon.nl/ref=nav_logo` $\rightarrow$ `["host_amazon", "tld_nl", "ref", "nav", "logo"]`
       * `http://amazon-prirne.com/login` $\rightarrow$ `["feat_hyphen_host", "amazon", "prirne", "com", "login"]`
     * Now, `amazon.com`, `amazon.nl`, `amazon.de`, and `amazon.co.uk` all share the safe token `host_amazon`, while bare `"amazon"` only appears when someone puts the brand name inside a hyphenated spoof or a phishing subfolder!
* **Automatic Cache Refresh (`app.py`)**:
  * Passed the model file's modification timestamp (`MODEL_PATH.stat().st_mtime`) into `load_trained_model(path, mtime)` so Streamlit automatically reloads the `.keras` file whenever a newly trained model is saved.

---

### 3. Holdout Evaluation & Behavioral Testing (`evaluate.py`)
* **What We Built**:
  * Created [`evaluate.py`](src/evaluate.py) to run a complete, reproducible evaluation on the isolated holdout test set (`test.csv`):
    1. **Part 1 — Holdout Test Report ($\tau = 0.50$)**: Prints the ROC-AUC score, per-class Precision, Recall, and F1-score (`classification_report`), and the 4 Confusion Matrix counts (`True Negatives`, `False Positives`, `False Negatives`, `True Positives`).
    2. **Part 2 — Decision Threshold Trade-Off Table**: Evaluates the model across five thresholds ($\tau \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$) and prints a side-by-side table showing how False Positives and Missed Phishing Attacks (False Negatives) change as the slider moves.
    3. **Part 3 — Behavioral Sanity Check ("Golden Test Suite")**: Tests 12 curated real-world URLs—8 safe links (`amazon.com`, `amazon.nl`, `amazon.nl/ref=nav_logo`, `github.com/.../adoption-guide.md`, `google.com`, `wikipedia.org`, `youtube.com`) and 4 brand-spoofing phishing links (`amazon-prirne.com`, `amazon.de.newssend0.com`, `paypal.com-confirm-account-login.tk`, `appleid.apple.co.uk.verify8.srv-woa1.com`)—to verify that real-world edge cases pass `12/12`.

---

## 22/10: Role-Based UI Adaptation (`Normal User` vs. `Security Specialist`)

### 1. Designing for Two Target Audiences (`app.py`)
* **Peer Feedback & Motivation**:
  * During peer review, group members pointed out that everyday users who just want to check a suspicious link do not immediately know what a "Decision threshold" slider is for, whereas security administrators specifically need that control.
* **What We Built**:
  * Added a horizontal mode selector (`st.radio`) at the top of [`app.py`](src/app.py) that switches between two views matching the two target audiences in [`Exploration_plan.md`](Exploration_plan.md):
    1. **`👤 Normal User` Mode (Default)**:
       * Hides the threshold slider and automatically uses the balanced default cutoff (`0.50`).
       * Displays a clean, easy-to-read **Malicious risk score** as a percentage (e.g., `2.1%`), a visual progress bar, and plain-language advice (`ALLOWED / SAFE` vs. `BLOCKED / PHISHING`).
    2. **`🛡️ Security Specialist (SecOps)` Mode**:
       * Unlocks the **Operational security settings** section with a short explanation of how security engineers tune thresholds for email gateways and corporate firewalls.
       * Displays the interactive **Decision threshold** slider (`0.10`–`0.90`), explains the active operational mode (`High Recall Mode`, `Balanced Mode`, or `High Precision Mode`), and shows the exact `Malicious probability` alongside the `Active cutoff threshold`.

---

## Commands to Run the Project

Run these commands from the project root directory:

* **1. Generate the cleaned train / validation / test splits:**
  ```bash
  python docs/Andy/src/data_pipeline.py
  ```
* **2. Train (or retrain) the neural network:**
  ```bash
  python docs/Andy/src/train.py
  ```
* **3. Run the holdout evaluation, threshold table, and 12-URL Golden Test Suite:**
  ```bash
  python docs/Andy/src/evaluate.py
  ```
* **4. Launch the interactive Streamlit web app:**
  ```bash
  streamlit run docs/Andy/src/app.py
  ```
