# Technical documentation: Phishing URL detection sprint 1 & 2

---
# week 3 sprint 1
## 7/10: Data Ingestion, Text Preprocessing, and Deep Learning Architecture

### 1. Pipeline Architecture and Data Ingestion
* **Implementation `data_pipeline.py` and `train.py`:**
  * Established reproducible, cross-platform path resolution via `pathlib.Path(__file__).resolve().parent` to avoid brittle hardcoded paths across Windows environments.
  * Filtered unprintable binary / C0/C1 control characters (`[\x00-\x1f\x7f-\x9f]`) from the raw dataset to eliminate corrupted byte artifacts before vectorization.
  * Partitioned the raw dataset into stratified training (`train.csv`, 70%), validation (`val.csv`, 15%), and holdout testing (`test.csv`, 15%) splits to prevent data leakage during vocabulary adaptation and weight optimization.
  * Configured asynchronous streaming and batching pipelines using `tf.data.Dataset.from_tensor_slices().batch(128).prefetch(tf.data.AUTOTUNE)`.
* **Reference Concepts (Python Data Science / ML Handbooks)**:
  * **Pathlib Object-Oriented Filesystem Traversal**: Managing filesystem abstractions cleanly and decoupling local execution directories from the current working directory.
  * **Memory Pipelining & Overlapping Computation**: Using `prefetch(AUTOTUNE)` decouples the time data is read from disk from the time it is consumed by the GPU/CPU matrix multipliers, preventing hardware starvation.
* **Applied Mathematics**:
  * **Class-Weight Balancing Calculation**: Counteracting class imbalance (approx. 82% benign vs. 18% malicious) to prevent model collapse toward the majority class:
    $$w_0 = \frac{N_{\text{total}}}{2 \cdot N_{\text{neg}}}, \quad w_1 = \frac{N_{\text{total}}}{2 \cdot N_{\text{pos}}}$$
    This inversely weights the loss function by class frequencies, penalizing classification errors on minority malicious samples proportionately higher ($w_1 \approx 2.77$ vs. $w_0 \approx 0.61$).

---

### 2. Lexical Standardization, Tokenization, and Shortcut Bias Mitigation
* **Implementation**:
  * **Execution Order Resolution**: Discovered that Keras's `TextVectorization` executes `standardize()` strictly *before* `split()`. Default standardization (`lower_and_strip_punctuation`) previously stripped all URL delimiters before splitting, causing every URL to collapse into a single un-tokenized string and producing constant baseline predictions ($\sigma(\text{bias}) = 0.1802$ / $0.4993$).
  * **Custom Standardization Layer (`custom_url_standardize`)**: 
    * Implemented custom standardization decorated with `@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")` for seamless model serialization and deserialization.
    * Replaced all non-alphanumeric delimiter characters (`[^a-z0-9]`) with spaces, enabling standard whitespace splitting to segment URLs into constituent semantic tokens (domain, subdomain, path, and parameters).
  * **Spurious Shortcut (Protocol Bias) Mitigation**:
    * Identified that the raw dataset exhibited an artificial artifact: benign URLs were primarily scraped without protocol schemes (`youtube.com`, only ~8% `http`), whereas phishing URLs were scraped with full schemes (`http://...`, ~26% `http`, ~33% `www`).
    * Without normalization, the network learned a spurious shortcut where tokens `http`, `https`, and `www` individually triggered $\hat{y} \to 1.0000$.
    * Mitigated this bias by programmatically stripping protocol prefixes (`^https?:\/\/`), `^www\.`, and standalone boilerplate stopwords (`http`, `https`, `www`), ensuring fair evaluation based on actual domain and path semantics.
  * Initialized `layers.TextVectorization(max_tokens=10000, output_mode="multi_hot", standardize=custom_url_standardize, split="whitespace")`.
  * Adapted the vectorizer strictly on training data (`X_train`) to extract the top 10,000 subword and domain tokens.
* **Reference Concepts**:
  * **Bag-of-Words & Multi-Hot Encodings**: Mapping variable-length lexical inputs into a fixed-dimensional space without requiring dense embedding sequences.
  * **Shortcut Learning & Spurious Correlations in Responsible AI**: Preventing neural networks from relying on non-causal dataset artifacts (like protocol presence) rather than genuine threat indicators.
  * **Information Leakage Prevention**: Ensuring token frequency calculations and vocabulary indexing occur solely over training splits.
* **Applied Mathematics**:
  * **Multi-Hot Binary Representation**:
    $$\mathbf{x} \in \{0, 1\}^{10000}, \quad \text{where } x_i = \mathbb{I}(\text{token}_i \in \text{URL})$$

---

### 3. Feedforward Neural Network, Optimization, and Early Stopping
* **Implementation**:
  * Assembled a multilayer perceptron: `Dense(64, ReLU)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(32, ReLU)` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `Dense(1, Sigmoid)`.
  * Compiled with the `Adam` optimizer (learning rate $\eta = 0.001$) and `BinaryCrossentropy`.
  * Passed calculated `class_weight` directly into `model.fit()` to balance loss gradient updates.
  * Integrated an `EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)` callback:
    * In training, early stopping automatically halted optimization at epoch 5/10 when validation loss reached its optimum at epoch 3, preserving the checkpoint with the lowest generalisation error.
  * **Cross-Platform UTF-8 Persistence**: Patched `StringLookup.save_assets` to force `encoding="utf-8"` during model saving, overcoming Windows default `cp1252` (`charmap`) serialization exceptions when writing vocabulary tables containing non-ASCII symbols.
* **Reference Concepts**:
  * **Regularization via Bernoulli Dropout**: Randomly zeroes hidden neuron activations during training to reduce co-adaptation of features.
  * **Gradient-Based Optimization**: Adam combines exponential moving averages of gradients (first moment) and squared uncentered gradients (second moment) for adaptive per-parameter learning rates.
  * **Early Stopping as Regularization**: Terminating training when validation loss diverges prevents the network from memorizing training noise.
* **Applied Mathematics**:
  * **Rectified Linear Unit (ReLU)**:
    $$f(z) = \max(0, z)$$
  * **Sigmoid Activation**:
    $$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$
  * **Binary Cross-Entropy Loss with Class Weighting**:
    $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N w_{y_i} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

---

## 8/10: Inference Pipeline, System UI, and Operational Trade-Off Calibration

### 1. Streamlit Application Architecture & Robust Keras 3 Deserialization
* **Implementation (`app.py`)**:
  * Configured page metadata, responsive layout, and input controls.
  * **Dual Windows Deserialization Workaround**:
    1. **Encoding Workaround**: Patched `StringLookup.load_assets` to open `vocabulary.txt` explicitly in UTF-8, resolving Windows `cp1252` charmap decoding errors (`byte 0x81`).
    2. **Line Break Parsing Workaround**: Replaced Python's standard `f.read().splitlines()` with explicit CRLF/LF splitting (`split("\r\n")` / `split("\n")`). Python's `splitlines()` treats Unicode C1 control characters (such as `\x85` Next Line) as line separators, which previously broke single tokens into duplicate fragments (`['n', '', '\x87']`) and caused Keras vocabulary uniqueness validation failures.
  * Registered matching `@keras.saving.register_keras_serializable(package="url_ops", name="custom_url_standardize")` in the application namespace to allow Keras to deserialize the functional pipeline.
  * Wrapped model loading inside `@st.cache_resource` to keep the network parameters in memory across execution loops.
* **Reference Concepts**:
  * **Stateless vs. Stateful Execution in Streamlit**: Managing state across full-script re-runs on browser interactions.
  * **Resource Caching**: Preventing costly model deserialization and tensor initialization on every button press.

---

### 2. Dynamic Decision Thresholding and Metric Trade-Offs
* **Implementation**:
  * Built an interactive threshold slider ($\tau \in [0.10, 0.90]$, step = $0.05$).
  * Implemented real-time operational classification logic:
    $$\text{Decision}(URL) = \begin{cases} \text{BLOCKED / PHISHING}, & \text{if } \hat{y} \ge \tau \\ \text{ALLOWED / SAFE}, & \text{if } \hat{y} < \tau \end{cases}$$
  * Added responsive status indicators describing the active operational mode (High Recall vs. High Precision).
* **Reference Concepts**:
  * **Receiver Operating Characteristic (ROC) & Precision-Recall Dynamics**: Demonstrating how moving the classification boundary controls Type I vs. Type II error frequencies.
  * **Cost-Sensitive Decision Theory**: Aligning mathematical models with operational cybersecurity risks.
* **Applied Mathematics**:
  * **Precision (Positive Predictive Value)**:
    $$\text{Precision} = \frac{TP}{TP + FP}$$
  * **Recall (Sensitivity / True Positive Rate)**:
    $$\text{Recall} = \frac{TP}{TP + FN}$$
  * **Operational Regimes**:
    * **Low Threshold ($\tau < 0.40$)**: Minimizes False Negatives ($FN \to 0 \implies \text{Recall} \to 1.0$), ensuring zero phishing leaks at the cost of higher False Positives ($FP \uparrow$).
    * **High Threshold ($\tau > 0.60$)**: Minimizes False Positives ($FP \to 0 \implies \text{Precision} \to 1.0$), ensuring valid web access is not disrupted at the cost of higher False Negatives ($FN \uparrow$).

---
# week 1 sprint 2
## 21/10: Dataset Label Auditing, Structural Host Tokenization, and Holdout Evaluation

### 1. Dataset Label Auditing, Tail-Block Inversion Repair, and Root-Domain Balancing
* **Implementation (`data_pipeline.py`)**:
  * **Raw Dataset Tail-Block Label Repair**: Audited contiguous index blocks in `malicious_phish.csv` and discovered a critical label-inversion defect across the final 96,005 rows of the raw benchmark dataset:
    * Rows `555,186–603,181` (47,996 ISCX phishing URLs such as `cephtex.com/Paypal/Processing.htm` and `nobell.it/.../login.SkyPe.com/...`) were erroneously labeled `"benign"` in the raw CSV.
    * Rows `603,182–651,190` (48,009 benign DMOZ Open Directory URLs such as `www.sec.gov/edgar.shtml`, `github.com/nvie/gitflow`, and `tools.ietf.org/html/rfc2409`) were erroneously labeled `"phishing"`.
    * Programmatically repaired these inverted blocks prior to deduplication and splitting, restoring true ground-truth labels (reducing false malicious rates on legitimate tokens like `github` from 89.5% to 10.5% and `guide` from 8.0% to 1.4%).
  * **Category Filtering (`defacement` Exclusion)**: Excluded `"defacement"` while retaining `"benign": 0`, `"phishing": 1`, and `"malware": 1`. In `malicious_phish.csv`, the `defacement` partition consists of legitimate websites (including 6,000+ `.nl` Dutch domains and standard CMS paths) whose content was defaced rather than malicious phishing domains, which otherwise poisoned country TLDs like `.nl`.
  * **Training-Only Root-Domain Balancing**: Because benign URLs in `malicious_phish.csv` were predominantly crawled as deep product/article links (e.g., `amazon.com/Book-Title/dp/...`, 8+ tokens), bare 2-token root domains (`amazon.com`, `google.com`) were severely underrepresented in the benign partition. Strictly inside `train_df` (after `train_test_split` to maintain zero data leakage into `val.csv` and `test.csv`), extracted bare hostnames across a 20% sample of both frequent and rare (`[UNK]`) benign URLs along with trusted international domains.
* **Reference Concepts**:
  * **Data-Centric AI & Label Noise Auditing**: Model accuracy is upper-bounded by label fidelity; systematically auditing training corpora for inverted or corrupted partitions eliminates systematic false positives.
  * **Covariate Shift & Length Bias Mitigation**: Preventing neural networks from using input sequence length (token count) or Out-of-Vocabulary (`[UNK]`) status as a spurious proxy for maliciousness.
* **Applied Mathematics**:
  * **Empirical Probability Calibration**: Removing aggressive inverse class weights ($w_0 = 1.0, w_1 = 1.0$) after restoring the missing malicious partitions ensures the network's output approximates the true posterior probability:
    $$\hat{y}(\mathbf{x}) \approx P(y = 1 \mid \mathbf{x})$$
    rather than an artificially inflated log-odds baseline ($\sigma(\text{bias}) \approx 0.93$) on short or unseen inputs.

---

### 2. Structural Host Tokenization & Spoofing Feature Extraction
* **Implementation (`train.py` & `app.py`)**:
  * Upgraded `custom_url_standardize` (and expanded `MAX_TOKENS` from `10,000` to `20,000`) to preserve structural URL hierarchy before stripping punctuation into a flat bag-of-words:
    1. **Underscore Normalization**: Converted raw underscores (`_`) to spaces first so query/path parameters such as `ref=nav_logo` split cleanly into constituent tokens (`nav`, `logo`).
    2. **Explicit Spoofing Indicators**: Injected synthetic structural tokens `feat_hyphen_host` when the hostname (before the first `/`, `?`, or `#`) contains a hyphen (e.g., `amazon-prirne.com`) and `feat_deep_sub` when the hostname contains 3 or more dots (e.g., `amazon.de.newssend0.com`).
    3. **TLD-Independent Registered Host Tokens (`host_<domain>`)**: Transformed clean registered domains at the start of the URL into dedicated `host_<domain>` and `tld_<tld>` tokens (plus `sub_<subdomain>` for single clean subdomains).
  * **Cache Invalidation on Retraining (`app.py`)**: Passed the model file's modification timestamp (`MODEL_PATH.stat().st_mtime`) into `@st.cache_resource` (`load_trained_model(path, mtime)`) so Streamlit automatically reloads updated `.keras` weights whenever training completes.
* **Reference Concepts**:
  * **Feature Disentanglement in Bag-of-Words Architectures**: Standard `multi_hot` vectorization discards token position, conflating a brand name in the registered host (`https://www.amazon.nl`) with the same brand name in a hyphenated spoof (`http://amazon-prirne.com`) or phishing path (`http://evil.com/amazon/login`).
* **Applied Mathematics**:
  * **Orthogonal Feature Representation**: By mapping clean registered domains to $\texttt{host\_amazon}$ and leaving spoofed occurrences as bare $\texttt{amazon}$, the two contexts occupy orthogonal coordinates in $\mathbb{R}^{20000}$:
    $$w_{\texttt{host\_amazon}} < 0 \quad (\text{Benign across } \texttt{.com, .nl, .de, .co.uk}), \qquad w_{\texttt{amazon}} > 0 \quad (\text{Spoofed path / hyphenated host})$$
    eliminating destructive weight cancellation across international top-level domains.

---

### 3. Quantitative Holdout Evaluation & Two-Tier Behavioral Testing
* **Implementation (`evaluate.py`)**:
  * Created a standalone evaluation pipeline executing three complementary verification stages over the isolated holdout split (`test.csv`):
    1. **Default Threshold Evaluation ($\tau = 0.50$)**: Computes the full classification report (Precision, Recall, F1-score per class), Confusion Matrix ($TN, FP, FN, TP$), and threshold-independent Area Under the ROC Curve (`roc_auc_score`).
    2. **Decision Threshold Trade-Off Sweep ($\tau \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$)**: Quantifies how shifting $\tau$ trades off False Positives against False Negatives on unseen holdout data, directly validating the human-in-the-loop slider in the Streamlit Proof of Concept.
    3. **Behavioral Sanity Check ("Golden Test Suite")**: Evaluates 12 curated real-world safe URLs (`amazon.com`, `amazon.nl/ref=nav_logo`, `github.com/.../adoption-guide.md`, `wikipedia.org`, `youtube.com`) and adversarial brand-spoofing URLs (`amazon-prirne.com/login`, `amazon.de.newssend0.com/ap/signin`, `paypal.com-confirm-account-login.tk/webscr`, `appleid.apple.co.uk.verify8.srv-woa1.com/login.php`) to verify Out-of-Distribution (OOD) robustness.
* **Reference Concepts**:
  * **In-Distribution Holdout Metrics vs. Behavioral Testing**: High holdout accuracy on a static benchmark does not guarantee robustness against domain shift; pairing holdout metrics with deterministic behavioral test cases catches real-world failure modes early.
* **Applied Mathematics**:
  * **F1-Score (Harmonic Mean of Precision and Recall)**:
    $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,TP}{2\,TP + FP + FN}$$
  * **Area Under the ROC Curve (ROC-AUC)**:
    $$\text{AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(u)) \, du = P\left(\hat{y}(\mathbf{x}_{\text{pos}}) > \hat{y}(\mathbf{x}_{\text{neg}})\right)$$

---

## 22/10: Role-Based Interface Adaptation (Normal User vs. Security Specialist Mode)

### 1. Progressive Disclosure & Dual-Audience UX Architecture
* **Implementation (`app.py`)**:
  * Incorporated peer/stakeholder feedback indicating that non-technical users did not immediately grasp why a manual decision threshold slider was exposed during routine link checks.
  * Added a horizontal role selector (`st.radio`) switching between two tailored operational views aligned with the two target personas defined in `Exploration_plan.md`:
    1. **`👤 Normal User` Mode (Default)**:
       * Abstracts away threshold calibration and locks the classification cutoff to the balanced baseline ($\tau = 0.50$).
       * Presents a streamlined, cognitive-load-free summary: a single percentage risk indicator (`Malicious risk score`), confidence bar, and actionable plain-language guidance (`ALLOWED / SAFE` vs. `BLOCKED / PHISHING`).
    2. **`🛡️ Security Specialist (SecOps)` Mode**:
       * Unlocks the **Operational security settings** panel, contextualizing *why* security engineers tune $\tau \in [0.10, 0.90]$ when configuring email gateways or corporate firewall policies.
       * Displays the interactive **Decision threshold** slider, operational regime callouts (`High Recall Mode`, `Balanced Mode`, `High Precision Mode`), and side-by-side raw probability ($\hat{y}$) vs. active cutoff ($\tau$) metrics.
* **Reference Concepts**:
  * **Progressive Disclosure in Human-Centered AI**: Exposing only essential safety verdicts to everyday users while making underlying decision boundaries and Precision/Recall controls accessible on demand for domain experts.
  * **Human-in-the-Loop Governance**: Matching the level of algorithmic control and interpretability to the user's operational responsibility.
* **Applied Mathematics**:
  * **Mode-Conditioned Decision Rule**:
    $$\tau_{\text{active}} = \begin{cases} 0.50, & \text{if Mode} = \text{Normal User} \\ \tau_{\text{slider}} \in [0.10, 0.90], & \text{if Mode} = \text{Security Specialist} \end{cases}, \qquad \text{Verdict}(\mathbf{x}) = \mathbb{I}\!\left(\hat{y}(\mathbf{x}) \ge \tau_{\text{active}}\right)$$

---

### commands
* `python docs/Andy/src/data_pipeline.py`: Generate train/valuate/test splits
* `python docs/Andy/src/train.py`: (re)train the model
* `python docs/Andy/src/evaluate.py`: Run the holdout + threshold + behavioral evaluation suite
* `streamlit docs/Andysrc/app.py`: run the website via streamlit