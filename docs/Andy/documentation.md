# Technical documentation: Phishing URL detection sprint 1 & 2

---
# week 3 sprint 1
## 7/10: Data Ingestion, Text Preprocessing, and Deep Learning Architecture

### 1. Pipeline Architecture and Data Ingestion
* **Implementation `data_pipeline.py` and `train.py`:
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