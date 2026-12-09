# Deep Learning Components Explained: How the Phishing URL Detector Works

This guide explains **how each technical component of deep learning works** inside the phishing URL detector ([`train.py`](src/train.py), [`evaluate.py`](src/evaluate.py), and [`app.py`](src/app.py)).

Instead of abstract textbook definitions, it trace a single URL from the moment you type it in, through every layer of the neural network, to the final **Safe / Phishing** decision and explain how the network learns from data during training.

> **Related Documents:**
> * [**`documentation.md`**](documentation.md) — Chronological overview of what was implemented on each date across Sprint 1 & 2.
> * [**`logbook.md`**](logbook.md) — Debugging log of technical obstacles, dataset bugs, and how I solved them.

---

## 1. The Big Picture: How a URL Travels Through the Model

When you enter a URL into the model, it passes through **6 stages**:

```mermaid
flowchart TD
    A["1. Raw URL String<br/>'http://amazon-prirne.com/login'"] --> B["2. Custom URL Standardizer<br/>'feat_hyphen_host amazon prirne com login'"]
    B --> C["3. TextVectorization (Multi-Hot Encoding)<br/>Vector of 20,000 zeros and ones: [0, 1, 0, ..., 1, 0]"]
    C --> D["4. Hidden Layer 1: Dense(64, ReLU) + Dropout(0.3)<br/>64 neurons combine word signals & filter negatives to 0"]
    D --> E["5. Hidden Layer 2: Dense(32, ReLU) + Dropout(0.2)<br/>32 neurons refine higher-level threat patterns"]
    E --> F["6. Output Layer: Dense(1, Sigmoid)<br/>Squashes score into a probability between 0.0 and 1.0"]
    F --> G{"Decision Rule:<br/>Probability >= Threshold?"}
    G -- "Yes (e.g. 0.98 >= 0.50)" --> H["BLOCKED / PHISHING"]
    G -- "No (e.g. 0.02 < 0.50)" --> I["ALLOWED / SAFE"]
```

In [`train.py`](src/train.py), this entire pipeline is built in just a few lines of Keras code:

```python
inputs = tf.keras.Input(shape=(), dtype=tf.string)
vectorized_inputs = vectorizer(inputs)               # Stage 2 & 3: Text -> 20,000 numbers

x = layers.Dense(64, activation="relu")(vectorized_inputs)  # Stage 4: First hidden layer
x = layers.Dropout(0.3)(x)
x = layers.Dense(32, activation="relu")(x)                  # Stage 5: Second hidden layer
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)          # Stage 6: Final probability (0 to 1)

model = models.Model(inputs=inputs, outputs=outputs)
```

Below is a break down what happens inside each component.

---

## 2. Turning Text into Numbers (`TextVectorization` & Multi-Hot Encoding)

Neural networks cannot read letters or words directly - they can only multiply and add **tensors** (arrays of numbers). The `TextVectorization` layer translates a URL string into a fixed-length list of numbers in three steps:

### Step A: Standardization & Splitting (`custom_url_standardize`)
Before splitting a URL into words, the custom function cleans the string and tags its structure:
* **Safe URL example:** `https://www.amazon.nl/ref=nav_logo`  
  $\rightarrow$ becomes `"host_amazon tld_nl ref nav logo"`
* **Phishing URL example:** `http://amazon-prirne.com/login`  
  $\rightarrow$ becomes `"feat_hyphen_host amazon prirne com login"`

Why turn `amazon.nl` into `host_amazon` while leaving `amazon-prirne.com` as `feat_hyphen_host` + `amazon`?  
Because the encoding method (Multi-Hot, explained below) does not care about word order. By giving a clean registered domain its own `host_amazon` tag, the model immediately knows whether `"amazon"` is the real website owner or just a word stuffed into a fake link.

### Step B: Building the Vocabulary (`vectorizer.adapt(X_train)`)
Before training starts, it will call `vectorizer.adapt(X_train)`.
1. Keras scans every URL in the training set (`train.csv`), counts how often every word appears, and keeps the **20,000 most common tokens** (`MAX_TOKENS = 20000`).
2. Each token is assigned a fixed slot number (index) from `0` to `19,999`:
   * Slot `0`: `""` (padding/empty)
   * Slot `1`: `"[UNK]"` (Out-of-Vocabulary token for rare/unseen words like `"prirne"`)
   * Slot `2`: `"tld_com"`
   * Slot `15`: `"login"`
   * Slot `48`: `"host_amazon"`
   * Slot `112`: `"amazon"`
   * Slot `185`: `"feat_hyphen_host"`
   * *(...up to 19,999)*

> **Why do it only run `.adapt()` on `X_train` and never on `X_val` or `X_test`?**  
> In real life, your deployed model will encounter brand-new domains it has never seen before. If it allowed test URLs into `.adapt()`, the model would "cheat" (data leakage) by knowing all test words in advance.

### Step C: Multi-Hot Encoding (`output_mode="multi_hot"`)
Once the 20,000-word dictionary is fixed, **Multi-Hot Encoding** converts any URL into a vector $\mathbf{x}$ of **20,000 zeros and ones**:
* Every slot starts as `0`.
* If token $i$ appears anywhere in the URL, slot $x_i$ is switched to `1`.

$$\mathbf{x} = [x_0, x_1, x_2, \dots, x_{19999}] \quad \text{where } x_i \in \{0, 1\}$$

For example, when `http://amazon-prirne.com/login` is encoded:

| Slot Index | Token in Dictionary | Present in URL? | Value in Vector ($\mathbf{x}$) |
| :---: | :--- | :---: | :---: |
| `0` | `""` | No | `0` |
| `1` | `"[UNK]"` (`prirne` is unknown) | **Yes** | **`1`** |
| `2` | `"tld_com"` | No | `0` |
| `15` | `"login"` | **Yes** | **`1`** |
| `48` | `"host_amazon"` | No | `0` |
| `112` | `"amazon"` (bare word) | **Yes** | **`1`** |
| `185` | `"feat_hyphen_host"` | **Yes** | **`1`** |
| ... | *(all other 19,993 words)* | No | `0` |

No matter whether a URL has 2 words or 50 words, the output of `TextVectorization` is always a clean list of **20,000 numbers** (`0`s and `1`s) ready for the neural network.

---

## 3. Inside a `Dense` Layer (Weights, Biases, and Neurons)

After converting the URL into 20,000 numbers, it pass it into `layers.Dense(64, activation="relu")`.

### What does "Dense" mean?
A **Dense** (or *fully connected*) layer is a group of artificial **neurons**. It is called "dense" because **every single neuron in the layer is connected to every single input from the previous layer**.

### What does a single neuron actually calculate?
Think of a neuron as a detective that looks at all 20,000 word slots, assigns a positive or negative **weight** ($w_i$) to each word, adds them up, and adds a starting **bias** ($b$):

$$z = (w_1 \cdot x_1) + (w_2 \cdot x_2) + \dots + (w_{20000} \cdot x_{20000}) + b = \sum_{i=1}^{20000} w_i x_i + b$$

Here is what each symbol means in:
* **$x_i$ (Input)**: Either `1` (the word is in the URL) or `0` (the word is not in the URL). Because multiplying by `0` gives `0`, the neuron simply **adds up the weights of the words that are actually present in the URL**!
* **$w_i$ (Weight)**: A learned number that tells the neuron how suspicious word $i$ is:
  * A **positive weight** ($w_i > 0$, e.g., on `"login"`, `"feat_hyphen_host"`, or bare `"amazon"`) pushes the score $z$ **up** toward phishing.
  * A **negative weight** ($w_i < 0$, e.g., on `"host_amazon"` or `"host_wikipedia"`) pulls the score $z$ **down** toward safe.
  * A **weight near zero** ($w_i \approx 0$) means that word doesn't matter to this neuron.
* **$b$ (Bias)**: The neuron's default starting score before looking at any words (even if every $x_i = 0$).

### Why does it stack multiple `Dense` layers (`64` $\rightarrow$ `32` $\rightarrow$ `1`)?
If it only had **1 neuron** connected directly to the 20,000 words, the model could only add individual word scores independently. It could never learn that a word's meaning *depends on other words around it*.

By stacking layers:
1. **`Dense(64)` (First Hidden Layer)**: 64 separate neurons each look for different combinations of tokens (for example, Neuron #12 might activate when it sees a brand name like `"paypal"` + `"verify"` without `"host_paypal"`, while Neuron #41 might look for deep subdomains + `.tk` or `.xyz`).
2. **`Dense(32)` (Second Hidden Layer)**: Takes the 64 signals from the first layer and combines them into 32 higher-level threat indicators.
3. **`Dense(1)` (Output Layer)**: Combines those 32 indicators into a single final phishing score.

---

## 4. Activation Functions (`ReLU` vs. `Sigmoid`)

Every `Dense` layer computes a weighted sum $z = \sum w_i x_i + b$, and then immediately passes $z$ through an **activation function**.

> **Why does it need activation functions at all?**  
> Without an activation function between `Dense` layers, multiplying matrices together is just linear algebra: stacking 10 `Dense` layers without activations mathematically collapses into a single flat layer! Activation functions bend the math (introduce *non-linearity*) so the network can learn complex, conditional rules.

it uses two different activation functions in [`train.py`](src/train.py) for two different jobs:

### A. `ReLU` (Rectified Linear Unit) — Used in Hidden Layers (`Dense(64)` & `Dense(32)`)
$$f(z) = \max(0, z) = \begin{cases} z, & \text{if } z > 0 \\ 0, & \text{if } z \le 0 \end{cases}$$

* **What it does:** If a neuron's weighted sum $z$ is positive, `ReLU` lets the number pass through unchanged. If $z$ is negative, `ReLU` turns it into **`0`**.
* **Why it uses in hidden layers:**
  1. **Acts like an ON/OFF switch:** If a neuron is looking for a specific phishing pattern (like hyphenated brand spoofing) and that pattern is *not* in the URL ($z < 0$), `ReLU` outputs `0` so that neuron stays completely quiet and doesn't interfere with later layers.
  2. **Fast, reliable training:** Unlike older activation functions, `ReLU` does not squash large positive numbers, so learning signals (gradients) flow cleanly through the network during training.

### B. `Sigmoid` — Used in the Final Output Layer (`Dense(1)`)
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

* **What it does:** Takes the final neuron's raw score $z$ (which can be any number from $-\infty$ to $+\infty$) and smoothly squashes it into a **probability $\hat{y}$ between `0.0` and `1.0`**.
* **How to read the output:**
  * Large negative score ($z = -5.0$) $\rightarrow \sigma(-5.0) \approx \mathbf{0.0067}$ (`0.7%` phishing risk $\rightarrow$ **Safe**)
  * Zero score ($z = 0.0$) $\rightarrow \sigma(0.0) = \mathbf{0.5000}$ (`50.0%` $\rightarrow$ **Uncertain / on the fence**)
  * Large positive score ($z = +5.0$) $\rightarrow \sigma(+5.0) \approx \mathbf{0.9933}$ (`99.3%` phishing risk $\rightarrow$ **Phishing**)

---

## 5. Preventing Overfitting (`Dropout` & `EarlyStopping`)

The network has over **1.28 million trainable weights** (`20,000 × 64 + 64 × 32 + 32 × 1`). With that much capacity, there is a danger called **overfitting**: instead of learning general rules about what makes a URL malicious, the network might simply memorize the exact URLs in `train.csv` and fail when tested on new URLs.

It uses two techniques in [`train.py`](src/train.py) to prevent overfitting:

### A. `Dropout(0.3)` and `Dropout(0.2)`
```python
x = layers.Dense(64, activation="relu")(vectorized_inputs)
x = layers.Dropout(0.3)(x)   # Randomly turns off 30% of the 64 neurons during training
x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.2)(x)   # Randomly turns off 20% of the 32 neurons during training
```
* **How it works:** On every training batch, `Dropout(0.3)` randomly picks 30% of the neurons in that layer and temporarily sets their output to `0`.
* **Why it helps:** Imagine a study group where one student does all the work. If that student is absent on exam day, the group fails. By randomly "muting" different neurons on every batch, no single neuron is allowed to rely on one shortcut word—all neurons are forced to learn backup patterns.
* **During evaluation & in the Streamlit app:** Keras automatically turns `Dropout` **off** during `model.predict()` and `model.evaluate()`, so 100% of the trained neurons work together when checking real URLs.

### B. `EarlyStopping` on Validation Loss
```python
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]
```
* **How it works:** At the end of every training epoch (pass through the training data), Keras checks the model's error (`val_loss`) on `val.csv` - data the model is **not** allowed to train on.
* During the first few epochs, both training loss and validation loss go down (the model is learning general patterns).
* Eventually, training loss keeps dropping while `val_loss` starts creeping **up** (the model is starting to memorize training noise).
* With `patience=2` and `restore_best_weights=True`, if `val_loss` does not improve for 2 epochs in a row, Keras automatically stops training and rewinds the model weights back to the best epoch!

---

## 6. How the Network Learns (`BinaryCrossentropy`, Backpropagation & `Adam`)

When `model.fit()` starts, all weights $w_i$ in the `Dense` layers are initialized to small **random numbers**. At the start of Epoch 1, the network is just guessing! Here is how it learns:

### Step A: Measuring the Error (`BinaryCrossentropy` Loss)
For each URL, it knows the true answer $y$ (`0` for Benign, `1` for Phishing) and the model's predicted probability $\hat{y} \in (0, 1)$.  
**Binary Cross-Entropy (BCE)** calculates a penalty score (**Loss**) measuring how far $\hat{y}$ is from the true label $y$:

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

Why use logarithms ($\log$) instead of a simple difference $|y - \hat{y}|$?
* Look at what happens when the true label is **Phishing ($y = 1$)**: the second part $(1 - y)\log(1 - \hat{y})$ becomes `0`, leaving $-\log(\hat{y})$:
  * If the model predicts $\hat{y} = 0.99$ (confidently right) $\rightarrow -\log(0.99) \approx \mathbf{0.01}$ (almost zero penalty).
  * If the model predicts $\hat{y} = 0.50$ (unsure) $\rightarrow -\log(0.50) \approx \mathbf{0.69}$ (moderate penalty).
  * If the model predicts $\hat{y} = 0.01$ (confidently wrong!) $\rightarrow -\log(0.01) \approx \mathbf{4.61}$ (huge penalty!).
* Because of the logarithm, **Binary Cross-Entropy punishes confident wrong predictions exponentially harder**, forcing the model to quickly fix its worst mistakes.

### Step B: Updating the Weights (`Backpropagation` & the `Adam` Optimizer)
Once the loss is calculated for a batch of **128 URLs** (`BATCH_SIZE = 128`):
1. **Backpropagation (Computing Gradients):** TensorFlow works backward from the output layer to the first layer using calculus (the chain rule) to compute the **gradient** $\frac{\partial \mathcal{L}}{\partial w}$ for every weight - which tells each weight: *"If I nudge this weight slightly up or down, will the error go up or down?"*
2. **`Adam` Optimizer (`learning_rate=1e-3`):** Instead of nudging every weight by the exact same fixed step size, `Adam` (*Adaptive Moment Estimation*) keeps track of two moving averages for each weight:
   * **Momentum (1st moment):** If a weight's gradient keeps pointing in the same direction batch after batch, Adam speeds up in that direction.
   * **Adaptive step size (2nd moment):** Rare tokens (which only appear in a few URLs) get appropriately scaled updates compared to common tokens (`tld_com`) that appear in almost every batch.

### Step C: Batches vs. Epochs
In [`train.py`](src/train.py), we configure:
* **`BATCH_SIZE = 128`**: The model looks at 128 URLs, calculates their average Binary Cross-Entropy loss, and updates its weights once. Why 128? Updating after 1 URL at a time is too noisy and slow; updating after all 400,000+ URLs at once uses too much memory and learns too slowly. A batch of 128 is the sweet spot.
* **`EPOCHS = 10`**: One **epoch** means the model has gone through the entire `train.csv` dataset once (in batches of 128). Setting `epochs=10` allows up to 10 full passes, with `EarlyStopping` halting early as soon as validation loss peaks.

---

## 7. From Probability to Decision: Threshold $\tau$, Precision, Recall & ROC-AUC

The neural network's job ends when `Dense(1, activation="sigmoid")` outputs a continuous probability $\hat{y}$ between `0.0` and `1.0`.  
To turn that probability into an action (**Allow** or **Block**), we apply a **Decision Threshold ($\tau$)**:

$$\text{Decision} = \begin{cases} \text{BLOCKED / PHISHING (1)}, & \text{if } \hat{y} \ge \tau \\ \text{ALLOWED / SAFE (0)}, & \text{if } \hat{y} < \tau \end{cases}$$

### A. The 4 Outcomes (Confusion Matrix)
When it tests the model on thousands of URLs in [`evaluate.py`](src/evaluate.py), every prediction falls into one of four boxes:

| | **Model Predicts SAFE ($\hat{y} < \tau$)** | **Model Predicts PHISHING ($\hat{y} \ge \tau$)** |
| :--- | :--- | :--- |
| **Actually SAFE ($y = 0$)** | **True Negative ($TN$)**<br/>Safe link correctly allowed | **False Positive ($FP$)**<br/>*False Alarm!* Safe link wrongly blocked |
| **Actually PHISHING ($y = 1$)** | **False Negative ($FN$)**<br/>*Missed Attack!* Phishing link slipped through | **True Positive ($TP$)**<br/>Phishing link correctly blocked |

### B. Precision, Recall, and F1-Score
Accuracy alone (% of correct predictions) can be misleading when there are more safe links than phishing links. Instead, it looks at **Precision** and **Recall**:

1. **Precision - "When the model blocks a link, how often is it really phishing?"**
   $$\text{Precision} = \frac{TP}{TP + FP}$$
   * High Precision means **very few False Alarms ($FP$)**. Users won't get annoyed by legitimate websites being blocked.

2. **Recall - "Out of all real phishing links out there, what percentage did we catch?"**
   $$\text{Recall} = \frac{TP}{TP + FN}$$
   * High Recall means **very few Missed Phishing Attacks ($FN$)**. Almost no dangerous links slip past the filter.

3. **F1-Score - "How balanced are Precision and Recall together?"**
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   * Combines Precision and Recall into a single score (the harmonic mean). It only gives a high number if *both* Precision and Recall are high.

### C. Why the Threshold Slider ($\tau$) Always Creates a Trade-Off
Notice that moving the threshold slider $\tau$ in [`app.py`](src/app.py) does **not** retrain the neural network - the model's probability $\hat{y}$ stays the same, but the cutoff line moves:
* **Lowering the slider (e.g., $\tau = 0.20$ - High Recall Mode):**  
  Even slightly suspicious links ($\hat{y} \ge 0.20$) are blocked. Missed phishing attacks ($FN$) drop near zero (**Recall goes up**), but some safe links get caught in the net ($FP$ goes up, so **Precision goes down**).
* **Raising the slider (e.g., $\tau = 0.80$ - High Precision Mode):**  
  Only links with $\hat{y} \ge 0.80$ are blocked. False alarms ($FP$) drop near zero (**Precision goes up**), but sneaky phishing links scoring `0.60` slip through ($FN$ goes up, so **Recall goes down**).

### D. What is ROC-AUC (`roc_auc_score`)?
In [`evaluate.py`](src/evaluate.py), it also print the **ROC-AUC** score (Area Under the Receiver Operating Characteristic Curve).
* While Precision, Recall, and F1 depend on which threshold $\tau$ you pick (`0.20`, `0.50`, or `0.80`), **ROC-AUC evaluates the model across all possible thresholds from `0.0` to `1.0` at once**.
* **Intuitive meaning:** If you pick one random phishing URL and one random safe URL from `test.csv`, the **ROC-AUC score is the probability that the model assigns a higher risk score to the phishing URL than to the safe URL** (where `0.50` is random coin-flipping and `1.00` is perfect separation).
