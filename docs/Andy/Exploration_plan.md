
## 1. Topic 
* **Group theme:** Deep learning foundations 
* **Profile:** AI Engineer 
* **Coach approval status:**  Pending 

---

## 2. Artefact overview
* **Artefact title:** Phishing radar & defense sandbox
* **Format:** Proof of Concept (PoC) 
* **Summary & purpose:** 
  This artefact is a browser-based Proof of Concept that evaluates web URLs for malicious and phishing patterns in real time using a trained deep neural network. Users input a URL string, which is vectorized and processed by a Dense classification model to output an objective threat probability score. By pairing live inference with an interactive decision threshold slider ($0.10$ to $0.90$), the system demonstrates how human-in-the-loop control alters classification outcomes. This illustrates the direct trade-off between aggressive threat prevention (minimizing false negatives) and user convenience (avoiding false alarms on harmless links).
* **Target audience:** 
  - **IT Security Operations (SecOps) & System aadministrators**: Security teams responsible for configuring email gateways, firewall policies, or spam filters. The tool provides value to them by visualizing how adjusting automated classification thresholds impacts organizational risk. They need to understand the practical trade-off between strict threat protection (catching all phishing attempts) and operational friction (blocking legitimate business communication and creating alert fatigue).
  - **Everyday users**: Corporate staff or general users who encounter suspicious messages, emails, or links daily. For this group, the system serves as a transparent educational tool. Instead of treating AI filtering as an nontransparent "black box," it illustrates how probability scores work, how close an ambiguous email is to being flagged, and why certain security warnings appear.

---

## 3. The core variation ("Show One Clear Variation")
* **Variation dimension:** Threshold or human control 
* **How it is made visible in the artefact:**
  1. The user interface features an interactive slider controlling the binary decision threshold across a range from $0.10$ to $0.90$ (instead of a static, hardcoded $0.50$ default).
  2. As the user drags the slider, the classification verdict for the entered message or URL updates immediately between `[ ALLOWED / SAFE ]` and `[ BLOCKED / PHISHING ]`.
  3. The interface simultaneously displays dynamic metric indicators illustrating the operational consequence of that specific threshold level: a strict setting (e.g., $0.20$) visibly maximizes attack catch rates (Recall), whereas a permissive setting (e.g., $0.80$) minimizes false alarms on benign communication.
- **Expected insight**: Demonstrates that classification is not a binary absolute, but a continuous probability calibrated against operational risk tolerance and highlights the practical trade-off in automated safety systems: eliminating false negatives (letting zero phishing attempts leak through) unavoidably inflates false positives (blocking harmless work communication), illustrating why human-in-the-loop oversight is critical.

---

## 4. Technical architecture & technology baseline
* **Core model & mechanism:** 
   - **Architecture:** A feedforward Dense Neural Network implemented in Keras/TensorFlow, adhering to the binary classification architecture in _Deep Learning with Python_ (Chapter 4). It consists of stacked `Dense` layers with `ReLU` activations, terminating in a single unit with a `Sigmoid` activation function.
  - **Objective Function & Optimizer:** Trained using `binary_crossentropy` loss paired with the `RMSprop` or `Adam` optimizer (Chapter 2).
   - **Feature Representation:** Text/URL character or word sequence tokenization mapped into fixed-dimensional vectors using multi-hot encoding via Keras `TextVectorization(output_mode="multi_hot")`
- **Dataset / Data source:**
  - Publicly benchmarked corpus (e.g., Kaggle _Malicious URLs_ dataset or _SMS/Email Spam Collection_), containing labeled binary samples (`0 = Benign/Ham`, `1 = Malicious/Phishing`).
  - Preprocessed into clean training, validation, and holdout test splits (70% train / 15% validation / 15% test) with strict isolation to prevent data leakage (Chapter 5)
* **Interface / Technology stack:** 
  * **Backend & inference engine:** Python with TensorFlow/Keras and pandas/NumPy for vector operations.
  - **Front-end delivery:** A lightweight web application built with **Streamlit** or HTML/CSS/JavaScript with TensorFlow.js providing direct browser access.
  - **Interactive components:** Dynamic threshold slider widget (`0.10`–`0.90`), text input prompt, verdict status card (`ALLOWED` vs. `BLOCKED`), and dynamic metrics breakdown.
* **Execution environment:** Browser-based local web application

---

## 5. Sprint Execution Plan 
* **Sprint 1 (Orientation, brainstorming & exploration Plan):**
  * Confirm the group theme and align individual artifact ideas within the learning group.
  * Formulate the problem specification (binary classification on URLs/messages, metric goals).
  * Establish the core visible variation (decision threshold slider for human-in-the-loop control).
  * Structure and complete this exploration plan in Markdown.
  * Commit and push the plan to the GitLab repository.
  * Document the session in Portflow, present the direction to the coach for approval, and collect peer feedback
* **Sprint 2 (Implementation, interface development & evaluation):**
  * **Data pipeline (VS Code):** Download the benchmark dataset, inspect class balance, and set up strict train/validation/test splits to eliminate data leakage.
  * **Model training (TensorFlow/Keras):** Build the vectorization layer (`TextVectorization`) and train the binary classification Dense network using `binary_crossentropy`.
  * **Web application (Streamlit or HTML/CSS/JS):** Develop the browser-based interface featuring the text input box, live inference trigger, and the interactive threshold slider ($0.10$ to $0.90$)
  * **Operational trade-off integration:** Wire the slider to the output logic so moving the threshold dynamically updates the status between `[ ALLOWED ]` and `[ BLOCKED ]` while showing trade-off metrics.
  * **Final testing & portfolio delivery:** Evaluate edge cases, verify that the browser app runs locally via VS Code, and record final findings and screenshots in Portflow.

---
