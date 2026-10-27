# Week 3: experimenten voor de presentatie
# 1. Hoeveel epochs zijn het beste? (feedback: "probeer 5 epochs")
# 2. Hoe goed is mijn neural network vergeleken met andere sentiment-methodes?
#
# Dit script draait een paar minuten en schrijft alles naar results.json.
# De app (week3_app.py) leest dat bestand en laat de resultaten zien.
#
# Draaien:  py -V:3.12 -m pip install scikit-learn   en dan   py -V:3.12 experiments.py

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb

NUM_WORDS = 10000
MAX_EPOCHS = 10
RUNS = 3  # elk experiment 3 keer, want de gewichten beginnen elke keer willekeurig

# ---------------------------------------------------------------
# Data laden (zelfde als week 2)
# ---------------------------------------------------------------
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=NUM_WORDS)
word_index = imdb.get_word_index()


def vectorize_sequences(sequences, dimension=NUM_WORDS):
    results = np.zeros((len(sequences), dimension), dtype="float32")
    for i, sequence in enumerate(sequences):
        for j in sequence:
            results[i, j] = 1.0
    return results


x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)
y_train = np.asarray(train_labels).astype("float32")
y_test = np.asarray(test_labels).astype("float32")


def build_model():
    model = keras.Sequential([
        layers.Dense(16, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ---------------------------------------------------------------
# Experiment 1: hoeveel epochs?
# Ik houd 10.000 trainingsreviews apart als validation set (zoals in het boek, hoofdstuk 4).
# Het model traint op de andere 15.000 en na elke epoch meet ik de accuracy op de validation set.
# De testset gebruik ik hier bewust NIET, anders kies ik het aantal epochs op basis van de toets.
# ---------------------------------------------------------------
print("Experiment 1: epochs vergelijken op de validation set...")
x_val, partial_x_train = x_train[:10000], x_train[10000:]
y_val, partial_y_train = y_train[:10000], y_train[10000:]

train_acc, val_acc, train_loss, val_loss = [], [], [], []
for run in range(RUNS):
    model = build_model()
    history = model.fit(partial_x_train, partial_y_train, epochs=MAX_EPOCHS, batch_size=512,
                        validation_data=(x_val, y_val), verbose=0)
    train_acc.append(history.history["accuracy"])
    val_acc.append(history.history["val_accuracy"])
    train_loss.append(history.history["loss"])
    val_loss.append(history.history["val_loss"])
    print(f"  run {run + 1}: beste validation accuracy {max(history.history['val_accuracy']):.3f}")

epochs_result = {
    "epochs": list(range(1, MAX_EPOCHS + 1)),
    "train_accuracy": np.mean(train_acc, axis=0).tolist(),
    "val_accuracy": np.mean(val_acc, axis=0).tolist(),
    "train_loss": np.mean(train_loss, axis=0).tolist(),
    "val_loss": np.mean(val_loss, axis=0).tolist(),
}
best_epochs = int(np.argmax(epochs_result["val_accuracy"]) + 1)
epochs_result["best_epochs"] = best_epochs
print(f"  Beste aantal epochs volgens de validation set: {best_epochs}")

# 4 en 5 epochs (en het beste aantal) nog eens trainen op ALLE trainingsdata en testen op de testset.
final_tests = {}
for epochs in sorted({4, 5, best_epochs}):
    scores = []
    for run in range(RUNS):
        model = build_model()
        model.fit(x_train, y_train, epochs=epochs, batch_size=512, verbose=0)
        scores.append(model.evaluate(x_test, y_test, verbose=0)[1])
    final_tests[str(epochs)] = {"mean": float(np.mean(scores)), "runs": [float(s) for s in scores]}
    print(f"  {epochs} epochs op de testset: {np.mean(scores):.3f} (gemiddeld over {RUNS} runs)")
epochs_result["test_accuracy"] = final_tests


# ---------------------------------------------------------------
# Experiment 2: andere methodes voor sentiment detection
# Alle methodes krijgen dezelfde data en worden getest op dezelfde 25.000 testreviews.
# ---------------------------------------------------------------
print("Experiment 2: methodes vergelijken...")
methods = []


def add_method(name, kind, explanation, accuracy, seconds):
    methods.append({"name": name, "kind": kind, "explanation": explanation,
                    "accuracy": float(accuracy), "train_seconds": None if seconds is None else round(seconds, 1)})
    print(f"  {name}: {accuracy:.3f}")


# a) Gokken: altijd "positief" zeggen. Dit is de ondergrens (common-sense baseline).
add_method("Always say 'positive'", "Baseline",
           "Ignores the review completely. Any real method must beat this.",
           np.mean(y_test == 1), 0)

# b) Woordenlijst: tel positieve en negatieve woorden. Geen machine learning, ik heb de lijst zelf gemaakt.
POSITIVE_WORDS = ["good", "great", "excellent", "amazing", "wonderful", "best", "love", "loved", "beautiful",
                  "perfect", "brilliant", "enjoyed", "fantastic", "favorite", "superb", "fun", "recommend"]
NEGATIVE_WORDS = ["bad", "worst", "awful", "terrible", "boring", "waste", "poor", "horrible", "stupid",
                  "dull", "worse", "disappointing", "disappointed", "mess", "lame", "annoying", "pointless"]
pos_ids = [word_index[w] + 3 for w in POSITIVE_WORDS]
neg_ids = [word_index[w] + 3 for w in NEGATIVE_WORDS]
start = time.time()
lexicon_score = x_test[:, pos_ids].sum(axis=1) - x_test[:, neg_ids].sum(axis=1)
lexicon_prediction = (lexicon_score >= 0).astype("float32")
add_method("Word list (count good vs bad words)", "Rules, no learning",
           f"A hand-made list of {len(POSITIVE_WORDS)} positive and {len(NEGATIVE_WORDS)} negative words. "
           "More positive words = positive review.",
           np.mean(lexicon_prediction == y_test), time.time() - start)

# c) Naive Bayes: klassieke machine learning, telt per woord hoe vaak het in positieve en negatieve reviews staat.
start = time.time()
naive_bayes = BernoulliNB().fit(x_train, y_train)
add_method("Naive Bayes", "Classic machine learning",
           "Counts for every word how often it appears in positive and negative reviews, and combines those odds.",
           naive_bayes.score(x_test, y_test), time.time() - start)

# d) Logistic regression: één gewicht per woord, geen verborgen layers. Eigenlijk een neural network met 1 neuron.
start = time.time()
logistic = LogisticRegression(max_iter=1000, C=0.1).fit(x_train, y_train)
add_method("Logistic regression", "Classic machine learning",
           "One weight per word, then add everything up. Like a neural network with only 1 neuron.",
           logistic.score(x_test, y_test), time.time() - start)

# e) Mijn neural network (4 en 5 epochs, en het beste aantal), uit experiment 1.
for epochs in sorted(final_tests, key=int):
    add_method(f"My neural network ({epochs} epochs)", "Deep learning",
               "2 hidden layers of 16 neurons. Can learn combinations of words.",
               final_tests[epochs]["mean"], None)

with open("results.json", "w") as file:
    json.dump({"epochs": epochs_result, "methods": methods}, file, indent=2)
print("Klaar! Resultaten opgeslagen in results.json")
