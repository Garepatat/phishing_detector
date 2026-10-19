# %% [markdown]
# # Week 2: eerste werkend model
# Filmreviews classificeren als positief (1) of negatief (0), gebaseerd op DLWP hoofdstuk 4.
#
# Elke cel voer je uit met **Shift + Enter**. Begin bovenaan en ga cel voor cel naar beneden.

# %%
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb

# %% [markdown]
# ## 1. Data laden
# Alleen de 10.000 meest voorkomende woorden houden. Elke review is een lijst met woord-nummers.

# %%
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=10000)

print("Aantal trainingsreviews:", len(train_data))
print("Aantal testreviews:", len(test_data))
print("Eerste review (als getallen):", train_data[0][:20], "...")
print("Label van de eerste review:", train_labels[0])

# %% [markdown]
# ## 2. Data voorbereiden: multi-hot encoding
# Tekst wordt een vaste vector van 10.000 nullen en enen.

# %%
def vectorize_sequences(sequences, dimension=10000):
    results = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        for j in sequence:
            results[i, j] = 1.0
    return results


x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)
y_train = np.asarray(train_labels).astype("float32")
y_test = np.asarray(test_labels).astype("float32")

print("Vorm van x_train:", x_train.shape)  # (25000, 10000)

# %% [markdown]
# ## 3. Model bouwen
# 2 verborgen layers van 16 neuronen + 1 output-neuron.

# %%
model = keras.Sequential([
    layers.Dense(16, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid"),  # getal tussen 0 en 1 = kans dat de review positief is
])

# %% [markdown]
# ## 4. Compileren
# Loss, optimizer en metric kiezen.

# %%
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# %% [markdown]
# ## 5. Trainen
# 4 keer door alle data (epochs), steeds 512 reviews tegelijk (batch size).

# %%
model.fit(x_train, y_train, epochs=4, batch_size=512)

# %% [markdown]
# ## 6. Testen
# Op 25.000 reviews die het model nog nooit heeft gezien.

# %%
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"Test loss: {test_loss:.3f}")
print(f"Test accuracy: {test_accuracy:.3f}")

# %% [markdown]
# ## 7. Een paar voorspellingen bekijken

# %%
predictions = model.predict(x_test[:5])
for i, p in enumerate(predictions):
    echt = "positief" if y_test[i] == 1 else "negatief"
    print(f"Review {i}: model zegt {p[0]:.2f} kans op positief (echt: {echt})")