
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. MNIST dataset laden
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Pixels normaliseren tussen 0 en 1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Resultaten en trainingsgeschiedenis bewaren
resultaten = {}
histories = {}

# 2. Model trainen met 3 en 10 epochs
for epochs in [3, 10]:
    print(f"\nModel trainen met {epochs} epochs...")

    # Zelfde willekeurige startwaarden
    tf.keras.utils.set_random_seed(42)

    # Simpel neural network maken
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    # Model voorbereiden op training
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 3. Model trainen
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        validation_split=0.1
    )

    # Trainingsgeschiedenis opslaan
    histories[epochs] = history

    # 4. Model testen
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, verbose=0
    )

    # Laatste training en validation accuracy ophalen
    train_accuracy = history.history["accuracy"][-1]
    val_accuracy = history.history["val_accuracy"][-1]

    # Resultaten bewaren
    resultaten[epochs] = {
        "train": train_accuracy,
        "validation": val_accuracy,
        "test": test_accuracy
    }

    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Validation accuracy: {val_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")


# 5. Resultaten vergelijken
print("\n--- VERGELIJKING ---")

for epochs, scores in resultaten.items():
    print(f"\n{epochs} epochs:")
    print(f"Training: {scores['train']:.2%}")
    print(f"Validation: {scores['validation']:.2%}")
    print(f"Test: {scores['test']:.2%}")


# 6. Vijf cijfers voorspellen (model met 10 epochs)
voorspellingen = model.predict(x_test[:5], verbose=0)

for i in range(5):
    voorspeld = voorspellingen[i].argmax()
    echt = y_test[i]

    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Voorspeld: {voorspeld} | Echt: {echt}")
    plt.axis("off")
    plt.show()


# 7. Grafiek 1: Training en Validation Accuracy

history_10 = histories[10]

epochs_lijst = range(1, 11)

plt.figure(figsize=(8, 5))

plt.plot(
    epochs_lijst,
    history_10.history["accuracy"],
    label="Training Accuracy",
    marker="o"
)

plt.plot(
    epochs_lijst,
    history_10.history["val_accuracy"],
    label="Validation Accuracy",
    marker="o"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.xticks(epochs_lijst)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# 8. Grafiek 2: Training en Validation Loss

plt.figure(figsize=(8, 5))

plt.plot(
    epochs_lijst,
    history_10.history["loss"],
    label="Training Loss",
    marker="o"
)

plt.plot(
    epochs_lijst,
    history_10.history["val_loss"],
    label="Validation Loss",
    marker="o"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.xticks(epochs_lijst)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# 9. Overfitting controleren

beste_epoch = (
    history_10.history["val_loss"].index(
        min(history_10.history["val_loss"])
    ) + 1
)

print("\n--- OVERFITTING ANALYSE ---")
print(f"Laagste validation loss bij epoch: {beste_epoch}")

print(
    "Vergelijk de training en validation grafieken "
    "om te zien of overfitting ontstaat."
)
