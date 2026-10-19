
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. MNIST dataset laden
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Pixels omzetten naar waarden tussen 0 en 1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Resultaten bewaren
resultaten = {}

# 2. Trainen met 3 en 10 epochs
for epochs in [3, 10]:
    print(f"\nModel trainen met {epochs} epochs...")

    # Zelfde startpunt voor een eerlijke vergelijking
    tf.keras.utils.set_random_seed(42)

    # Simpel neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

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

    # 4. Model testen
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, verbose=0
    )

    train_accuracy = history.history["accuracy"][-1]
    val_accuracy = history.history["val_accuracy"][-1]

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
