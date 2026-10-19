# Week 2: UI voor het review-model
# Een browser-app waarin je echte IMDB-reviews leest, zelf raadt of ze positief of negatief zijn,
# en daarna ziet wat het model (de AI) ervan vindt.
#
# Draaien:  py -V:3.12 -m pip install gradio matplotlib   en dan   py -V:3.12 week2_app.py

import random
import re

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb

NUM_WORDS = 10000

# ---------------------------------------------------------------
# 1. Data laden en voorbereiden (zelfde als week2_imdb.py)
# ---------------------------------------------------------------
print("Data laden...")
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=NUM_WORDS)
# Nog een keer laden, maar nu met alle woorden. Die versie gebruik ik alleen om de review als tekst te laten zien.
(_, _), (test_data_full, _) = imdb.load_data()

# Woordenboek: woord -> nummer. Keras schuift alle nummers 3 plekken op
# (0 = opvulling, 1 = begin van de review, 2 = onbekend woord).
word_index = imdb.get_word_index()
index_to_word = {number + 3: word for word, number in word_index.items()}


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

# ---------------------------------------------------------------
# 2. Model bouwen en trainen (zelfde als week2_imdb.py)
# ---------------------------------------------------------------
print("Model trainen...")
model = keras.Sequential([
    layers.Dense(16, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(x_train, y_train, epochs=4, batch_size=512, verbose=0)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
train_accuracy = history.history["accuracy"][-1]

# Alle voorspellingen in één keer uitrekenen, dan hoeft de app later niet te wachten.
test_predictions = model.predict(x_test, verbose=0)[:, 0]
wrong_indexes = [i for i in range(len(y_test)) if (test_predictions[i] > 0.5) != (y_test[i] == 1)]
print(f"Klaar. Test accuracy: {test_accuracy:.3f}")


# ---------------------------------------------------------------
# 3. Hulpfuncties
# ---------------------------------------------------------------
def review_to_text(index):
    """Zet een review (lijst met nummers) terug om naar leesbare tekst."""
    words = [index_to_word.get(number, "?") for number in test_data_full[index][1:]]
    text = " ".join(words)
    return text.replace("br br", "\n\n")


def label_to_text(label):
    return "👍 Positief" if label == 1 else "👎 Negatief"


def prediction_to_label(probability):
    """Geeft de kansen terug in het formaat dat gr.Label wil hebben."""
    return {"👍 Positief": float(probability), "👎 Negatief": float(1 - probability)}


def text_to_vector(text):
    """Zet een zelfgeschreven (Engelse) review om naar een multi-hot vector."""
    words = re.findall(r"[a-z']+", text.lower())
    vector = np.zeros((1, NUM_WORDS), dtype="float32")
    known, unknown = [], []
    for word in words:
        number = word_index.get(word)
        if number is not None and number + 3 < NUM_WORDS:
            vector[0, number + 3] = 1.0
            known.append(word)
        else:
            unknown.append(word)
    return vector, known, unknown


def score_text(score):
    return (
        f"### Scorebord\n"
        f"Jij: **{score['you']} / {score['rounds']}** goed  ·  "
        f"AI: **{score['ai']} / {score['rounds']}** goed"
    )


# ---------------------------------------------------------------
# 4. Functies achter de knoppen
# ---------------------------------------------------------------
def new_review(score):
    index = random.randrange(len(test_data_full))
    hidden = gr.update(visible=False)
    return index, review_to_text(index), hidden, hidden, hidden, gr.update(interactive=True), gr.update(interactive=True), score_text(score)


def make_guess(guess, index, score):
    real = int(y_test[index])
    probability = test_predictions[index]
    ai_guess = 1 if probability > 0.5 else 0

    score["rounds"] += 1
    score["you"] += int(guess == real)
    score["ai"] += int(ai_guess == real)

    you = "✅ Jij had het goed" if guess == real else "❌ Jij had het fout"
    ai = "✅ De AI had het goed" if ai_guess == real else "❌ De AI had het fout"
    result = f"## Het echte antwoord: {label_to_text(real)}\n{you}  ·  {ai}"

    disabled = gr.update(interactive=False)
    return (
        gr.update(value=result, visible=True),
        gr.update(value=prediction_to_label(probability), visible=True),
        gr.update(visible=True),
        disabled,
        disabled,
        score,
        score_text(score),
    )


def show_mistake():
    index = random.choice(wrong_indexes)
    probability = test_predictions[index]
    real = int(y_test[index])
    info = (
        f"**Echt antwoord:** {label_to_text(real)}  ·  "
        f"**De AI dacht:** {label_to_text(1 - real)} ({max(probability, 1 - probability):.0%} zeker)"
    )
    return review_to_text(index), info, prediction_to_label(probability)


def predict_own_review(text):
    if not text.strip():
        return None, "Typ eerst een review."
    vector, known, unknown = text_to_vector(text)
    probability = model.predict(vector, verbose=0)[0, 0]
    info = f"Het model kent **{len(known)}** van je woorden."
    if unknown:
        info += f" Onbekend (genegeerd): {', '.join(sorted(set(unknown)))}"
    return prediction_to_label(probability), info


def training_plot():
    epochs = range(1, len(history.history["loss"]) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.plot(epochs, history.history["loss"], "o-", label="Training loss")
    left.set_title("Loss per epoch (lager = beter)")
    left.set_xlabel("Epoch")
    left.set_xticks(list(epochs))
    left.legend()

    right.plot(epochs, history.history["accuracy"], "o-", label="Training accuracy")
    right.axhline(test_accuracy, color="orange", linestyle="--", label=f"Test accuracy ({test_accuracy:.1%})")
    right.set_title("Accuracy per epoch (hoger = beter)")
    right.set_xlabel("Epoch")
    right.set_xticks(list(epochs))
    right.legend()

    figure.tight_layout()
    return figure


# ---------------------------------------------------------------
# 5. De UI zelf
# ---------------------------------------------------------------
with gr.Blocks(title="Week 2: Review-classifier") as app:
    gr.Markdown("# 🎬 Is deze filmreview positief of negatief?")

    with gr.Tabs() as tabs:
        with gr.Tab("🏠 Home", id="home"):
            gr.Markdown(
                "## Hoi! 👋\n"
                "Op deze website kun je testen hoe goed een neural network filmreviews begrijpt. "
                "Het model leest een review en voorspelt of die **positief** of **negatief** is.\n\n"
                "### Wat probeer ik hiermee te bereiken?\n"
                "Mijn onderwerp is **overfitting**: hoe zorg je dat een model goed blijft presteren op nieuwe data, "
                "in plaats van alleen de trainingsdata uit het hoofd te leren? "
                "Dit model is mijn startpunt. In de komende weken laat ik zien wanneer het gaat overfitten en hoe je dat oplost.\n\n"
                "### Hoe werkt het model?\n"
                "- Het heeft **25.000 reviews** gelezen, steeds met het juiste antwoord erbij (positief of negatief).\n"
                f"- Daarna is het getest op **25.000 andere reviews** die het nog nooit had gezien. Daarvan had het **{test_accuracy:.1%}** goed.\n"
                "- Het model leest geen zinnen, maar kijkt alleen **welke woorden** in een review staan.\n\n"
                "### Wat kun je hier doen?"
            )
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**1. Raad zelf**\n\nLees een echte review, raad zelf en kijk of jij of de AI het beter weet.")
                    go_guess = gr.Button("Begin met raden", variant="primary")
                with gr.Column():
                    gr.Markdown("**2. Schrijf zelf een review**\n\nTyp je eigen review en kijk wat de AI ervan vindt.")
                    go_own = gr.Button("Schrijf een review")
                with gr.Column():
                    gr.Markdown("**3. Waar gaat de AI fout?**\n\nBekijk reviews waarbij het model zich vergist.")
                    go_mistake = gr.Button("Bekijk fouten")
                with gr.Column():
                    gr.Markdown("**4. Hoe heeft het model geleerd?**\n\nGrafieken van het trainen en het eerste teken van overfitting.")
                    go_training = gr.Button("Bekijk grafieken")

            # Een knop op de homepagina springt naar het juiste tabblad.
            go_guess.click(lambda: gr.Tabs(selected="guess"), None, tabs)
            go_own.click(lambda: gr.Tabs(selected="own"), None, tabs)
            go_mistake.click(lambda: gr.Tabs(selected="mistake"), None, tabs)
            go_training.click(lambda: gr.Tabs(selected="training"), None, tabs)

        with gr.Tab("1. Raad zelf", id="guess"):
            gr.Markdown("Lees de review, kies wat jij denkt en kijk daarna wat de AI zegt.")
            current_index = gr.State(0)
            score = gr.State({"rounds": 0, "you": 0, "ai": 0})

            scoreboard = gr.Markdown(score_text({"rounds": 0, "you": 0, "ai": 0}))
            review_box = gr.Textbox(label="Review", lines=10, interactive=False)
            with gr.Row():
                positive_button = gr.Button("👍 Positief", variant="primary")
                negative_button = gr.Button("👎 Negatief", variant="primary")
            result_box = gr.Markdown(visible=False)
            ai_heading = gr.Markdown("### Wat de AI denkt", visible=False)
            ai_label = gr.Label(label="Kans volgens de AI", visible=False)
            next_button = gr.Button("➡️ Volgende review")

            guess_outputs = [result_box, ai_label, ai_heading, positive_button, negative_button, score, scoreboard]
            new_outputs = [current_index, review_box, result_box, ai_label, ai_heading, positive_button, negative_button, scoreboard]

            positive_button.click(lambda i, s: make_guess(1, i, s), [current_index, score], guess_outputs)
            negative_button.click(lambda i, s: make_guess(0, i, s), [current_index, score], guess_outputs)
            next_button.click(new_review, score, new_outputs)
            app.load(new_review, score, new_outputs)

        with gr.Tab("2. Schrijf zelf een review", id="own"):
            gr.Markdown("Typ een review **in het Engels** (het model heeft alleen Engelse reviews gezien).")
            own_text = gr.Textbox(label="Jouw review", lines=4, placeholder="This movie was amazing, the acting was great...")
            own_button = gr.Button("Wat vindt de AI?", variant="primary")
            own_label = gr.Label(label="Kans volgens de AI")
            own_info = gr.Markdown()
            own_button.click(predict_own_review, own_text, [own_label, own_info])
            gr.Examples(
                ["This movie was amazing, the acting was great and I loved the story.",
                 "Boring and way too long. The worst film I have seen this year.",
                 "Not bad at all, I expected it to be terrible but it was actually good."],
                own_text,
            )

        with gr.Tab("3. Waar gaat de AI fout?", id="mistake"):
            gr.Markdown(
                f"Van de 25.000 testreviews zit de AI er bij **{len(wrong_indexes)}** naast. "
                "Klik om er eentje te bekijken. Snap jij waarom het model zich vergist?"
            )
            mistake_button = gr.Button("🔍 Toon een fout van de AI", variant="primary")
            mistake_text = gr.Textbox(label="Review", lines=10, interactive=False)
            mistake_info = gr.Markdown()
            mistake_label = gr.Label(label="Kans volgens de AI")
            mistake_button.click(show_mistake, None, [mistake_text, mistake_info, mistake_label])

        with gr.Tab("4. Hoe heeft het model geleerd?", id="training"):
            gr.Markdown(
                f"| | Accuracy |\n|---|---|\n"
                f"| Op de trainingsreviews (al gezien) | {train_accuracy:.1%} |\n"
                f"| Op de testreviews (nieuw) | {test_accuracy:.1%} |\n\n"
                f"Het model doet het **{(train_accuracy - test_accuracy) * 100:.1f} procentpunt** beter op reviews die het al kent. "
                "Dat verschil is het begin van overfitting, en daar gaat week 3 over."
            )
            gr.Plot(training_plot())

app.launch(inbrowser=True)