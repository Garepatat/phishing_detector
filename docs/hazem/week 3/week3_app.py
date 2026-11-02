# Week 3: eindversie van de app voor de presentatie
# Een Engelstalige website waarin je ziet wat het model doet, waarom het een woord belangrijk vindt,
# waarom het soms fout gaat, hoeveel epochs het beste is en hoe het scoort tegen andere methodes.
#
# Eerst één keer:  py -V:3.12 experiments.py   (maakt results.json)
# Daarna:          py -V:3.12 week3_app.py

import json
import os
import random
import re

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb

NUM_WORDS = 10000
WORD_COLORS = {"positive": "#22c55e", "negative": "#ef4444"}
HERE = os.path.dirname(os.path.abspath(__file__))

# Resultaten van experiments.py (als dat script al gedraaid heeft).
results_path = os.path.join(HERE, "results.json")
results = json.load(open(results_path)) if os.path.exists(results_path) else None
# Het aantal epochs kies ik met de validation set uit experiments.py (feedback: "probeer 5 epochs").
EPOCHS = results["epochs"]["best_epochs"] if results else 3

# ---------------------------------------------------------------
# 1. Data laden en voorbereiden
# ---------------------------------------------------------------
print("Loading data...")
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=NUM_WORDS)
# Nog een keer laden met alle woorden, alleen om reviews als tekst te laten zien.
(train_data_full, _), (test_data_full, _) = imdb.load_data()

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

# Per woord tellen: in hoeveel trainingsreviews staat het, en hoeveel daarvan zijn positief?
# Dit is precies de informatie waar het model van leert.
reviews_with_word = x_train.sum(axis=0)
positive_reviews_with_word = y_train @ x_train

# ---------------------------------------------------------------
# 2. Model bouwen en trainen
# ---------------------------------------------------------------
print(f"Training model ({EPOCHS} epochs)...")
model = keras.Sequential([
    layers.Dense(16, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=512, verbose=0)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
train_accuracy = history.history["accuracy"][-1]

test_predictions = model.predict(x_test, verbose=0)[:, 0]
wrong_indexes = [i for i in range(len(y_test)) if (test_predictions[i] > 0.5) != (y_test[i] == 1)]

print(f"Ready. Test accuracy: {test_accuracy:.3f}")


# ---------------------------------------------------------------
# 3. Hulpfuncties: tekst
# ---------------------------------------------------------------
def review_to_text(sequence):
    """Zet een review (lijst met nummers) terug om naar leesbare tekst."""
    words = [index_to_word.get(number, "?") for number in sequence[1:]]
    return " ".join(words).replace("br br", "\n\n")


def label_to_text(label):
    return "👍 Positive" if label == 1 else "👎 Negative"


def prediction_to_label(probability):
    return {"👍 Positive": float(probability), "👎 Negative": float(1 - probability)}


def review_words(index):
    """Woorden van een testreview, met het nummer dat het model gebruikt (None = woord onbekend voor het model)."""
    pairs = []
    for number in test_data_full[index][1:]:
        word = index_to_word.get(number, "?")
        if word != "br":
            pairs.append((word, number if number < NUM_WORDS else None))
    return pairs


def text_words(text):
    """Hetzelfde, maar voor een zelfgeschreven review."""
    pairs = []
    for word in re.findall(r"[A-Za-z']+", text):
        number = word_index.get(word.lower())
        known = number is not None and number + 3 < NUM_WORDS
        pairs.append((word, number + 3 if known else None))
    return pairs


def words_to_vector(pairs):
    vector = np.zeros((1, NUM_WORDS), dtype="float32")
    for _, number in pairs:
        if number is not None:
            vector[0, number] = 1.0
    return vector


# ---------------------------------------------------------------
# 4. Hulpfuncties: waarom telt een woord mee? (feedback punt 2)
# ---------------------------------------------------------------
def word_stats(number):
    """In hoeveel trainingsreviews staat dit woord, en welk deel daarvan is positief?"""
    total = int(reviews_with_word[number])
    positive = int(positive_reviews_with_word[number])
    return total, positive, (positive / total if total else 0.5)


def word_story(number):
    """Eén zin die uitlegt waarom het model dit woord positief of negatief vindt."""
    total, positive, share = word_stats(number)
    if total < 50:
        return f"⚠️ rare: only in {total} training reviews, so the model may have memorised it (overfitting)"
    if share >= 0.65:
        return f"in {total:,} training reviews, {share:.0%} of them positive"
    if share <= 0.35:
        return f"in {total:,} training reviews, {1 - share:.0%} of them negative"
    return f"in {total:,} training reviews, about 50/50, so it says little on its own"


def to_score(probability):
    """Zet een kans om naar een score zonder grenzen (logit). Dan zie je ook bij 99,9% zeker nog verschil."""
    probability = np.clip(probability, 1e-7, 1 - 1e-7)
    return np.log(probability / (1 - probability))


def word_effects(vector):
    """Occlusion: haal elk woord één voor één weg en kijk hoeveel de voorspelling verandert."""
    numbers = np.nonzero(vector[0])[0]
    copies = np.repeat(vector, len(numbers), axis=0)
    for row, number in enumerate(numbers):
        copies[row, number] = 0.0
    with_all_words = to_score(model.predict(vector, verbose=0)[0, 0])
    without_word = to_score(model.predict(copies, verbose=0, batch_size=512)[:, 0])
    return {int(number): float(with_all_words - without) for number, without in zip(numbers, without_word)}


def explain(vector, pairs):
    """De review met gekleurde woorden + tabellen met de belangrijkste woorden en waarom ze meetellen."""
    effects = word_effects(vector)
    biggest = max([abs(effect) for effect in effects.values()] + [1e-9])

    ranked = sorted(effects.items(), key=lambda item: item[1])
    most_negative = [(n, e) for n, e in ranked[:10] if e < -biggest * 0.1]
    most_positive = [(n, e) for n, e in reversed(ranked[-10:]) if e > biggest * 0.1]

    colored = {n: "positive" for n, e in most_positive}
    colored.update({n: "negative" for n, e in most_negative})
    highlighted = [(word + " ", colored.get(number)) for word, number in pairs]

    def rows(found, square):
        lines = [f"| **{index_to_word[n]}** | {square * round(abs(e) / biggest * 10)} {abs(e) / biggest * 100:.0f} | {word_story(n)} |"
                 for n, e in found[:5]]
        return "\n".join(lines) or "| (none) | | |"

    header = "| Word | Influence | Why? (what the model saw during training) |\n|---|---|---|\n"
    table = (
        "**Words that pushed towards 👍 positive**\n\n" + header + rows(most_positive, "🟩") +
        "\n\n**Words that pushed towards 👎 negative**\n\n" + header + rows(most_negative, "🟥") +
        "\n\n*Influence: strongest word = 100, measured by removing each word and predicting again. "
        "The model never got a list of good or bad words. It learned them only from how often each word "
        "appears in positive and negative training reviews.*"
    )
    return highlighted, table, effects


# ---------------------------------------------------------------
# 5. Hulpfuncties: waarom gaat de AI fout? (feedback punt 1)
# ---------------------------------------------------------------
NEGATIONS = {"not", "no", "never", "isn't", "wasn't", "don't", "doesn't", "didn't", "nothing", "hardly", "without"}
CONTRASTS = {"but", "however", "although", "though", "yet"}


def strong_word(number):
    total, _, share = word_stats(number)
    return total >= 100 and (share >= 0.65 or share <= 0.35)


def find_negations(pairs):
    """Zoekt combinaties als 'not bad' of 'never boring': een ontkenning vlak voor een sterk woord."""
    found = []
    for i, (word, _) in enumerate(pairs):
        if word.lower() in NEGATIONS:
            for next_word, number in pairs[i + 1:i + 3]:
                if number is not None and strong_word(number):
                    found.append(f"'{word.lower()} {next_word.lower()}'")
                    break
    return sorted(set(found))


def why_wrong(index, effects):
    """Zoekt de meest waarschijnlijke redenen waarom het model deze review fout had."""
    real = int(y_test[index])
    probability = test_predictions[index]
    pairs = review_words(index)
    words = [word for word, _ in pairs]
    reasons = []

    # a) Ontkenning: "not bad", "never boring". Het model ziet geen volgorde, dus "not bad" = "bad".
    negated = find_negations(pairs)
    if negated:
        reasons.append(
            f"**Negation.** The review says {', '.join(negated[:5])}. "
            "The model only sees *which* words appear, not their order, so 'not bad' looks the same as 'bad'."
        )

    # b) Gemengde review: veel "but" / "however".
    contrasts = sum(word in CONTRASTS for word in words)
    if contrasts >= 3:
        reasons.append(
            f"**Mixed opinion.** The writer uses words like 'but' and 'however' {contrasts} times, "
            "so the review contains both praise and criticism. The model just adds all words up."
        )

    # c) Woorden die de verkeerde kant op duwden.
    wrong_way = sorted(
        [(n, e) for n, e in effects.items() if (e < 0 if real == 1 else e > 0)],
        key=lambda item: -abs(item[1]),
    )[:8]
    misleading = [n for n, _ in wrong_way if not strong_word(n)]
    real_opinion = [n for n, _ in wrong_way if strong_word(n)]
    if misleading:
        listed = ", ".join(f"'{index_to_word[n]}' ({word_story(n)})" for n in misleading[:3])
        reasons.append(
            f"**Misleading words.** These pushed the AI the wrong way, but they say nothing about the film: {listed}. "
            "The model learned them by accident from the training data. That is a form of **overfitting**."
        )
    if real_opinion:
        side = "negative" if real == 1 else "positive"
        listed = ", ".join(f"'{index_to_word[n]}'" for n in real_opinion[:4])
        reasons.append(
            f"**Words that usually mean {side}.** The review uses {listed}. Normally that means {side}, "
            "but here the writer might use them about the plot, other films or one small part."
        )

    # d) Veel woorden die het model niet kent.
    unknown = sum(number is None for _, number in pairs) / max(len(pairs), 1)
    if unknown > 0.15:
        reasons.append(
            f"**Unknown words.** {unknown:.0%} of the words are not in the model's vocabulary "
            "(only the 10,000 most common words), so the model ignores them."
        )

    # e) Lange review: vooral samenvatting van het verhaal.
    if len(words) > 500:
        reasons.append(
            f"**Long review ({len(words)} words).** A lot of it is probably plot description, "
            "which hides the writer's actual opinion."
        )

    confidence = max(probability, 1 - probability)
    if confidence < 0.65:
        reasons.insert(0, f"**Close call.** The AI was only {confidence:.0%} sure, the words for both sides were almost balanced.")
    if not reasons:
        reasons.append("No clear pattern found: the positive and negative words almost cancelled each other out.")
    return "### 🤔 Why did the AI get this wrong?\n\n" + "\n\n".join(f"- {reason}" for reason in reasons)


def score_text(score):
    return (f"### Scoreboard\nYou: **{score['you']} / {score['rounds']}** correct  ·  "
            f"AI: **{score['ai']} / {score['rounds']}** correct")


# ---------------------------------------------------------------
# 6. Functies achter de knoppen
# ---------------------------------------------------------------
def new_review(score):
    index = random.randrange(len(test_data_full))
    hidden = gr.update(visible=False)
    return (index, review_to_text(test_data_full[index]), hidden, hidden, hidden, hidden, hidden, hidden,
            gr.update(interactive=True), gr.update(interactive=True), score_text(score))


def make_guess(guess, index, score):
    real = int(y_test[index])
    probability = test_predictions[index]
    ai_guess = 1 if probability > 0.5 else 0

    score["rounds"] += 1
    score["you"] += int(guess == real)
    score["ai"] += int(ai_guess == real)

    you = "✅ You were right" if guess == real else "❌ You were wrong"
    ai = "✅ The AI was right" if ai_guess == real else "❌ The AI was wrong"
    result = f"## The real answer: {label_to_text(real)}\n{you}  ·  {ai}"

    highlighted, table, effects = explain(x_test[index:index + 1], review_words(index))
    wrong = why_wrong(index, effects) if ai_guess != real else ""

    disabled = gr.update(interactive=False)
    return (
        gr.update(value=result, visible=True),
        gr.update(value=prediction_to_label(probability), visible=True),
        gr.update(visible=True),
        gr.update(value=highlighted, visible=True),
        gr.update(value=table, visible=True),
        gr.update(value=wrong, visible=bool(wrong)),
        disabled,
        disabled,
        score,
        score_text(score),
    )


def show_mistake():
    index = random.choice(wrong_indexes)
    probability = test_predictions[index]
    real = int(y_test[index])
    info = (f"**Real answer:** {label_to_text(real)}  ·  "
            f"**The AI thought:** {label_to_text(1 - real)} ({max(probability, 1 - probability):.0%} sure)")
    highlighted, table, effects = explain(x_test[index:index + 1], review_words(index))
    return review_to_text(test_data_full[index]), info, why_wrong(index, effects), prediction_to_label(probability), highlighted, table


def predict_own_review(text):
    if not text.strip():
        return None, "Type a review first.", None, ""
    pairs = text_words(text)
    vector = words_to_vector(pairs)
    probability = model.predict(vector, verbose=0)[0, 0]
    unknown = sorted({word.lower() for word, number in pairs if number is None})
    info = f"The model knows **{sum(number is not None for _, number in pairs)}** of your words."
    if unknown:
        info += f" Unknown (ignored): {', '.join(unknown)}"
    negated = find_negations(pairs)
    if negated:
        info += (f"\n\n⚠️ **Watch out:** you wrote {', '.join(negated)}. The model ignores word order, "
                 "so it reads 'not bad' as 'bad'. This is one of its biggest weaknesses.")
    highlighted, table, _ = explain(vector, pairs)
    return prediction_to_label(probability), info, highlighted, table


def explore_word(word):
    """Woordverkenner: alles wat het model over één woord weet."""
    word = word.strip().lower()
    number = word_index.get(word)
    if not word:
        return "Type a word first.", None
    if number is None or number + 3 >= NUM_WORDS:
        return f"The model does not know **'{word}'**. It only knows the 10,000 most common words, so it ignores this word.", None
    number += 3
    total, positive, share = word_stats(number)

    # Wat zegt het model als de review ALLEEN uit dit woord bestaat?
    alone = np.zeros((1, NUM_WORDS), dtype="float32")
    alone[0, number] = 1.0
    alone_probability = model.predict(alone, verbose=0)[0, 0]

    # Drie voorbeelden uit de trainingsdata, met wat tekst eromheen.
    examples = []
    for review, label in zip(train_data_full, train_labels):
        if number in review:
            words = [index_to_word.get(n, "?") for n in review[1:]]
            position = words.index(word)
            snippet = " ".join(words[max(0, position - 10):position + 11]).replace(word, f"**{word}**", 1)
            examples.append(f"- {label_to_text(label)}: \"...{snippet}...\"")
        if len(examples) == 3:
            break

    text = (
        f"## '{word}'\n"
        f"- Appears in **{total:,}** of the 25,000 training reviews\n"
        f"- **{positive:,}** of those were positive ({share:.0%}), **{total - positive:,}** negative ({1 - share:.0%})\n"
        f"- {word_story(number).capitalize()}\n"
        f"- A review with *only* this word: the model says **{alone_probability:.0%} positive**\n\n"
        "**Why does this matter?** The model never got a dictionary of good and bad words. "
        "It learned that this word is positive or negative purely from these counts. "
        "Rare words or words that are only positive by coincidence (like names) can fool it.\n\n"
        "**Examples from the training data:**\n" + "\n".join(examples)
    )
    return text, prediction_to_label(share)


# ---------------------------------------------------------------
# 7. Grafieken
# ---------------------------------------------------------------
def epochs_plot():
    data = results["epochs"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(data["epochs"], data["train_loss"], "o-", label="Training loss")
    left.plot(data["epochs"], data["val_loss"], "o-", label="Validation loss")
    left.set_title("Loss per epoch (lower = better)")
    right.plot(data["epochs"], data["train_accuracy"], "o-", label="Training accuracy")
    right.plot(data["epochs"], data["val_accuracy"], "o-", label="Validation accuracy")
    right.axvline(data["best_epochs"], color="gray", linestyle="--", label=f"Best: {data['best_epochs']} epochs")
    right.set_title("Accuracy per epoch (higher = better)")
    for axis in (left, right):
        axis.set_xlabel("Epoch")
        axis.set_xticks(data["epochs"])
        axis.legend()
    figure.tight_layout()
    return figure


def methods_plot():
    methods = results["methods"]
    figure, axis = plt.subplots(figsize=(10, 4))
    names = [m["name"] for m in methods]
    scores = [m["accuracy"] * 100 for m in methods]
    colors = ["#f97316" if m["name"].startswith("My") else "#94a3b8" for m in methods]
    bars = axis.barh(names, scores, color=colors)
    axis.bar_label(bars, labels=[f"{s:.1f}%" for s in scores], padding=4)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Accuracy on 25,000 test reviews (%)")
    axis.invert_yaxis()
    figure.tight_layout()
    return figure


def epochs_text():
    data = results["epochs"]
    tests = data["test_accuracy"]
    rows = "\n".join(f"| {epochs} | {value['mean']:.1%} |" for epochs, value in sorted(tests.items(), key=lambda item: int(item[0])))
    return (
        "### Does 5 epochs work better than 4?\n"
        "I trained the model for 10 epochs and measured after every epoch. To choose the number of epochs fairly, "
        "I kept **10,000 training reviews apart as a validation set**. The test set is only used at the very end.\n\n"
        f"- The **training** accuracy keeps going up (the model memorises the training reviews).\n"
        f"- The **validation** accuracy is highest after **{data['best_epochs']} epochs**, then it slowly goes down. "
        "From that point on the model is **overfitting**.\n\n"
        "**Final test (trained on all 25,000 reviews, average of 3 runs):**\n\n"
        "| Epochs | Test accuracy |\n|---|---|\n" + rows +
        f"\n\n**Answer:** 5 epochs is {'better' if tests['5']['mean'] > tests['4']['mean'] else 'not better'} than 4 "
        f"({tests['5']['mean']:.1%} vs {tests['4']['mean']:.1%}). Training longer makes the model better at its "
        "training reviews but worse at new reviews. That is overfitting, so the app uses "
        f"**{data['best_epochs']} epochs**."
    )


def methods_text():
    rows = "\n".join(
        f"| {'**' + m['name'] + '**' if m['name'].startswith('My') else m['name']} | {m['kind']} | {m['accuracy']:.1%} | {m['explanation']} |"
        for m in results["methods"]
    )
    return (
        "### How does my model compare to other ways of detecting sentiment?\n"
        "Every method gets the same reviews and is tested on the same 25,000 test reviews.\n\n"
        "| Method | Type | Accuracy | How it works |\n|---|---|---|---|\n" + rows +
        "\n\n**What I learned:**\n"
        "- A hand-made word list is much worse than learning from data: people describe films in too many ways.\n"
        "- Classic machine learning (logistic regression, Naive Bayes) gets close to my neural network. "
        "On bag-of-words data, deep learning only adds a little.\n"
        "- All these methods only look at *which* words appear. Models that read word order "
        "(like transformers such as BERT) can understand 'not good', but are much bigger and harder to explain."
    )


# ---------------------------------------------------------------
# 8. De website
# ---------------------------------------------------------------
NO_RESULTS = "⚠️ No results yet. Stop the app, run `py -V:3.12 experiments.py` once, and start the app again."

with gr.Blocks(title="Sentiment detection: movie reviews") as app:
    gr.Markdown("# 🎬 Is this movie review positive or negative?")

    with gr.Tabs() as tabs:
        with gr.Tab("🏠 Home", id="home"):
            gr.Markdown(
                "## Hi! 👋\n"
                "This website shows how a neural network detects the **sentiment** of movie reviews: "
                "is the writer positive or negative about the film?\n\n"
                "### What am I trying to find out?\n"
                "My topic is **overfitting**: how do you make sure a model keeps working on *new* data, "
                "instead of just memorising its training data?\n\n"
                "### Why this approach?\n"
                "- I started with no deep learning experience, so I followed the IMDB example from "
                "*Deep Learning with Python* (chapter 4): a small, fast model that you can fully understand.\n"
                "- The model looks at **which words** appear in a review (bag of words). That makes it easy to "
                "**explain** why it chose an answer, which is important for responsible AI.\n"
                "- It overfits quickly, which makes it perfect for studying overfitting.\n\n"
                "### How does the model work?\n"
                "- It read **25,000 reviews**, each with the right answer (positive or negative).\n"
                f"- It trained for **{EPOCHS} epochs** (chosen with a validation set, see tab 5).\n"
                f"- Then it was tested on **25,000 other reviews** it had never seen: **{test_accuracy:.1%}** correct.\n"
                "- It only knows the **10,000 most common words** and ignores word order.\n\n"
                "### What can you do here?"
            )
            pages = [
                ("1. Guess", "Read a real review, guess, and compare with the AI. See which words decided it.", "guess"),
                ("2. Write your own", "Type your own review and see what the AI thinks, word by word.", "own"),
                ("3. Mistakes", "See where the AI goes wrong, and why.", "mistake"),
                ("4. Word explorer", "Look up any word and see why the model thinks it is positive or negative.", "word"),
                ("5. Epochs", "Does training longer help? Where does overfitting start?", "epochs"),
                ("6. Other methods", "How does my model compare to other sentiment methods?", "methods"),
            ]
            for row_start in (0, 2, 4):
                with gr.Row():
                    for title, description, tab_id in pages[row_start:row_start + 2]:
                        with gr.Column():
                            gr.Markdown(f"**{title}**\n\n{description}")
                            button = gr.Button(f"Open {title[3:]}", variant="primary" if tab_id == "guess" else "secondary")
                            button.click(lambda tab_id=tab_id: gr.Tabs(selected=tab_id), None, tabs)

        with gr.Tab("1. Guess", id="guess"):
            gr.Markdown("Read the review, choose what you think, then see what the AI says.")
            current_index = gr.State(0)
            score = gr.State({"rounds": 0, "you": 0, "ai": 0})

            scoreboard = gr.Markdown(score_text({"rounds": 0, "you": 0, "ai": 0}))
            review_box = gr.Textbox(label="Review", lines=10, interactive=False)
            with gr.Row():
                positive_button = gr.Button("👍 Positive", variant="primary")
                negative_button = gr.Button("👎 Negative", variant="primary")
            result_box = gr.Markdown(visible=False)
            ai_heading = gr.Markdown("### What the AI thinks", visible=False)
            ai_label = gr.Label(label="AI confidence", visible=False)
            ai_wrong = gr.Markdown(visible=False)
            ai_why = gr.HighlightedText(
                label="How did the AI decide? Green = pushed towards positive, red = towards negative",
                color_map=WORD_COLORS, show_inline_category=False, visible=False,
            )
            ai_top_words = gr.Markdown(visible=False)
            next_button = gr.Button("➡️ Next review")

            guess_outputs = [result_box, ai_label, ai_heading, ai_why, ai_top_words, ai_wrong,
                             positive_button, negative_button, score, scoreboard]
            new_outputs = [current_index, review_box, result_box, ai_label, ai_heading, ai_why, ai_top_words, ai_wrong,
                           positive_button, negative_button, scoreboard]

            positive_button.click(lambda i, s: make_guess(1, i, s), [current_index, score], guess_outputs)
            negative_button.click(lambda i, s: make_guess(0, i, s), [current_index, score], guess_outputs)
            next_button.click(new_review, score, new_outputs)
            app.load(new_review, score, new_outputs)

        with gr.Tab("2. Write your own", id="own"):
            gr.Markdown("Type a review **in English** (the model has only seen English reviews).")
            own_text = gr.Textbox(label="Your review", lines=4, placeholder="This movie was amazing, the acting was great...")
            own_button = gr.Button("What does the AI think?", variant="primary")
            own_label = gr.Label(label="AI confidence")
            own_info = gr.Markdown()
            own_why = gr.HighlightedText(label="How did the AI decide? Green = positive, red = negative",
                                         color_map=WORD_COLORS, show_inline_category=False)
            own_top_words = gr.Markdown()
            own_button.click(predict_own_review, own_text, [own_label, own_info, own_why, own_top_words])
            gr.Examples(
                ["This movie was amazing, the acting was great and I loved the story.",
                 "Boring and way too long. The worst film I have seen this year.",
                 "Not bad at all, I expected it to be terrible but it was actually good."],
                own_text,
            )

        with gr.Tab("3. Mistakes", id="mistake"):
            gr.Markdown(
                f"The AI gets **{len(wrong_indexes):,}** of the 25,000 test reviews wrong. "
                "Click to see one, together with the most likely reasons."
            )
            mistake_button = gr.Button("🔍 Show a mistake", variant="primary")
            mistake_text = gr.Textbox(label="Review", lines=10, interactive=False)
            mistake_info = gr.Markdown()
            mistake_reasons = gr.Markdown()
            mistake_label = gr.Label(label="AI confidence")
            mistake_why = gr.HighlightedText(label="How did the AI decide? Green = positive, red = negative",
                                             color_map=WORD_COLORS, show_inline_category=False)
            mistake_top_words = gr.Markdown()
            mistake_button.click(show_mistake, None,
                                 [mistake_text, mistake_info, mistake_reasons, mistake_label, mistake_why, mistake_top_words])

        with gr.Tab("4. Word explorer", id="word"):
            gr.Markdown("Type one word to see what the model learned about it, and why.")
            word_text = gr.Textbox(label="Word", placeholder="e.g. boring, brilliant, olivia, dvd")
            word_button = gr.Button("Explore", variant="primary")
            word_label = gr.Label(label="Share of training reviews with this word")
            word_info = gr.Markdown()
            word_button.click(explore_word, word_text, [word_info, word_label])
            word_text.submit(explore_word, word_text, [word_info, word_label])
            gr.Examples(["boring", "brilliant", "waste", "dvd", "olivia", "not"], word_text)

        with gr.Tab("5. Epochs", id="epochs"):
            if results:
                gr.Markdown(epochs_text())
                gr.Plot(epochs_plot())
            else:
                gr.Markdown(NO_RESULTS)

        with gr.Tab("6. Other methods", id="methods"):
            if results:
                gr.Markdown(methods_text())
                gr.Plot(methods_plot())
            else:
                gr.Markdown(NO_RESULTS)

app.launch(inbrowser=True)
