# Uitleg van de code: week2_imdb.py

Ik heb nog nooit in Python geprogrammeerd. Daarom heb ik AI gevraagd om alles 1 voor 1 uit te leggen van [`week2_imdb.py`](week2_imdb.py): wat hij doet, waarom hij er staat en welke Python-regels erbij horen.

---

## Eerst: de basisregels van Python

- **Python leest van boven naar beneden**, regel voor regel.
- **`#` = commentaar.** Alles na een `#` slaat Python over. Het is een notitie voor mensen.
- **`=` betekent "stop dit in"**, niet "is gelijk aan". `x = 5` betekent: maak een doosje met de naam `x` en stop er 5 in. Zo'n doosje heet een **variabele**.
- **Inspringen (spaties vooraan) is verplicht.** Python gebruikt inspringen om te zien welke regels bij elkaar horen. Na een regel die eindigt op `:` moeten de regels eronder 4 spaties inspringen. Doe je dat verkeerd, dan krijg je een `IndentationError`.
- **Hoofdletters tellen.** `Model` en `model` zijn twee verschillende dingen.
- **Haakjes `()` = een functie aanroepen.** `print("hoi")` betekent: voer de functie `print` uit met `"hoi"` als input.
- **Punt `.` = "iets van"**. `model.fit()` betekent: de functie `fit` die bij `model` hoort.
- **Tekst staat tussen aanhalingstekens**: `"positief"`. Zonder aanhalingstekens denkt Python dat het een variabele is.
- **Lijsten staan tussen blokhaken**: `[1, 2, 3]`.
- **Python telt vanaf 0.** Het eerste element van een lijst is `[0]`, niet `[1]`.

---

## Stap 0: libraries importeren

```python
import numpy as np
```
Een **library** is code die iemand anders al geschreven heeft, zodat jij het niet zelf hoeft te doen. `numpy` is de library om met tensors (bakken getallen) te rekenen. `as np` geeft het een kortere bijnaam, zodat ik later `np` kan typen in plaats van `numpy`.

```python
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb
```
`from ... import ...` betekent: pak uit die grote library alleen dit ene stuk.
- `keras` is het deel van TensorFlow waarmee je makkelijk neural networks bouwt.
- `layers` zijn de bouwblokken (layers uit week 1).
- `imdb` is de dataset met 50.000 filmreviews die al in Keras zit.

---

## Stap 1: data laden

```python
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=10000)
```
- `imdb.load_data()` downloadt de dataset (de eerste keer) en geeft hem terug.
- `num_words=10000` betekent: houd alleen de 10.000 meest gebruikte woorden. Zeldzame woorden laat ik weg, anders wordt de vector veel te groot.
- De functie geeft 4 dingen terug, en Python stopt ze in één keer in 4 variabelen:
  - `train_data`: 25.000 reviews om van te leren (als lijsten met woord-nummers)
  - `train_labels`: het juiste antwoord bij elke review (1 = positief, 0 = negatief)
  - `test_data` en `test_labels`: 25.000 andere reviews om het model achteraf mee te testen
- **Waarom twee aparte sets?** Als je een model test met reviews die het al gezien heeft, meet je of het dingen onthouden heeft, niet of het echt iets snapt. Dit is de kern van mijn onderwerp (overfitting).

```python
print("Aantal trainingsreviews:", len(train_data))
print("Aantal testreviews:", len(test_data))
```
- `print()` zet iets op het scherm.
- `len()` telt hoeveel dingen er in een lijst zitten.
- Met een komma kun je meerdere dingen achter elkaar printen.

```python
print("Eerste review (als getallen):", train_data[0][:20], "...")
```
- `train_data[0]` = de eerste review (Python telt vanaf 0).
- `[:20]` = pak alleen de eerste 20 getallen. De dubbele punt betekent "van ... tot". Niets ervoor betekent "vanaf het begin".
- Zo kan ik zien hoe een review eruit ziet voor de computer: `[1, 14, 22, 16, ...]`.

```python
print("Label van de eerste review:", train_labels[0])
```
Laat het juiste antwoord van de eerste review zien (1 = positief).

---

## Stap 2: data voorbereiden (multi-hot encoding)

```python
def vectorize_sequences(sequences, dimension=10000):
```
- `def` betekent: ik maak hier een eigen **functie**. Een functie is een recept dat je één keer schrijft en daarna zo vaak kan gebruiken als je wil.
- `vectorize_sequences` is de naam die ik zelf kies.
- Tussen de haakjes staan de inputs: `sequences` (de reviews) en `dimension` (hoe lang de vector wordt). `=10000` is een standaardwaarde: als ik niets invul, wordt het 10.000.
- De `:` aan het eind betekent: nu komt de inhoud van de functie. Alles wat daaronder ingesprongen staat, hoort bij de functie.

```python
    results = np.zeros((len(sequences), dimension))
```
Maak een tabel (matrix) vol met nullen. Aantal rijen = aantal reviews, aantal kolommen = 10.000. Dus 25.000 × 10.000 nullen. Elke rij wordt straks één review.

```python
    for i, sequence in enumerate(sequences):
```
- `for` is een **loop**: herhaal de ingesprongen regels eronder voor elk item.
- `enumerate()` geeft bij elke review ook het rijnummer. `i` is het rijnummer (0, 1, 2, ...) en `sequence` is de review zelf.
- Weer een `:` dus de regels eronder springen nog verder in.

```python
        for j in sequence:
```
Een loop in een loop: ga binnen deze ene review elk woord-nummer langs. `j` is steeds één woord-nummer, bijvoorbeeld 14.

```python
            results[i, j] = 1.0
```
Zet in rij `i` (deze review) op kolom `j` (dit woord) een 1. Zo staat er straks bij elk woord dat in de review voorkomt een 1, en bij de rest een 0. Dit is precies de multi-hot encoding uit `secondWeek.md`.

```python
    return results
```
`return` betekent: geef dit terug als uitkomst van de functie. De functie is nu klaar.

```python
x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)
```
Nu gebruik ik mijn functie op de echte data. Deze regels springen niet meer in, dus ze horen niet meer bij de functie. `x` is de gebruikelijke naam voor de input van een model.

```python
y_train = np.asarray(train_labels).astype("float32")
y_test = np.asarray(test_labels).astype("float32")
```
- `y` is de gebruikelijke naam voor de juiste antwoorden.
- `np.asarray()` zet de labels om naar een numpy-array (een tensor).
- `.astype("float32")` maakt er kommagetallen van (1 wordt 1.0). Het netwerk rekent met kommagetallen, dus de labels moeten dezelfde soort getallen zijn.

```python
print("Vorm van x_train:", x_train.shape)  # (25000, 10000)
```
`.shape` laat de vorm van de tensor zien: 25.000 rijen (reviews) en 10.000 kolommen (woorden). Het stuk na `#` is weer commentaar.

---

## Stap 3: het model bouwen

```python
model = keras.Sequential([
```
`Sequential` betekent: een model waarin de layers in een rij achter elkaar staan. De data gaat door layer 1, dan layer 2, dan layer 3. De `[` opent een lijst met layers.

```python
    layers.Dense(16, activation="relu"),
```
- `Dense` is een layer waarin elk neuron verbonden is met alle inputs.
- `16` = deze layer heeft 16 neuronen. Dit is de "grootte" van het model. In week 4 ga ik dit veranderen om te kijken wat er met overfitting gebeurt.
- `activation="relu"`: na het rekenen (`input × gewicht + bias`) zet relu alle negatieve getallen op 0. Zonder dit zou het netwerk alleen rechte lijnen kunnen leren en geen ingewikkelde patronen.
- De komma aan het eind scheidt de items in de lijst.

```python
    layers.Dense(16, activation="relu"),
```
Een tweede layer van 16 neuronen. Die bouwt verder op wat de eerste layer gevonden heeft.

```python
    layers.Dense(1, activation="sigmoid"),
```
- De laatste layer heeft maar **1** neuron, want ik wil maar één antwoord: positief of negatief.
- `sigmoid` drukt elk getal tussen 0 en 1. Dat kan ik lezen als een kans: 0,9 betekent 90% kans dat de review positief is.

```python
])
```
Sluit de lijst `]` en de functie `)`. Elk haakje dat open gaat, moet ook dicht.

---

## Stap 4: compileren

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
```
`compile` stelt het model in voordat het gaat trainen. Python mag een functie-aanroep over meerdere regels verdelen, zolang de haakjes nog open zijn.
- `optimizer="adam"`: hoe de gewichten worden aangepast (gradient descent, een slimme versie ervan).
- `loss="binary_crossentropy"`: de meetlat voor de fout bij een ja/nee-vraag.
- `metrics=["accuracy"]`: laat tijdens het trainen ook zien hoeveel procent er goed is. Het staat in `[ ]` omdat je er meerdere kan opgeven.

---

## Stap 5: trainen

```python
model.fit(x_train, y_train, epochs=4, batch_size=512)
```
Hier leert het model echt.
- `x_train`: de reviews (input)
- `y_train`: de juiste antwoorden
- `epochs=4`: ga 4 keer door alle 25.000 reviews heen
- `batch_size=512`: pas de gewichten aan na elke 512 reviews

Tijdens het draaien zie je per epoch de `loss` omlaag gaan en de `accuracy` omhoog gaan.

---

## Stap 6: testen

```python
test_loss, test_accuracy = model.evaluate(x_test, y_test)
```
`evaluate` laat het model voorspellingen doen op de 25.000 testreviews die het nog nooit gezien heeft, en vergelijkt die met de juiste antwoorden. Het geeft 2 getallen terug: de loss en de accuracy. Die stop ik in 2 variabelen.

```python
print(f"Test loss: {test_loss:.3f}")
print(f"Test accuracy: {test_accuracy:.3f}")
```
- De `f` voor de aanhalingstekens maakt een **f-string**: alles tussen `{ }` wordt vervangen door de waarde van die variabele.
- `:.3f` betekent: laat 3 cijfers achter de komma zien. Dus `0.876` in plaats van `0.8763999938964844`.

---

## Stap 7: een paar voorspellingen bekijken

```python
predictions = model.predict(x_test[:5])
```
`predict` geeft de voorspelling van het model. `x_test[:5]` = alleen de eerste 5 testreviews. Ik krijg 5 getallen tussen 0 en 1 terug.

```python
for i, p in enumerate(predictions):
```
Ga alle 5 voorspellingen langs. `i` is het nummer (0 tot 4) en `p` is de voorspelling.

```python
    echt = "positief" if y_test[i] == 1 else "negatief"
```
- Dit is een korte **als-dan**: als het juiste label 1 is, stop dan `"positief"` in `echt`, anders `"negatief"`.
- `==` (twee isgelijktekens) betekent "is gelijk aan?". Dat is een vraag. Eén `=` betekent "stop erin". Die twee verwarren is een van de meest gemaakte fouten.

```python
    print(f"Review {i}: model zegt {p[0]:.2f} kans op positief (echt: {echt})")
```
- `p[0]`: elke voorspelling is een lijstje met 1 getal, dus ik pak het eerste (en enige) getal.
- `:.2f` = 2 cijfers achter de komma.
- Resultaat bijvoorbeeld: `Review 0: model zegt 0.11 kans op positief (echt: negatief)`.

---

## Hoe test ik de code zelf?

1. **Python installeren.** Download Python 3.12 van [python.org](https://www.python.org/downloads/). Op Windows moet je bij het installeren het vinkje **"Add Python to PATH"** aanzetten, anders werkt het commando `python` niet.
2. **VS Code klaarmaken.** Open de map `rai-learning-group-lg_1_1` in VS Code. Installeer de extensie **Python** (van Microsoft) via het blokjes-icoon links.
3. **Terminal openen.** In VS Code: menu *Terminal* → *New Terminal*. Onderin opent een venster waar je commando's kan typen.
4. **Naar je map gaan:**
   ```
   cd docs/hazem
   ```
5. **TensorFlow installeren** (één keer, duurt een paar minuten):
   ```
   py -V:3.12 -m pip install tensorflow
   ```
   Op een Mac typ je `pip3` in plaats van `pip`.
6. **De code draaien:**
   ```
   py -V:3.12 week2_imdb.py
   ```

7. **Kijken of het werkt.** De eerste keer downloadt hij de dataset. Daarna zie je `Epoch 1/4` tot `Epoch 4/4` en aan het eind iets als `Test accuracy: 0.876`. Dan werkt het.


### Wat er gebeurt als ik het script draai

1. **De data wordt geladen.** De eerste keer downloadt het script de IMDB-dataset (17 MB). Daarna staat hij op mijn computer en hoeft dat niet meer.
2. **De reviews worden omgezet naar getallen.** Elke review wordt een vector van 10.000 nullen en enen (multi-hot encoding). Zo krijg ik een matrix van 25.000 × 10.000.
3. **Het model traint 4 epochs.** Per epoch gaat het in 49 batches van 512 reviews door alle trainingsdata. Je ziet het leren: de training accuracy gaat van 79,6% naar 94,6% en de loss gaat van 0,52 naar 0,16.
4. **Het model wordt getest op 25.000 nieuwe reviews.** Die heeft het nooit gezien. Daarop scoort het 87,8%.
5. **Ik bekijk 5 voorspellingen.** 4 van de 5 zijn goed. Bij review 2 twijfelt het model (55%), en review 3 zit fout (76% positief, maar hij is negatief).

### Wat ik hieruit concludeer

- Het model werkt: na maar 4 epochs voorspelt het 88% van de nieuwe reviews goed.
- Op de trainingsdata scoort het 94,6%, op nieuwe data 87,8%. Het model doet het dus beter op reviews die het al kent. Dat verschil van ongeveer 7% is het eerste teken van overfitting.
- Als ik het script nog een keer draai, krijg ik bijna hetzelfde resultaat, maar niet precies (bij Claude was het 87,6%, bij mij 87,8%). Dat komt doordat de gewichten elke keer willekeurig beginnen.
- In week 3 wil ik weten wat er gebeurt als ik langer train. Ik verwacht dat de training accuracy blijft stijgen, maar dat de test accuracy op een gegeven moment juist daalt.

**het model leert, want de loss daalt per epoch”, “op nieuwe data scoort het 88%”, en “op trainingsdata scoort het hoger, en dat verschil is het begin van overfitting** 

Krijg je een rode foutmelding? Kopieer de laatste paar regels en vraag het aan Claude.