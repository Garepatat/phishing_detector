# Week 2: Eerste werkend model

**Topic:** Foundations & fundamentals of deep learning
**My part:** overfitting

---

Deze week bouw ik mijn eerste model. Het model leest filmreviews uit de IMDB-dataset en voorspelt of een review positief of negatief is (DLWP hoofdstuk 4). Net als in week 1 schrijf ik bij elk begrip een voorbeeld op. De begrippen zijn:

- Data voorbereiden (tekst → getallen)
- Model compileren (optimizer, loss function, metric)
- Epochs en batch size
- Trainen met `model.fit()`

De code staat in [`week2_imdb.py`](week2_imdb.py).

---

### Data voorbereiden: tekst → getallen

Een neural network kan geen tekst lezen, alleen tensors (getallen). De IMDB-dataset in Keras is al deels voorbewerkt: elke review is een lijst met getallen, en elk getal staat voor een woord (bv. "film" = 14). Ik houd alleen de 10.000 meest voorkomende woorden over.

Het probleem: elke review heeft een andere lengte, maar een netwerk wil steeds dezelfde vorm. De oplossing is **multi-hot encoding**: ik maak voor elke review een vector van 10.000 plekken. Komt woord nummer *n* in de review voor, dan zet ik plek *n* op 1. Anders blijft die plek 0.

Voorbeeld: met een mini-woordenboek van 5 woorden en een review die woord #1 en #3 bevat, wordt de vector `[0, 1, 0, 1, 0]` (tellen vanaf 0).

Na deze stap is de trainingsdata een matrix (2D tensor) van 25.000 reviews × 10.000 woorden.

---

### Model compileren

Voordat het model kan trainen, vertel ik het drie dingen:

- **Loss function**: hoe de fout gemeten wordt. Ik gebruik `binary_crossentropy`, omdat dit een ja/nee-vraag is (positief of negatief).
- **Optimizer**: het algoritme dat de gewichten aanpast. Ik gebruik `adam`, een goede standaardkeuze.
- **Metric**: wat ik zelf wil zien tijdens het trainen. Ik gebruik `accuracy`: hoeveel procent van de reviews goed voorspeld is.

Voorbeeld: de loss is wat het model zelf gebruikt om te leren (hoe fout zit ik precies?). De accuracy is wat ik als mens makkelijk kan lezen (88% goed).

Het model zelf bestaat uit 3 layers: twee layers van 16 neuronen en een laatste layer met 1 neuron. Dat laatste neuron geeft een getal tussen 0 en 1: de kans dat de review positief is.

---

### Epochs en batch size

- **Epoch**: één keer helemaal door alle trainingsdata. Bij 4 epochs heeft het model alle 25.000 reviews 4 keer gezien.
- **Batch size**: hoeveel reviews het model tegelijk bekijkt voordat het de gewichten één keer bijstelt.

Voorbeeld: met batch size 512 bekijkt het model 512 reviews, berekent de gemiddelde fout, past de gewichten een klein stapje aan (gradient descent uit week 1) en gaat door met de volgende 512. Eén epoch is dan 25.000 / 512 ≈ 49 updates.

---

### Trainen met `model.fit()`

Dit is de stap waarin het model echt leert. Ik geef de data, de labels, het aantal epochs en de batch size mee:

```python
model.fit(x_train, y_train, epochs=4, batch_size=512)
```

Daarna test ik het model met `model.evaluate()` op 25.000 reviews die het nog nooit heeft gezien. Dat is het echte cijfer, want het gaat erom hoe goed het model werkt op nieuwe data.

---

### Resultaat

| | Waarde |
|---|---|
| Test accuracy | ± 0,88 (88% goed) |
| Test loss | ± 0,32 |

Een paar voorspellingen van het model:

| Review | Kans op positief | Echt label | Goed? |
|---|---|---|---|
| 0 | 0,11 | negatief | ja |
| 1 | 1,00 | positief | ja |
| 2 | 0,58 | positief | ja, maar twijfelt |
| 3 | 0,84 | negatief | nee |
| 4 | 0,96 | positief | ja |

(De getallen verschillen een beetje per keer dat je de code draait, omdat de gewichten willekeurig beginnen.)

---

### Wat ik hiervan leer

Het model scoort 88% op nieuwe reviews na maar 4 epochs. Wat ik nog niet weet: wat gebeurt er als ik veel langer train? Daar gaat week 3 over. Dan splits ik een validation set af en kijk ik of de training loss en de validation loss uit elkaar gaan lopen. Dat is het moment waarop het model begint te overfitten.