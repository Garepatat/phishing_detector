# Presentatie: demo-plan

Geen PowerPoint, maar code + live demo. Totaal ongeveer **10 minuten**. Pas de tijden aan als je meer of minder tijd hebt.

---

## Voorbereiding (thuis, een dag van tevoren)

1. Draai één keer de experimenten (duurt een paar minuten):
   ```
   cd "docs/hazem/week 3"
   py -V:3.12 -m pip install scikit-learn
   py -V:3.12 experiments.py
   ```
2. Start de app en klik alle tabbladen één keer door:
   ```
   py -V:3.12 week3_app.py
   ```
3. Zoek in tab 3 (Mistakes) een **goede fout** uit die je wilt laten zien, bijvoorbeeld een met "Negation". Schrijf het begin van de review op, dan kun je hem in tab 2 plakken als hij niet vanzelf terugkomt.

## Vlak voor de presentatie

- Start de app **5 minuten van tevoren** (het model traint eerst een halve minuut).
- Open in VS Code alvast `week3_app.py` en `experiments.py`.
- Zet je browser op 100% zoom, of iets groter zodat de klas het kan lezen.

---

## 1. Introductie (1 min) — Home-tab

Laat de homepagina zien en vertel:
- **Wat:** sentiment detection, een model dat leest of een filmreview positief of negatief is.
- **Mijn onderwerp:** overfitting. Hoe zorg je dat een model werkt op nieuwe data, en niet alleen de trainingsdata uit het hoofd leert?
- **Waarom deze aanpak:** ik begon zonder deep learning ervaring, dus ik volgde het IMDB-voorbeeld uit hoofdstuk 4 van het boek. Een klein model dat ik helemaal kan uitleggen, en dat snel overfit.

## 2. De code (2 min) — VS Code

Laat in `week3_app.py` alleen deze stukken zien, niet alles:

| Stuk code | Wat je zegt |
|---|---|
| `imdb.load_data(num_words=10000)` | 25.000 reviews om van te leren, 25.000 om te testen. Alleen de 10.000 meest gebruikte woorden. |
| `vectorize_sequences` | Multi-hot encoding: elke review wordt een rij van 10.000 nullen en enen. |
| `keras.Sequential([...])` | Het model: 2 layers van 16 neuronen en 1 output-neuron (kans op positief). |
| `model.compile(...)` | Adam (gradient descent), binary crossentropy (ja/nee-vraag), accuracy. |
| `model.fit(..., epochs=EPOCHS)` | Hier leert het model. Het aantal epochs komt uit mijn experiment. |
| `word_effects` | Occlusion: elk woord één voor één weghalen en kijken hoeveel de voorspelling verandert. |

## 3. Demo: raden (2 min) — tab 1 Guess

- Laat iemand uit de klas raden: positief of negatief?
- Laat dan zien wat de AI zegt, met de **gekleurde woorden**.
- Wijs de tabel aan: *"Het model heeft nooit een lijst met goede en slechte woorden gekregen. Het leerde 'boring' is negatief, omdat 'boring' in X reviews stond en daarvan Y% negatief was."*

## 4. Demo: de zwakke plek (1 min) — tab 2 Write your own

Klik het voorbeeld **"Not bad at all, I expected it to be terrible but it was actually good."**
- De AI zegt **negatief**, terwijl het een positieve review is.
- De app waarschuwt zelf: het model ziet geen woordvolgorde, dus "not bad" = "bad".

## 5. Demo: waarom gaat het fout? (1,5 min) — tab 3 Mistakes + tab 4 Word explorer

- Laat de fout zien die je had uitgezocht, en lees de redenen voor.
- Ga naar tab 4 en typ **olivia**: staat in maar 36 reviews, precies 50/50, en toch denkt het model er iets van. *"Dit is overfitting op woordniveau: het model leert toeval."*

## 6. Resultaat: overfitting (1,5 min) — tab 5 Epochs

- Wijs de twee lijnen aan: training accuracy gaat naar bijna 100%, validation accuracy is het hoogst na **3 epochs** en zakt daarna.
- *"Jullie feedback was: probeer 5 epochs. Dat heb ik gedaan: 5 epochs geeft 87,4%, slechter dan 4 (88,0%) en 3 (88,5%). Langer trainen = meer overfitting."*
- Leg uit dat je de epochs kiest met een **validation set**, niet met de testset.

## 7. Vergelijking (1 min) — tab 6 Other methods

- Woordenlijst 70%, Naive Bayes 84%, logistic regression 88,1%, mijn netwerk 88,5%.
- *"Leren van data is veel beter dan regels. Maar een simpel klassiek model komt bijna net zo ver. Bij bag-of-words voegt deep learning maar weinig toe."*

## 8. Afsluiting (30 sec)

- **Geleerd:** overfitting zie je in de grafiek (na 3 epochs) én in de woorden (het model leert toeval).
- **Volgende stap:** regularisatie (dropout, early stopping) om overfitting tegen te gaan.
- **Responsible AI:** door uit te leggen *waarom* het model iets kiest, zie je ook waar het niet te vertrouwen is.

---

## Vragen die je kunt verwachten

| Vraag | Antwoord |
|---|---|
| Waarom maar 10.000 woorden? | Zeldzamere woorden komen te weinig voor om iets van te leren, en het model wordt er groter en trager van. |
| Waarom niet een groter model? | Een groter model overfit nog sneller. Dat ga ik in week 4 laten zien (klein/normaal/groot vergelijken). |
| Waarom is logistic regression bijna even goed? | Omdat de data alleen zegt *welke* woorden er staan. Daarvoor is één gewicht per woord al bijna genoeg. |
| Wat is beter dan dit? | Modellen die woordvolgorde lezen, zoals transformers (BERT). Die snappen "not good", maar zijn veel groter en moeilijker uit te leggen. Die heb ik zelf niet getest. |
| Hoe weet je dat 3 epochs niet toeval is? | Ik heb elk experiment 3 keer gedraaid en het gemiddelde genomen, en het aantal epochs gekozen met een aparte validation set. |
| Wat betekent "influence"? | Hoeveel de voorspelling verandert als je dat woord weghaalt. Het sterkste woord in de review krijgt 100. |

## Als er iets misgaat tijdens de demo

- **App start niet:** laat de screenshots in `week 3/images` zien en vertel het verhaal toch.
- **Tab 5 of 6 zegt "No results yet":** `results.json` ontbreekt. Draai `py -V:3.12 experiments.py` en start de app opnieuw.
- **Getallen zijn net anders dan hier:** dat klopt, de gewichten beginnen elke keer willekeurig. Zeg dat er gerust bij, het laat zien dat je dat snapt.
