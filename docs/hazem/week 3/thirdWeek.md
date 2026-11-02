# Week 3: Feedback verwerken en overfitting meten

**Topic:** Foundations & fundamentals of deep learning
**My part:** overfitting

---

Na week 2 kreeg ik feedback van Wisdom, de leraar en mijn teamgenoten. Deze week heb ik alle punten verwerkt. De nieuwe app staat in [`week3_app.py`](week3_app.py), de experimenten in [`experiments.py`](experiments.py).

| Feedback | Wat ik heb gedaan |
|---|---|
| Uitleggen waarom de AI fout gaat (tab 3) | De app zoekt nu zelf de meest waarschijnlijke redenen: ontkenning, gemengde mening, misleidende woorden, onbekende woorden of een lange review |
| Dieper uitleggen waarom een woord meetelt | Bij elk woord staat nu in hoeveel trainingsreviews het voorkomt en welk deel positief was. Er is ook een nieuwe tab "Word explorer" |
| Hoe kwam ik op deze aanpak, vergelijk met andere methodes | Uitleg op de homepagina + nieuwe tab die mijn model vergelijkt met 4 andere methodes |
| Probeer 5 epochs | Experiment met 1 t/m 10 epochs, met een validation set |
| Website in het Engels | De hele website is nu Engels |

---

### Validation set

Een **validation set** is een stuk van de trainingsdata dat ik apart houd. Het model traint er niet op, maar ik meet er na elke epoch mee hoe goed het model is op data die het niet kent.

Waarom niet gewoon de testset? Als ik het aantal epochs kies op basis van de testset, dan "stem ik het model af" op de toets. De testscore is dan niet meer eerlijk. Daarom: kiezen met de validation set, en pas helemaal aan het eind één keer testen.

Voorbeeld: het is net als oefenen met proeftoetsen (validation) en pas daarna de echte toets maken (test).

---

### Resultaat 1: hoeveel epochs?

![Epochs](images/epochs.png)

- De **training** accuracy blijft stijgen tot bijna 100%: het model leert de trainingsreviews uit het hoofd.
- De **validation** accuracy is het hoogst na **3 epochs** (89,0%) en daalt daarna langzaam.
- De **validation loss** stijgt al na epoch 3. Dat is het omslagpunt: vanaf daar gaat het model **overfitten**.

| Epochs | Test accuracy (gemiddeld over 3 runs) |
|---|---|
| 3 | 88,5% |
| 4 | 88,0% |
| 5 | 87,4% |

**Antwoord op de feedback:** 5 epochs is níet beter dan 4, maar slechter. Langer trainen maakt het model beter op de trainingsdata en slechter op nieuwe data. Daarom gebruikt de app nu 3 epochs.

---

### Resultaat 2: vergelijking met andere methodes

![Other methods](images/other_methods.png)

| Methode | Soort | Accuracy |
|---|---|---|
| Altijd "positief" zeggen | Baseline | 50,0% |
| Woordenlijst (goede vs slechte woorden tellen) | Regels, geen leren | 70,2% |
| Naive Bayes | Klassieke machine learning | 84,0% |
| Logistic regression | Klassieke machine learning | 88,1% |
| **Mijn neural network (3 epochs)** | Deep learning | **88,5%** |

Wat ik hiervan leer:
- Leren van data is veel beter dan zelf een woordenlijst maken (70% vs 88%).
- Logistic regression is bijna net zo goed als mijn neural network. Bij deze manier van data voorbereiden (bag of words) voegt deep learning maar een klein beetje toe.
- Alle methodes kijken alleen naar *welke* woorden er staan, niet naar de volgorde. Modellen die wel volgorde lezen (zoals transformers, bijvoorbeeld BERT) snappen "not good", maar zijn veel groter en moeilijker uit te leggen. Die heb ik niet zelf getest.

---

### Waarom gaat de AI fout?

![Mistake explained](images/mistake_explained.png)

Door veel fouten te bekijken zag ik steeds dezelfde redenen terug:

- **Ontkenning:** "not bad" wordt gelezen als "bad", omdat het model de volgorde van woorden niet ziet.
- **Gemengde mening:** reviews met veel "but" en "however" bevatten lof én kritiek.
- **Misleidende woorden:** namen of zeldzame woorden die niets over de film zeggen. Bijvoorbeeld "olivia": dat staat in maar 36 trainingsreviews (precies 50/50 positief en negatief), en toch duwde het model het in week 2 richting negatief. Het model heeft dus iets "geleerd" dat eigenlijk toeval is. Dat is **overfitting** op woordniveau.
- **Lange reviews:** veel samenvatting van het verhaal, waardoor de mening ondersneeuwt.

![Negation](images/negation.png)

---

### Conclusie

Overfitting zie je op twee manieren in mijn model:
1. **In de grafiek:** na 3 epochs gaan training en validation uit elkaar lopen.
2. **In de woorden:** het model geeft betekenis aan woorden die niets over een film zeggen, alleen omdat ze toevallig vaker in positieve of negatieve trainingsreviews stonden.

Volgende stap (week 5 in mijn planning): regularisatie, zoals dropout en early stopping, om dit tegen te gaan.
