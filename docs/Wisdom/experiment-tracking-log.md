# Experiment Tracking Log: Handgeschreven cijfers herkennen (MNIST)

Machine-leesbare log: [experiment_log.csv](experiment_log.csv). Daarin staat elke run op één regel (18 runs), met commit, dataset, split, hyperparameters, resultaten en status.
De ruwe resultaten per epoch staan in [website/data.js](website/data.js). Dat bestand wordt gemaakt door [train.py](train.py).

**Onderzoeksvraag:** Hoe beïnvloedt het aantal trainings-epochs de accuracy en generalisatie van een neural network voor het herkennen van handgeschreven cijfers?

## 1. Samenvatting van de redenering (het "waarom")

**Startpunt (runs 001–002, `main.py`).** Ik heb een klein netwerk (Flatten → Dense 64 ReLU → Dense 10 softmax, Adam) getraind met 3 en met 10 epochs. Na 10 epochs ging de training accuracy omhoog van 96,8% naar 99,3%, maar de validation accuracy ging juist *omlaag* (97,2% → 97,0%). De test accuracy bleef bijna gelijk (96,9% → 96,9%). Meer epochs gaven dus geen beter model. Dat was het eerste teken van overfitting. De feedback die ik kreeg: de resultaten uit de terminal halen en op een website zetten, grafieken toevoegen, meer epochs proberen en een grotere test doen.

**Bijsturing 1: elke epoch meten (run 003, `train.py`).** Met twee meetpunten kun je niet zien *waar* overfitting begint. Daarom heb ik het hoofdmodel 30 epochs getraind en na elke epoch de train-, validation- en test-scores opgeslagen. De validation loss is het laagst bij **epoch 7** (0,090). Daarna stijgt hij naar 0,140 bij epoch 30, terwijl de training loss blijft dalen tot 0,005. Epochs 4–8 noem ik de "goede zone" (val loss maximaal 5% boven het minimum). Vanaf hier kies ik modellen op de **laagste validation loss** en nooit op test accuracy. Zo blijft de test set een eerlijke eindcontrole.

**Bijsturing 2: steeds één instelling veranderen (runs 004–018).** Ik wilde weten of overfitting door de epochs komt of door iets anders. Daarom heb ik de basisinstellingen vast gehouden (54k trainingsplaatjes, 64 neuronen, learning rate 0,001, geen dropout, batch 32, 20 epochs, seed 42) en per run één hyperparameter veranderd:

- **Hoeveelheid trainingsdata:** minder data maakt overfitting veel erger (500 plaatjes: train 100%, test 84,5%). Data heeft het grootste effect.
- **Neuronen:** 4 en 16 neuronen geven underfitting. 256 neuronen geven de hoogste accuracy (val 98,1%, test 98,2%), maar de val loss stijgt nog steeds na epoch 5.
- **Learning rate:** 0,01 en 0,05 zijn instabiel. 0,0001 is stabiel, maar het model is bij epoch 20 nog aan het verbeteren. Dat is dus te traag.
- **Dropout:** 0,2 is de enige instelling waarbij de val loss niet meer stijgt (minimum 0,078, eind 0,081), terwijl de accuracy hoog blijft.

**Keuze van het eindmodel.** Op basis van de validation loss is de beste gevalideerde configuratie **run 017: 64 neuronen, learning rate 0,001, dropout 0,2, 20 epochs** (val 97,9%, test 97,7%, laagste val loss van alle runs). Run 011 (256 neuronen) heeft een hogere accuracy, maar overfit nog. De logische volgende run is **256 neuronen + dropout 0,2**. Die is nog niet getest.

 Let op: de minigame op de website gebruikt nog de gewichten van run 003 bij epoch 7 (test 97,1%), niet die van run 017.

**Antwoord op de onderzoeksvraag:** meer epochs helpen tot ongeveer epoch 5–8. Daarna gaat het model de trainingsdata uit zijn hoofd leren: de train accuracy stijgt, maar de validation loss stijgt ook en de test accuracy blijft rond 97% hangen. Dropout en meer data maken het model bestand tegen te veel epochs. Het aantal epochs alleen doet dat niet.

## 2. Experiment-logtabel

Dataset `keras-mnist-v1` = `tf.keras.datasets.mnist`, niet aangepast, pixels geschaald naar 0–1. Split = 54.000 train / 6.000 validation (de laatste 6.000 trainingsplaatjes) / 10.000 officiële testplaatjes. Voor alle runs gelijk: batch size 32, Adam, seed 42 (`tf.keras.utils.set_random_seed`).

| Run ID | Commit | Dataset | Split (Train/Val/Test) | Hyperparameters | Resultaten (Train / Val / Test acc · min→eind val loss) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 001 | `13477eb` (main.py) | `keras-mnist-v1` | `54k/6k/10k` | `epochs=3, neuronen=64, lr=0.001` | `0.968 / 0.972 / 0.969` | Gelukt |
| 002 | `13477eb` (main.py) | `keras-mnist-v1` | `54k/6k/10k` | `epochs=10, neuronen=64, lr=0.001` | `0.993 / 0.970 / 0.969` | Mislukt (overfitting) |
| 003 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `epochs=30, neuronen=64, lr=0.001` | `0.999 / 0.975 / 0.973 · 0.090→0.140` (beste epoch 7) | Mislukt (overfitting na epoch 8) |
| 004 | `bb25f5a` | `keras-mnist-v1` | `500/6k/10k` | `train_size=500` | `1.000 / 0.869 / 0.845 · 0.455→0.457` | Mislukt (overfitting) |
| 005 | `bb25f5a` | `keras-mnist-v1` | `2k/6k/10k` | `train_size=2000` | `0.999 / 0.917 / 0.900 · 0.287→0.302` | Mislukt (overfitting) |
| 006 | `bb25f5a` | `keras-mnist-v1` | `10k/6k/10k` | `train_size=10000` | `0.999 / 0.955 / 0.948 · 0.166→0.192` | Mislukt (overfitting) |
| 007 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | basis (`epochs=20`) | `0.998 / 0.974 / 0.973 · 0.090→0.122` | Mislukt (overfitting) |
| 008 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=4` | `0.873 / 0.890 / 0.869 · 0.393→0.393` | Mislukt (underfitting) |
| 009 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=16` | `0.968 / 0.958 / 0.953 · 0.144→0.152` | Mislukt (underfitting) |
| 010 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=64` (basis) | gelijk aan 007 | Mislukt (overfitting) |
| 011 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=256` | `0.999 / 0.981 / 0.982 · 0.085→0.114` | Mislukt (overfitting) |
| 012 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.0001` | `0.972 / 0.971 / 0.966 · 0.102→0.102` | Gelukt (maar te traag) |
| 013 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.001` (basis) | gelijk aan 007 | Mislukt (overfitting) |
| 014 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.01` | `0.981 / 0.963 / 0.961 · 0.138→0.370` | Mislukt (instabiel) |
| 015 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.05` | `0.865 / 0.890 / 0.877 · 0.444→0.637` | Mislukt (instabiel) |
| 016 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `dropout=0.0` (basis) | gelijk aan 007 | Mislukt (overfitting) |
| **017** | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | **`dropout=0.2`** | **`0.980 / 0.979 / 0.977 · 0.078→0.081`** | **Gelukt – gekozen** |
| 018 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `dropout=0.5` | `0.941 / 0.975 / 0.971 · 0.093→0.100` | Gelukt |

Runs 007, 010, 013 en 016 hebben dezelfde basisconfiguratie en geven precies dezelfde resultaten. Dat laat zien dat de runs reproduceerbaar zijn met seed 42.

**Hoe de status bepaald wordt.** `beoordeel()` in `train.py` noemt een run *overfitting* als train − val accuracy groter is dan 3 procentpunt, of als de laatste val loss meer dan 25% boven het minimum ligt. Een run is *underfitting* als de val accuracy onder 97% ligt. Anders is de run *goed*. Bij runs 014–015 zegt het script "overfitting", maar die heb ik zelf "instabiel" genoemd (zie hieronder).

**Opnieuw draaien:** `git checkout bb25f5a`, dan `cd docs/Wisdom` en `python train.py`. Dit maakt `website/data.js` opnieuw aan met alle runs 003–018. Voor runs 001–002: `git checkout 13477eb` en `python main.py`.

## 3. Gedetailleerde observaties

### Run 001–002 (3 vs 10 epochs)
- **Doel:** Testen of meer epochs een beter model geven.
- **Observatie:** Train accuracy +2,5 procentpunt, maar validation accuracy −0,2 procentpunt en test accuracy +0,05 procentpunt. De hoogste validation accuracy (97,3%) was bij epoch 5.
- **Geleerd:** Training accuracy zegt weinig over hoe goed het model is. Ik moet de scores per epoch zien om het omslagpunt te vinden.

### Run 003 (hoofdmodel, 30 epochs)
- **Doel:** Precies vinden waar underfitting overgaat in overfitting.
- **Observatie:** De validation loss is het laagst bij epoch 7 en stijgt daarna met 55% (0,090 → 0,140). De training loss daalt door tot bijna 0. De test accuracy blijft vanaf epoch 4 tussen 97,0% en 97,6%. Met de gewichten van epoch 7 worden 286 van de 10.000 testplaatjes fout voorspeld.
- **Geleerd:** Voor deze opzet zijn 4–8 epochs genoeg. Meer epochs kosten daarna alleen tijd en maken het model te zeker van zichzelf (hogere loss), zonder dat de accuracy beter wordt. De gewichten bewaren van de epoch met de laagste val loss werkt als een handmatige vorm van early stopping.

### Run 004–007 (hoeveelheid trainingsdata)
- **Doel:** Testen of overfitting komt door te weinig data.
- **Observatie:** Elke run haalt ongeveer 100% train accuracy, maar het verschil met de test-score wordt kleiner naarmate er meer data is: 15,5 procentpunt (500) → 9,9 (2k) → 5,1 (10k) → 2,5 (54k).
- **Geleerd:** Meer data is de beste oplossing tegen overfitting. Met weinig data leert het netwerk de plaatjes gewoon uit zijn hoofd.

### Run 008–011 (aantal neuronen)
- **Doel:** De juiste grootte van het model vinden.
- **Observatie:** Met 4 neuronen lukt het niet eens om de trainingsdata goed te leren (87%): duidelijk underfitting. 16 neuronen komt in de buurt, maar blijft onder 97% val. 256 neuronen is de meest accurate run van allemaal (test 98,2%), maar de val loss stijgt na epoch 5.
- **Geleerd:** Een groter model haalt een hogere maximale accuracy, maar gaat ook sneller overfitten. Een groter model moet je dus combineren met regularisatie (dropout) of minder epochs.

### Run 012–015 (learning rate)
- **Doel:** Testen hoe snel het model moet leren.
- **Observatie:** Bij 0,01 en 0,05 is epoch 1 de beste epoch, daarna springt de val loss omhoog (naar 0,37 en 0,64). Bij 0,05 blijft zelfs de training accuracy op 87% steken. Het automatische label zegt "overfitting", maar eigenlijk is de training instabiel: de stappen zijn te groot, waardoor het model steeds over het minimum heen schiet. Bij 0,0001 is de training stabiel, maar het model is bij epoch 20 nog aan het verbeteren.
- **Geleerd:** 0,001 (de standaard van Adam) is de goede balans. Een automatisch label is niet genoeg: ik moet de grafiek bekijken om te begrijpen *waarom* een run mislukt.

### Run 016–018 (dropout)
- **Doel:** Testen of regularisatie overfitting kan stoppen zonder minder epochs te trainen.
- **Observatie:** Dropout 0,2 geeft de laagste val loss van alle runs (0,078) en die stijgt bijna niet meer (eind 0,081). Train en val accuracy liggen bijna gelijk (98,0% vs 97,9%). Dropout 0,5 stopt overfitting ook, maar de train accuracy zakt naar 94%. Het model wordt dan al te veel geremd.
- **Geleerd:** Met dropout 0,2 kan het model 20 epochs trainen zonder te overfitten. Dit is de gekozen configuratie.

### Volgende experimenten (nog niet gedraaid)
1. 256 neuronen + dropout 0,2: de meest accurate run combineren met de meest stabiele.
2. Een ingebouwde `EarlyStopping`-callback op val loss gebruiken in plaats van zelf de beste gewichten te bewaren.
3. De beste configuratie herhalen met andere seeds (bijvoorbeeld 1, 2, 3) om te checken dat de verschillen tussen runs (±0,5 procentpunt) geen toeval zijn.
