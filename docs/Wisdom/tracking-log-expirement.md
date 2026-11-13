# Experiment Log: Handgeschreven cijfers herkennen (MNIST)

In [experiment_log.csv](experiment_log.csv) staat elke run op één regel (18 runs). Daar staan de commit, de dataset, de verdeling van de data, de instellingen, de resultaten en de status.
De scores per epoch staan in [website/data.js](website/data.js). Dat bestand wordt gemaakt door [train.py](train.py).

**Onderzoeksvraag:** Hoe beïnvloedt het aantal trainings-epochs de accuracy en generalisatie van een neural network voor het herkennen van handgeschreven cijfers?

Met generalisatie bedoel ik: hoe goed werkt het model op plaatjes die het nog nooit heeft gezien?

## 1. Samenvatting: wat heb ik gedaan en waarom?

**Begin (run 001–002, `main.py`).** Ik heb een klein netwerk gemaakt met één laag van 64 neuronen. Dat heb ik 3 epochs en 10 epochs getraind. Met 10 epochs ging de training accuracy omhoog van 96,8% naar 99,3%. Maar de validation accuracy ging een beetje omlaag (97,2% → 97,0%) en de test accuracy bleef gelijk (96,9%). Het model werd dus beter op plaatjes die het al kende, maar niet op nieuwe plaatjes. Dat is het eerste teken van overfitting.

Ik kreeg als feedback: zet de resultaten op een website in plaats van in de terminal, maak grafieken, probeer meer epochs en doe een grotere test.

**Stap 2: na elke epoch meten (run 003, `train.py`).** Met maar twee meetpunten kon ik niet zien *wanneer* overfitting begint. Daarom heb ik het model 30 epochs getraind en na elke epoch de scores opgeslagen.

- De validation loss is het laagst bij **epoch 7** (0,090).
- Daarna gaat hij weer omhoog tot 0,140 bij epoch 30.
- De training loss blijft wel dalen, tot bijna 0.

Epoch 4 tot 8 noem ik de "goede zone". Daar ligt de validation loss dicht bij het laagste punt.

Vanaf hier kies ik het beste model altijd op de **laagste validation loss**, en niet op de test accuracy. De test set gebruik ik alleen als eindcontrole. Als ik de test set ook gebruik om te kiezen, is die controle niet meer eerlijk.

**Stap 3: steeds één ding veranderen (run 004–018).** Ik wilde weten of overfitting alleen door de epochs komt, of ook door andere dingen. Daarom heb ik de standaardinstellingen gelijk gehouden en per run maar één ding veranderd.

De standaardinstellingen zijn: 54.000 trainingsplaatjes, 64 neuronen, learning rate 0,001, geen dropout, batch 32, 20 epochs en seed 42.

- **Hoeveel data:** met minder data wordt overfitting veel erger. Met 500 plaatjes haalt het model 100% op de training, maar maar 84,5% op de test. Dit had het grootste effect van alles.
- **Aantal neuronen:** met 4 of 16 neuronen is het model te klein en leert het niet genoeg (underfitting). Met 256 neuronen krijg ik de hoogste score (test 98,2%), maar het model overfit nog steeds na epoch 5.
- **Learning rate:** bij 0,01 en 0,05 zijn de stappen te groot en springt het model alle kanten op. Bij 0,0001 gaat het goed, maar veel te langzaam. Na 20 epochs is het model nog steeds aan het leren.
- **Dropout:** bij 0,2 blijft de validation loss laag en stijgt hij bijna niet meer (laagste 0,078, eind 0,081). De accuracy blijft ook hoog (val 97,9%). Dit is de enige instelling waarbij allebei lukt.

**Welk model kies ik?** Ik kies **run 017: 64 neuronen, learning rate 0,001, dropout 0,2, 20 epochs**. Die run heeft de laagste validation loss van allemaal (val 97,9%, test 97,7%).

Run 011 (256 neuronen) heeft een hogere score, maar dat model overfit nog. Mijn volgende test wordt daarom **256 neuronen + dropout 0,2**. Die heb ik nog niet gedaan.

Let op: het spelletje op de website gebruikt nog het model van run 003 bij epoch 7 (test 97,1%), en nog niet run 017.

**Antwoord op de onderzoeksvraag:** meer epochs helpen tot ongeveer epoch 5 à 8. Daarna gaat het model de trainingsplaatjes uit zijn hoofd leren. De training accuracy gaat dan nog omhoog, maar de validation loss ook, en de test accuracy blijft rond 97% hangen. Alleen het aantal epochs aanpassen is dus niet genoeg. Dropout en meer data zorgen ervoor dat het model niet overfit, ook als je lang traint.

## 2. Tabel met alle runs

Ik gebruik de MNIST-dataset uit Keras (`tf.keras.datasets.mnist`). Ik heb niks aan de plaatjes veranderd, alleen de pixelwaarden omgezet naar 0 tot 1. De data is verdeeld in 54.000 trainingsplaatjes, 6.000 validatieplaatjes en 10.000 testplaatjes. Bij alle runs gebruik ik batch size 32, Adam en seed 42.

| Run | Commit | Dataset | Verdeling (Train/Val/Test) | Wat is anders | Resultaat (Train / Val / Test acc · laagste→laatste val loss) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 001 | `13477eb` (main.py) | `keras-mnist-v1` | `54k/6k/10k` | `epochs=3, neuronen=64, lr=0.001` | `0.968 / 0.972 / 0.969` | Gelukt |
| 002 | `13477eb` (main.py) | `keras-mnist-v1` | `54k/6k/10k` | `epochs=10, neuronen=64, lr=0.001` | `0.993 / 0.970 / 0.969` | Niet beter (eerste teken van overfitting) |
| 003 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `epochs=30, neuronen=64, lr=0.001` | `0.999 / 0.975 / 0.973 · 0.090→0.140` (beste epoch 7) | Mislukt (overfitting na epoch 8) |
| 004 | `bb25f5a` | `keras-mnist-v1` | `500/6k/10k` | `train_size=500` | `1.000 / 0.869 / 0.845 · 0.455→0.457` | Mislukt (overfitting) |
| 005 | `bb25f5a` | `keras-mnist-v1` | `2k/6k/10k` | `train_size=2000` | `0.999 / 0.917 / 0.900 · 0.287→0.302` | Mislukt (overfitting) |
| 006 | `bb25f5a` | `keras-mnist-v1` | `10k/6k/10k` | `train_size=10000` | `0.999 / 0.955 / 0.948 · 0.166→0.192` | Mislukt (overfitting) |
| 007 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | standaard (`epochs=20`) | `0.998 / 0.974 / 0.973 · 0.090→0.122` | Mislukt (overfitting) |
| 008 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=4` | `0.873 / 0.890 / 0.869 · 0.393→0.393` | Mislukt (underfitting) |
| 009 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=16` | `0.968 / 0.958 / 0.953 · 0.144→0.152` | Mislukt (underfitting) |
| 010 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=64` (standaard) | zelfde als 007 | Mislukt (overfitting) |
| 011 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `neuronen=256` | `0.999 / 0.981 / 0.982 · 0.085→0.114` | Mislukt (overfitting) |
| 012 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.0001` | `0.972 / 0.971 / 0.966 · 0.102→0.102` | Gelukt (maar te langzaam) |
| 013 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.001` (standaard) | zelfde als 007 | Mislukt (overfitting) |
| 014 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.01` | `0.981 / 0.963 / 0.961 · 0.138→0.370` | Mislukt (springt alle kanten op) |
| 015 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `lr=0.05` | `0.865 / 0.890 / 0.877 · 0.444→0.637` | Mislukt (springt alle kanten op) |
| 016 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `dropout=0.0` (standaard) | zelfde als 007 | Mislukt (overfitting) |
| **017** | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | **`dropout=0.2`** | **`0.980 / 0.979 / 0.977 · 0.078→0.081`** | **Gelukt – gekozen** |
| 018 | `bb25f5a` | `keras-mnist-v1` | `54k/6k/10k` | `dropout=0.5` | `0.941 / 0.975 / 0.971 · 0.093→0.100` | Gelukt |

Run 007, 010, 013 en 016 hebben precies dezelfde instellingen en geven ook precies dezelfde uitkomst. Dat laat zien dat je met seed 42 steeds hetzelfde resultaat krijgt als je het opnieuw draait.

**Hoe bepaal ik de status?** De functie `beoordeel()` in `train.py` doet dat automatisch:

- **Overfitting:** de train accuracy is meer dan 3 procentpunt hoger dan de val accuracy, of de laatste val loss is meer dan 25% hoger dan de laagste.
- **Underfitting:** de val accuracy is lager dan 97%.
- Anders is de run **goed**.

Bij run 014 en 015 zegt het script "overfitting". Ik heb die zelf veranderd, omdat het model daar eigenlijk niet goed leert (zie hieronder).

**Zelf opnieuw draaien:** `git checkout bb25f5a`, dan `cd docs/Wisdom` en `python train.py`. Dan wordt `website/data.js` opnieuw gemaakt met run 003 t/m 018. Voor run 001–002: `git checkout 13477eb` en `python main.py`.

## 3. Wat ik per test heb gezien

### Run 001–002 (3 tegen 10 epochs)
- **Doel:** kijken of meer epochs een beter model geven.
- **Wat ik zag:** de train accuracy ging 2,5 procentpunt omhoog. De val accuracy ging 0,2 procentpunt omlaag en de test accuracy bleef bijna gelijk. De hoogste val accuracy (97,3%) was al bij epoch 5.
- **Wat ik heb geleerd:** de training accuracy zegt weinig over hoe goed het model echt is. Ik moet de scores na elke epoch bekijken om te zien waar het omslaat.

### Run 003 (hoofdmodel, 30 epochs)
- **Doel:** precies zien wanneer het model van te weinig leren (underfitting) naar uit zijn hoofd leren (overfitting) gaat.
- **Wat ik zag:** de val loss is het laagst bij epoch 7 en wordt daarna 55% hoger (0,090 → 0,140). De training loss gaat door tot bijna 0. De test accuracy blijft vanaf epoch 4 tussen 97,0% en 97,6%. Het model van epoch 7 heeft 286 van de 10.000 testplaatjes fout.
- **Wat ik heb geleerd:** 4 tot 8 epochs is genoeg. Meer epochs kosten alleen tijd en maken het model te zeker van zichzelf, zonder dat het beter wordt. Ik bewaar daarom het model van de epoch met de laagste val loss. Dat is eigenlijk early stopping, maar dan met de hand.

### Run 004–007 (hoeveel trainingsdata)
- **Doel:** kijken of overfitting komt door te weinig data.
- **Wat ik zag:** elke run haalt bijna 100% op de training. Maar hoe meer data, hoe kleiner het verschil met de test: 15,5 procentpunt (500 plaatjes) → 9,9 (2.000) → 5,1 (10.000) → 2,5 (54.000).
- **Wat ik heb geleerd:** meer data helpt het meest tegen overfitting. Met weinig data leert het netwerk de plaatjes gewoon uit zijn hoofd.

### Run 008–011 (aantal neuronen)
- **Doel:** kijken hoe groot het model moet zijn.
- **Wat ik zag:** met 4 neuronen leert het model zelfs de trainingsdata niet goed (87%). Dat is underfitting. Met 16 neuronen gaat het beter, maar het blijft onder de 97%. Met 256 neuronen krijg ik de hoogste score van allemaal (test 98,2%), maar na epoch 5 stijgt de val loss weer.
- **Wat ik heb geleerd:** een groter model kan beter scoren, maar gaat ook sneller overfitten. Een groot model moet je dus combineren met dropout of met minder epochs.

### Run 012–015 (learning rate)
- **Doel:** kijken hoe groot de stappen moeten zijn waarmee het model leert.
- **Wat ik zag:** bij 0,01 en 0,05 is epoch 1 al de beste. Daarna schiet de val loss omhoog (naar 0,37 en 0,64). Bij 0,05 komt zelfs de training accuracy niet boven de 87%. Het script zegt "overfitting", maar dat klopt niet helemaal. De stappen zijn zo groot dat het model steeds voorbij het beste punt schiet. Bij 0,0001 gaat het rustig en goed, maar na 20 epochs is het model nog steeds aan het verbeteren.
- **Wat ik heb geleerd:** 0,001 (de standaard van Adam) werkt het best. Ik kan niet alleen op het automatische label vertrouwen. Ik moet zelf de grafiek bekijken om te snappen *waarom* een run mislukt.

### Run 016–018 (dropout)
- **Doel:** kijken of dropout overfitting kan stoppen, zonder dat ik minder epochs hoef te trainen.
- **Wat ik zag:** met dropout 0,2 krijg ik de laagste val loss van alle runs (0,078) en die stijgt bijna niet meer (eind 0,081). Train en val accuracy liggen bijna gelijk (98,0% en 97,9%). Dropout 0,5 stopt overfitting ook, maar dan zakt de train accuracy naar 94%. Het model wordt dan te veel afgeremd.
- **Wat ik heb geleerd:** met dropout 0,2 kan het model 20 epochs trainen zonder te overfitten. Daarom kies ik deze instelling.

### Volgende tests (nog niet gedaan)
1. 256 neuronen + dropout 0,2: het model met de hoogste score combineren met de instelling die het meest stabiel is.
2. De `EarlyStopping`-functie van Keras gebruiken, in plaats van zelf het beste model te bewaren.
3. Het beste model opnieuw trainen met andere seeds (bijvoorbeeld 1, 2 en 3). Zo kan ik checken of de kleine verschillen tussen runs (ongeveer 0,5 procentpunt) geen toeval zijn.