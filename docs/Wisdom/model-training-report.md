# Model Training Report & Execution Guide: MNIST-cijferherkenning

Dit verslag hoort bij de trainingsscripts in deze map:

| Bestand | Wat het doet |
| :--- | :--- |
| [train.py](train.py) | De logica: data laden en splitsen, modellen bouwen, trainen, evalueren, beoordelen en opslaan |
| [config.json](config.json) | Alle instellingen: seed, split, basis-hyperparameters, zoekruimte, beoordelingsregels, outputpad |
| [requirements.txt](requirements.txt) | Vastgezette library-versies |
| [website/data.js](website/data.js) | Output: alle leercurves, resultaten, modelgewichten en meta-info (commit, versies, config) |
| [experiment_log.csv](experiment_log.csv) / [experiment-tracking-log.md](experiment-tracking-log.md) | Overzicht en redenering van alle runs |

## 1. Trainingsstrategie

**Dataset:** MNIST via `tf.keras.datasets.mnist`: 70.000 handgeschreven cijfers (0–9) van 28×28 pixels. De enige voorbewerking is de pixelwaarden schalen van 0–255 naar 0–1.

**Split: train / validation / test**

| Deel | Aantal | Waar komt het vandaan | Waarvoor |
| :--- | :--- | :--- | :--- |
| Train | 54.000 | eerste 54.000 van de officiële trainingsset | gewichten leren |
| Validation | 6.000 | laatste 6.000 van de officiële trainingsset | beste epoch en beste hyperparameters kiezen |
| Test | 10.000 | officiële testset (andere schrijvers) | eindcontrole, **niet** gebruikt voor keuzes |

**Waarom deze split en geen K-Fold cross-validation?**
- MNIST is groot genoeg. 6.000 validatieplaatjes geven een nauwkeurige schatting: 1 procentpunt = 60 plaatjes.
- De officiële testset is geschreven door andere mensen dan de trainingsset. Daardoor test hij echt of het model generaliseert naar nieuwe handschriften.
- K-Fold zou elke run 5× zo lang maken (19 runs × 5 folds), terwijl het bij deze hoeveelheid data weinig extra zekerheid geeft.
- De split ligt vast (geen shuffle), dus iedereen krijgt exact dezelfde verdeling.

**Regel tegen "valsspelen":** alle keuzes (beste epoch, beste instellingen) worden gemaakt op de **validation loss**. Het hoofdmodel meet de test accuracy wel per epoch, maar alleen om te laten zien op de website. De beste gewichten worden gekozen op validation loss.

**Model:** een feedforward neural network: `Flatten (784)` → `Dense (n neuronen, ReLU)` → optioneel `Dropout` → `Dense (10, softmax)`. Optimizer Adam, loss sparse categorical crossentropy.

## 2. Hyperparameter tuning

**Methode:** een systematische *one-factor-at-a-time* grid search. Vanuit een vaste basisconfiguratie (`basis` in `config.json`) verandert het script steeds één hyperparameter over een vooraf gekozen bereik (`experimenten` in `config.json`). Alle andere instellingen blijven gelijk. Zo is elk verschil in resultaat direct terug te voeren op die ene instelling.

| Hyperparameter | Basis | Gezocht bereik | Waarom dit bereik |
| :--- | :--- | :--- | :--- |
| Epochs | – | 1 t/m 30 (elke epoch gemeten) | vinden waar underfitting overgaat in overfitting |
| Train size | 54.000 | 500, 2.000, 10.000, 54.000 | effect van hoeveelheid data op overfitting |
| Neuronen | 64 | 4, 16, 64, 256 | van te klein (underfitting) tot groot (overfitting) |
| Learning rate | 0,001 | 0,0001, 0,001, 0,01, 0,05 | factor 10 per stap; van te traag tot instabiel |
| Dropout | 0,0 | 0,0, 0,2, 0,5 | geen, matige en sterke regularisatie |

Vast voor alle runs: batch size 32, seed 42. Samen zijn dat 16 runs (1 hoofdrun + 15 experimentruns).

**Waarom geen volledige grid search?** Alle combinaties (4 × 4 × 4 × 3 = 192 runs) kosten veel rekentijd. One-factor-at-a-time laat per instelling het effect zien. Daarmee kun je beter uitleggen *waarom* iets werkt. Het nadeel is dat combinaties van instellingen (bijvoorbeeld 256 neuronen + dropout) niet getest worden. Dat staat als volgende stap in de experiment-log.

**Gevonden beste instelling (gekozen op laagste val loss):** 64 neuronen, learning rate 0,001, **dropout 0,2**, 20 epochs.

## 3. Modelprestaties en leergedrag

**Observability:** per epoch slaat het script `loss`, `accuracy`, `val_loss` en `val_accuracy` op voor elke run, en bij het hoofdmodel ook de test accuracy. Die leercurves staan in `website/data.js` en worden als grafieken getoond op `website/index.html`.

**Automatische diagnose van over- en underfitting** (regels in `config.json` → `beoordeling`):
- *overfitting*: train accuracy − val accuracy > 3 procentpunt, **of** de laatste val loss ligt > 25% boven het minimum
- *underfitting*: val accuracy < 97%
- *goed*: geen van beide
- *goede zone*: alle epochs waarbij de val loss maximaal 5% boven het minimum ligt

**Resultaten:**

| Run | Instelling | Train | Val | Test | Val loss min → eind | Label |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Hoofdmodel | basis, 30 epochs | 99,9% | 97,5% | 97,3% | 0,090 → 0,140 | overfitting (beste epoch 7) |
| Weinig data | train size 500 | 100% | 86,9% | 84,5% | 0,455 → 0,457 | overfitting |
| Klein model | 4 neuronen | 87,3% | 89,0% | 86,9% | 0,393 → 0,393 | underfitting |
| Groot model | 256 neuronen | 99,9% | 98,1% | 98,2% | 0,085 → 0,114 | overfitting |
| Hoge lr | lr 0,05 | 86,5% | 89,0% | 87,7% | 0,444 → 0,637 | instabiel |
| **Gekozen** | **dropout 0,2** | **98,0%** | **97,9%** | **97,7%** | **0,078 → 0,081** | **goed** |

Alle runs staan in [experiment_log.csv](experiment_log.csv).

**Over- en underfitting:**
- Het basismodel overfit na epoch 7–8. De training loss daalt door tot 0,005, maar de validation loss stijgt van 0,090 naar 0,140. De test accuracy blijft rond 97%.
- Te weinig data (500 plaatjes) geeft de sterkste overfitting: 100% train, 84,5% test.
- Te weinig neuronen (4) geeft underfitting: het model haalt zelfs op de trainingsdata maar 87%.

**Gebruikte regularisatie en early stopping, en waarom:**
- **Early stopping (handmatig):** het hoofdmodel bewaart de gewichten van de epoch met de laagste val loss (epoch 7). Die worden gebruikt voor de minigame op de website. Reden: de leercurve laat zien dat het model na epoch 8 alleen nog de trainingsdata uit zijn hoofd leert.
- **Dropout 0,2:** dit gekozen model haalt de laagste val loss van alle runs, en de val loss stijgt bijna niet meer (0,078 → 0,081). Train en val liggen bijna gelijk (98,0% vs 97,9%). Dropout 0,5 is te sterk: de train accuracy zakt naar 94%.

## 4. De scripts uitvoeren

Vanuit de map `docs/Wisdom`:

1. Virtuele omgeving maken (Python 3.12):
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (macOS/Linux)
   ```
2. Libraries installeren met vaste versies:
   ```
   pip install -r requirements.txt
   ```
3. Training starten (MNIST wordt de eerste keer automatisch gedownload):
   ```
   python train.py --config config.json
   ```
   Dit draait alle 16 runs en duurt ongeveer 15–30 minuten op een laptop-CPU.
4. Resultaten bekijken: open `website/index.html` in de browser.

**Eigen experiment draaien:** kopieer `config.json` naar bijvoorbeeld `config_dropout.json`, pas de waarden aan en draai `python train.py --config config_dropout.json`. Je hoeft de code niet aan te passen.

**Wat het script vastlegt voor reproduceerbaarheid:** in `website/data.js` → `meta` staan de git-commit (met `-gewijzigd` erachter als `train.py` of de config niet gecommit is), de datum, de Python-, TensorFlow- en NumPy-versie en de volledige gebruikte config.

## 5. Reproduceerbaarheid

**Maatregelen in de code:**
- `tf.keras.utils.set_random_seed(42)` vóór elk model. Dit zet de seeds van Python, NumPy en TensorFlow, zodat elke run met dezelfde startgewichten en dezelfde volgorde van batches begint.
- Een vaste split zonder shuffle.
- Library-versies vastgezet in `requirements.txt` (TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.5.4, Python 3.12.10).
- Het script schrijft de commit, de versies en de volledige config mee in de output.

**Getest:** op 9 november 2026 heb ik de resultaten van 2 november (de cijfers in de experiment-log) vergeleken met een nieuwe run van het aangepaste script met `config.json`:

| Wat | Resultaat |
| :--- | :--- |
| Train/val/test accuracy van alle 16 runs | identiek |
| Modelgewichten van het hoofdmodel | identiek |
| Aantal fouten op de testset | 286 = 286 |
| Leercurves (loss en accuracy per epoch) | identiek; grootste verschil 0,000005, alleen door afronding in de oude versie |
| Duur van een volledige run | ±8 minuten (laptop-CPU) |

**Conclusie:** een nieuwe run levert precies hetzelfde model en dezelfde scores op. Dit is getest op dezelfde laptop (CPU). Op een andere computer of met een GPU kunnen de laatste decimalen iets anders uitvallen, omdat de rekenvolgorde daar anders kan zijn.
