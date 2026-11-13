# Validation Analysis: MNIST-cijferherkenning

Dit document vergelijkt zes kandidaat-modellen voor het herkennen van handgeschreven cijfers (0–9). De cijfers komen uit [evaluate.py](evaluate.py); de ruwe resultaten staan in [validatie_resultaten.json](validatie_resultaten.json).

## 1. Validatieopzet

**Kandidaten.** Alle modellen hebben dezelfde basisvorm: `Flatten (784)` → `Dense (n, ReLU)` → optioneel `Dropout` → `Dense (10, softmax)`, met Adam (learning rate 0,001) en batch size 32. Ze zijn gekozen uit de experimenten in de [experiment-log](experiment-tracking-log.md), aangevuld met de combinatie die daar als volgende stap stond (F).

| Kandidaat | Neuronen | Dropout | Epochs | Herkomst |
| :--- | :--- | :--- | :--- | :--- |
| A. Basis | 64 | 0,0 | 20 | run 007 |
| B. Website-model | 64 | 0,0 | 7 (beste epoch) | run 003; draait nu op de website |
| C. 256 neuronen | 256 | 0,0 | 20 | run 011 |
| D. Dropout 0,2 | 64 | 0,2 | 20 | run 017 (gekozen in de experiment-log) |
| E. Dropout 0,5 | 64 | 0,5 | 20 | run 018 |
| F. 256 + dropout 0,2 | 256 | 0,2 | 20 | nieuw |

**Hoe is de vergelijking eerlijk gemaakt?**
- Alle modellen zijn getraind op **dezelfde 54.000 trainingsplaatjes** met **seed 42**, en getest op **dezelfde 10.000 plaatjes** van de officiële MNIST-testset. Die testset hebben de modellen nooit gezien tijdens het trainen, en hij is geschreven door andere mensen dan de trainingsset.
- Model B is niet opnieuw getraind. Het gebruikt de gewichten uit `website/data.js`, dus precies het model dat bezoekers van de website gebruiken.
- Controle: A, C, D en E geven exact dezelfde test-accuracy als in de experiment-log (97,29%, 98,24%, 97,68%, 97,05%). De opzet is dus reproduceerbaar.
- Ik kies op **validation**-cijfers. De testset gebruik ik om te controleren, niet om te kiezen. In de matrix staan beide.

**Gemeten criteria.**

| Criterium | Hoe gemeten |
| :--- | :--- |
| Val / test accuracy | % goed op de validatieset (6.000) en de testset (10.000) |
| Macro-F1 | gemiddelde F1-score over de 10 cijfers; elk cijfer telt even zwaar |
| Slechtste cijfer | accuracy op het cijfer waar het model het slechtst in is |
| Verschil tussen schrijvers | accuracy op de eerste vs tweede helft van de testset. Die helften komen uit verschillende NIST-bronnen, dus van andere groepen schrijvers. |
| Robuustheid ruis | accuracy als er willekeurige ruis (std 0,3) over de plaatjes ligt |
| Robuustheid verschuiving | accuracy als het cijfer 2 pixels naar rechtsonder is geschoven |
| Zekere fouten | aantal fouten waarbij het model > 90% zeker was |
| Kosten | aantal parameters, trainingstijd, tijd om 1.000 plaatjes te voorspellen (laptop-CPU) |

## 2. Validation Matrix

| Model | Val acc | Test acc | Macro-F1 | Slechtste cijfer | Helft 1 / helft 2 | Ruis | Verschoven | Zekere fouten | Parameters | Training | Voorspellen /1000 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Basis** | 97,42% | 97,29% | 0,973 | 7: 94,7% | 96,3% / 98,3% | 55,0% | 54,9% | 130 | 50.890 | 36 s | 7 ms |
| **B. Website-model** | 97,25% | 97,14% | 0,971 | 2: 93,5% | 96,2% / 98,0% | 56,8% | 54,3% | 78 | 50.890 | (13 s)¹ | 6 ms |
| **C. 256 neuronen** | 98,07% | **98,24%** | **0,982** | 7: 96,5% | 97,6% / 98,9% | 72,5% | **58,5%** | 103 | 203.530 | 62 s | 11 ms |
| **D. Dropout 0,2** | 97,90% | 97,68% | 0,977 | 9: 96,0% | 96,7% / 98,7% | 61,1% | 53,3% | 82 | 50.890 | 44 s | 8 ms |
| **E. Dropout 0,5** | 97,45% | 97,05% | 0,970 | 9: 94,7% | 96,0% / 98,1% | 49,7% | 49,4% | 75 | 50.890 | 39 s | 7 ms |
| **F. 256 + dropout 0,2** | **98,35%** | 98,14% | 0,981 | 7: **97,1%** | 97,4% / 98,8% | **80,2%** | **58,5%** | **71** | 203.530 | 49 s | 7 ms |

¹ Geschat: 7 van de 20 epochs. Model B is niet opnieuw getraind.

**Kwalitatieve aspecten**

| Model | Overfitting (uit experiment-log) | Uitlegbaarheid | Opmerking |
| :--- | :--- | :--- | :--- |
| A | ja, val loss stijgt na epoch 7 | hoog: 64 neuronen, gewichten zijn als plaatjes te bekijken | – |
| B | nee, gestopt op beste epoch | hoog | draait nu op de website |
| C | ja, val loss stijgt na epoch 5 | middel: 256 neuronen zijn lastiger één voor één te bekijken | – |
| D | nee, val loss blijft vlak | hoog | dropout maakt het gedrag niet minder uitlegbaar |
| E | nee, maar leert te weinig (train 94%) | hoog | – |
| F | niet gemeten² | middel | – |

² Voor F heb ik nog geen leercurve opgeslagen. Train- en val-accuracy liggen dicht bij elkaar (98,35% val). Dat wijst op weinig overfitting, maar het is nog niet bewezen met een leercurve.

## 3. Afwegingen en advies

### Afwegingen

**1. Accuracy: C en F zijn duidelijk beter dan de 64-neuronen-modellen.** Op de testset maken C en F 176 en 186 fouten, tegenover 232 voor D en 286 voor het huidige website-model B. Tussen C en F zit 0,1 procentpunt, dat zijn 10 plaatjes. Dat valt binnen het toeval van één seed. Op de validatieset, waarop ik kies, is F beter (98,35% vs 98,07%).

**2. Robuustheid: F is veruit het beste bij ruis.** Met ruis houdt F 80% over, C 72%, en de modellen met 64 neuronen maar 50–61%. Dropout en een groter model vullen elkaar hier aan: het netwerk leunt niet op een paar losse pixels.

**3. Bij verschuiving zakken alle modellen in tot ongeveer 50–58%.** Dit is de belangrijkste zwakte die de matrix laat zien. Een Dense-netwerk kijkt naar vaste pixelposities. Een cijfer dat 2 pixels opzij staat, is voor het model een ander plaatje. Geen van de zes kandidaten lost dit op. De website vangt dit gedeeltelijk op: een getekend cijfer wordt eerst bijgesneden, verkleind en op zijn zwaartepunt gecentreerd, net als bij MNIST. Bij invoer zonder die voorbewerking, zoals een scheef gescand formulier, is dit wel een groot risico.

**4. Eerlijkheid: verschil tussen cijfers en tussen schrijvers.**
- Elk model is het slechtst in één bepaald cijfer: de 7, 9 of 2. Bij het huidige website-model gaat 1 op de 15 tweeën fout (93,5%), terwijl 99% van de enen goed gaat. F heeft het kleinste verschil: het slechtste cijfer zit nog op 97,1%.
- Alle modellen scoren 1,3 tot 2,1 procentpunt slechter op de eerste helft van de testset dan op de tweede helft. Die helften zijn door andere groepen mensen geschreven. Het model werkt dus aantoonbaar niet voor iedereen even goed, ook al is niet bekend welke kenmerken die groepen hebben. F en C hebben het kleinste verschil (1,4 en 1,3 pp).

**5. Zekere fouten zijn de gevaarlijkste fouten.** Een fout waarbij het model twijfelt, kun je opvangen door een mens te laten meekijken. Een fout waarbij het model meer dan 90% zeker is, valt niemand op. F maakt de minste zekere fouten (71), C de meeste op A na (103). Het grote model zonder dropout is dus vaker "overtuigd fout".

**6. Kosten zijn geen beslissende factor.** F heeft 4× zoveel parameters als D (204k vs 51k, ongeveer 0,8 MB), maar traint nog steeds binnen een minuut en voorspelt 1.000 plaatjes in 7 ms. Voor een website of een gewone laptop maakt dat niets uit. Alleen op een heel klein apparaat (bijvoorbeeld een microcontroller) zou D dan een betere keuze zijn.

**7. Uitlegbaarheid gaat iets achteruit.** Met 64 neuronen kun je de gewichten van elk neuron nog als 64 plaatjes bekijken. Bij 256 kan dat ook, maar dan wordt het minder overzichtelijk. Dat verschil is klein: het blijft een netwerk met één verborgen laag.

### Eindadvies

**Gekozen model:** **F. 256 neuronen + dropout 0,2 (20 epochs)**

**Onderbouwing:**
- **Hoogste validation accuracy** (98,35%). Daarop kiezen we, en de testset bevestigt het (98,14%, 186 fouten tegenover 286 bij het huidige website-model).
- **Eerlijkst verdeeld over cijfers:** het slechtste cijfer zit op 97,1%. Geen enkel cijfer wordt duidelijk slechter behandeld.
- **Meest robuust bij ruis** (80% vs 72% voor C en 57% voor het huidige website-model) en **de minste zekere fouten** (71). Fouten van F zijn dus vaker te herkennen, omdat het model dan twijfelt.
- Combineert de twee lessen uit de experiment-log: meer neuronen geven een hogere accuracy, dropout houdt overfitting tegen.
- De kosten zijn hoger, maar blijven ruim binnen wat een laptop of webbrowser aankan.

**Waarom niet de runner-up, C (256 neuronen zonder dropout)?**
C heeft op de testset 10 plaatjes meer goed dan F. Toch kies ik C niet:
1. Op de **validatieset**, waarop we kiezen, is C slechter (98,07% vs 98,35%). Het kleine voordeel op de testset valt binnen het toeval en mag de keuze niet bepalen. Anders gebruiken we de testset alsnog om te kiezen.
2. C **overfit aantoonbaar**: in run 011 stijgt de val loss vanaf epoch 5. Wie langer traint of de data iets verandert, krijgt dus waarschijnlijk een slechter model.
3. C maakt **45% meer zekere fouten** (103 vs 71) en is **minder robuust bij ruis** (72,5% vs 80,2%). Voor gebruikers zijn dat de fouten die het meest schaden: ze zijn niet te herkennen.

**Waarom niet D (het model dat de experiment-log koos)?** D was de beste keuze binnen de toen geteste opties. F is de combinatie die de log als volgende stap noemde, en scoort op alle criteria behalve kosten beter.

**Gevolgen en beperkingen van dit advies:**
- Ook F herkent een verschoven cijfer maar in 58% van de gevallen. Het model is dus afhankelijk van de voorbewerking die cijfers centreert. De website doet dat al. Elke andere toepassing moet dat ook doen. Een structurele oplossing is een convolutioneel netwerk (CNN). Dat valt buiten deze vergelijking en is de volgende stap.
- F is getest met één seed. Om zeker te weten dat F echt beter is dan C, moet ik beide met meerdere seeds draaien.
- Voor F is nog geen leercurve vastgelegd. Voordat F op de website komt, moet ik `train.py` met deze instellingen draaien, zodat de overfitting-zones ook voor F te zien zijn.
