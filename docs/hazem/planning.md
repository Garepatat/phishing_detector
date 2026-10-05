# Planning: Deep Learning Fundamentals Project

## eind doel

hoe zorg ik dat een model goed blijft presteren op nieuwe data, in plaats van alleen de trainingsdata uit het hoofd te leren.
 
## Wat ik ga doen
 
Ik onderzoeken **overfitting en generalisatie** in neural networks: waarom een model soms té goed wordt in het onthouden van trainingsdata, waardoor het slecht presteert op nieuwe data — en hoe je dit oplost.
 
### Topic
*Van fit naar overfit — hoe modelcapaciteit en regularisatie de generalisatie van een neural network beïnvloeden*
 
### Aanpak
Ik bouwen een classificatiemodel (bijv. filmreviews classificeren als positief/negatief, IMDB-dataset), laten zien wanneer en waarom het gaat overfitten, en pas vervolgens techniek toe om dit tegen te gaan. Dit dekt de stof uit DLWP ch. 1, 2, 4 en 5.
 
### Startpunt
Ik hebben geen voorkennis van deep learning. Elke week bouw ik dus bewust op elkaar voort — eerst begrippen, dan een werkend model, dan het probleem aantonen, dan oplossen.
 
---
 
## Sprint 1 (week 1–3): Fundamenten + een werkend model
 
### Week 1 — Basisbegrippen
 
#### Doel
Snappen wat een neural network doet, voordat ik gaan coderen.
 
#### Te leren
- Wat machine learning is (regels *ontdekken* i.p.v. handmatig programmeren)
- Wat een tensor is (container voor getallen: vector, matrix, etc.)
- Wat een layer (laag) is en hoe een netwerk uit lagen bestaat
- Wat weights (gewichten) zijn — de "kennis" van het model
- Wat een loss function is (meetlat voor hoe fout het model zit)
- Wat gradient descent is (hoe het model zichzelf bijstelt)
#### Op te leveren
Document/uitleg van deze begrippen met een eigen voorbeeld. Geen code nodig.
 
### Week 2 — Eerste werkend model
 
#### Doel
Een classificatiemodel bouwen en trainen.
 
#### Te leren
- Data voorbereiden voor een netwerk (tekst → getallen)
- Een model compileren (optimizer, loss function, metric kiezen)
- Wat epochs en batch size zijn
- Trainen met `model.fit()`
#### Op te leveren
Werkend model (Python/Keras) met een eerste accuracy-score.
 
### Week 3 — Overfitting zichtbaar maken
 
#### Doel
Het model bewust te lang trainen en overfitting aantonen.
 
#### Te leren
- Training set vs validation set vs test set
- Training loss vs validation loss plotten en aflezen
- Het omslagpunt herkennen waar het model begint te overfitten
#### Op te leveren
Grafieken (loss curves) die overfitting duidelijk laten zien, met uitleg.
 
---
 
## Sprint 2 (week 4–6): Begrijpen en oplossen
 
### Week 4 — Waarom overfitting gebeurt
 
#### Doel
Dieper begrip van de oorzaak, niet alleen het symptoom.
 
#### Te leren
- Underfitting vs overfitting
- Model capacity (hoeveel een model kan "onthouden")
- Waarom grotere modellen sneller overfitten
#### Op te leveren
Vergelijking van 3 modelgroottes (klein/normaal/groot) en hoe snel elk overfit.
 
### Week 5 — Regularisatie toepassen
 
#### Doel
Technieken toepassen die overfitting tegengaan.
 
#### Te leren (kies 2–3)
- Dropout (willekeurig neuronen uitzetten tijdens training)
- L2 regularization / weight decay (straf op te grote gewichten)
- Early stopping (stoppen zodra validation loss weer stijgt)
#### Op te leveren
Model met regularisatie + vergelijking met de ongeregulariseerde versie uit week 3.
 
### Week 6 — Validatie verbeteren + afronding
 
#### Doel
De evaluatiemethode zelf kloppend maken en alles samenvatten.
 
#### Te leren
- K-fold cross-validation (betrouwbaarder evalueren bij weinig data)
- Een common-sense baseline opstellen (wat scoort een "domme" oplossing?)
#### Op te leveren
Eindversie met K-fold validation + samenvatting van wat er over de 6 weken is geleerd en welke techniek het beste werkte.
 