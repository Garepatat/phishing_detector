## 1. Hoofdvraag

*Voor: mijn docent en mijzelf, als terugblik op mijn learning group over overfitting en als startpunt voor de volgende.*

### Hoofdvraag
> **Ik wilde leren hoe ik een model maak dat goed werkt op nieuwe data, in plaats van de trainingsdata uit het hoofd te leren. In hoeverre heb ik dat bereikt, en waardoor?**

### Deelvragen
1. Wat wilde ik leren, en hoe wilde ik dat bereiken?
2. Heb ik mijn planning gevolgd? Zo nee, waarom niet?
3. Wat neem ik hiervan mee naar mijn volgende learning group?

### Aanpak
Ik vergelijk mijn planning met wat ik echt heb gedaan in mijn weekdocumenten, en leg dat naast de feedback die ik kreeg. Zo baseer ik mijn antwoord op bewijs en niet alleen op mijn gevoel.

## 2. Wat wilde ik leren, en hoe wilde ik dat bereiken?

### Wat ik wilde leren
Mijn doel was: **hoe zorg ik dat een model goed blijft presteren op nieuwe data, in plaats van alleen de trainingsdata uit het hoofd te leren?** Dat probleem heet overfitting. Ik wilde begrijpen waarom het gebeurt, het zelf zien gebeuren en het daarna oplossen.

### Hoe ik dat wilde bereiken
Ik had geen voorkennis van deep learning. Daarom wilde ik stap voor stap opbouwen, met het boek *Deep Learning with Python* (hoofdstuk 1, 2, 4 en 5) als basis. Dit was mijn planning per week:

**Mijn planning (6 weken)**

| Week | Sprint | Wat ik ging doen | Wat ik ging opleveren |
|---|---|---|---|
| 1 | 1 | Basisbegrippen leren (tensor, layer, loss, gradient descent) | Uitleg van de begrippen met eigen voorbeelden |
| 2 | 1 | Eerste model bouwen dat filmreviews beoordeelt (IMDB) | Werkend model met een eerste accuracy |
| 3 | 1 | Overfitting zichtbaar maken door te lang te trainen | Grafieken van training- en validation loss |
| 4 | 2 | Begrijpen waarom overfitting gebeurt | Vergelijking van een klein, normaal en groot model |
| 5 | 2 | Overfitting oplossen met regularisatie (dropout, early stopping) | Model met regularisatie, vergeleken met week 3 |
| 6 | 2 | Betrouwbaarder meten (K-fold) en afronden | Eindversie en samenvatting |

## 3. Heb ik mijn planning gevolgd?

**Nee.** Zo ziet mijn planning eruit naast wat ik echt heb gedaan:

| Week | Gepland | Wat ik echt deed |
|---|---|---|
| 1 | Basisbegrippen leren | Niets. Ik wist niet wat ik moest doen |
| 2 | Eerste model bouwen | De begrippen opgeschreven, maar nog niet echt geleerd |
| 3 | Overfitting zichtbaar maken | De begrippen echt geleerd, en daarna pas begonnen met werken |
| Daarna | Week 4 t/m 6: oorzaak, oplossen, afronden | Model gebouwd (88,5%), overfitting aangetoond, feedback verwerkt in een app. Overfitting **oplossen** is niet gelukt |

### Waarom niet?
**Hoofdoorzaak:** ik ben te laat begonnen, omdat ik in week 1 niet wist wat mijn eerste stap was.

**Bijzaken** (gevolgen van de hoofdoorzaak):
- Ik schreef de begrippen op maar leerde ze niet, dus moest ik het opnieuw doen.
- Ik liep twee weken achter, waardoor ik niet meer toekwam aan overfitting oplossen.
- Ik liep ook achter omdat ik me niet aan de planning heb gehouden.

## 4. Waarom overfitting ertoe doet

Modellen zoals het mijne worden in het echt gebruikt om reviews, klachten en berichten automatisch te beoordelen. Een model dat overfit, leert toeval uit de trainingsdata. Mijn model gaf bijvoorbeeld een negatieve betekenis aan de naam "olivia". In de echte wereld kan dat betekenen dat een model mensen oneerlijk beoordeelt op hun naam of schrijfstijl, zonder dat iemand het merkt.

## 5. Kritisch op mijn bronnen en AI

- **Het boek** (*Deep Learning with Python*) is betrouwbaar, want het is geschreven door de maker van Keras. Maar het IMDB-voorbeeld is schone schooldata. Mijn 88,5% zegt dus weinig over echte reviews.
- **Feedback** heb ik getest in plaats van overgenomen. Iemand zei "probeer 5 epochs", maar mijn meting liet zien dat het slechter was (87,4% tegenover 88,5%).
- **AI** heb ik veel gebruikt voor code en uitleg. Wat de AI zei, heb ik gecontroleerd met mijn eigen experimenten. Maar ik liet de AI te veel zelf doen, waardoor ik niet alles even goed begreep.

## 6. Wat ik volgende sprint beter ga doen

| Advies | Waarom |
|---|---|
| Vóór week 1 mijn eerste concrete stap opschrijven | Mijn hoofdoorzaak: ik wist in week 1 niet wat ik moest doen |
| Leren door te doen, niet alleen opschrijven | Ik schreef begrippen op zonder ze te snappen en moest het overdoen |
| Elke week mijn planning checken: loop ik op schema? Zo nee, waarom niet? | Ik hield me niet aan mijn planning en merkte te laat dat ik achterliep |
| Een moeilijker onderwerp kiezen | Feedback: overfitting was te makkelijk |
| Vooraf een meetbaar doel stellen | Feedback op mijn presentatie: zo kan ik meten of ik beter word |
| Samenwerken met AI in plaats van AI alles te laten doen | Ik liet de AI te veel doen en begreep daardoor niet alles |