# Analyse en advies: wat kan ik leren van mijn learning group "overfitting"?

**Learning group:** Foundations & fundamentals of deep learning (DLWP hoofdstuk 1, 2, 4, 5)

**Mijn onderdeel:** overfitting

---

## 1. Onderzoeksvraag

> **Hoe heb ik een goedeindresultaat opgeleverd terwijl ik de eerste anderhalf tot 2 weken bijna niks deed, en wat ga ik volgende learning group beter doen?**

Deelvragen:
1. Wat ging goed, en wat is daarvan de oorzaak?
2. Wat ging niet goed, en wat is het kernprobleem daarachter?
3. Hoe betrouwbaar waren mijn bronnen en de AI-output die ik gebruikte?
4. In welke maatschappelijke context speelt mijn onderwerp (sentimentanalyse en overfitting)?

## 2. Aanpak en waarom ik die kies

Ik heb dit onderzoek gedaan als **document-analyse van mijn eigen werk**, aangevuld met **feedback van anderen**:

| Bron | Wat het laat zien |
|---|---|
| `planning.md` | Wat ik van plan was (6 weken, 2 sprints) |
| `week 1/firstWeek.md` t/m `week 3/thirdWeek.md` | Wat ik echt heb gedaan, per week |
| `week 3/results.json` | De meetresultaten van mijn experimenten |
| Feedback van docent, Wisdom en teamgenoten (week 1 t/m 3) | Hoe anderen mijn werk zagen tijdens de learning group |
| Feedback op mijn eindpresentatie | Hoe anderen het eindresultaat zagen |

**Waarom deze aanpak:** de vraag gaat over mijn eigen proces, dus mijn eigen bestanden zijn het beste bewijs: ze zijn op het moment zelf geschreven en niet achteraf mooier gemaakt. Alleen mijn eigen mening is te eenzijdig. Daarom leg ik mijn planning naast wat er echt gebeurd is, en vergelijk ik dat met de feedback van anderen.

**Hoe ik het kernprobleem vind:** ik zet alle problemen op een rij en stel bij elk de vraag: *"Als ik dit oplos, verdwijnen de andere problemen dan ook?"* Zo ja, dan is het een hoofdprobleem. Zo nee, dan is het een bijzaak.

## 3. Wat ging goed, en waarom

| Wat ging goed | Bewijs | Oorzaak |
|---|---|---|
| Ik heb zonder voorkennis een werkend model gebouwd | Test accuracy 87,8% in week 2, 88,5% in week 3 | Ik volgde een bewezen voorbeeld uit het boek (IMDB, hoofdstuk 4) en bouwde elke week verder op de vorige |
| Ik heb overfitting echt aangetoond | Validation loss stijgt na epoch 3; training accuracy gaat naar 99,6% terwijl validation zakt naar 87,6% | Ik heb een aparte validation set gebruikt en elk experiment 3 keer gedraaid |
| Feedback heb ik getest in plaats van blind overgenomen | Advies "probeer 5 epochs": 5 epochs gaf 87,4%, slechter dan 3 (88,5%) | Ik heb de feedback als hypothese behandeld en gemeten |
| Mijn resultaat is eerlijk vergeleken | Woordenlijst 70,2%, Naive Bayes 84,0%, logistic regression 88,1%, mijn netwerk 88,5% | Ik wilde weten of deep learning hier echt iets toevoegt (antwoord: maar een klein beetje) |
| Mijn werk was te begrijpen voor anderen | Presentatiefeedback: "goed dat je kunt zien hoe het model tot een antwoord komt", "visuals zijn sterk", "interactief: je kunt zelf met de AI experimenteren", "het geheel voelt compleet aan" | Docent vroeg om een echte UI; ik heb uitleg (waarom gaat de AI fout?) in de app zelf gezet en een live demo gegeven |

## 4. Wat ging niet goed: hoofd- en bijzaken

**Feit:** mijn planning had 6 weken. Ik heb week 1 en 2 amper wat gedaan. In week 1 kreeg ik al de feedback dat ik achterliep.

### Hoofdprobleem

> **Ik ben te laat echt begonnen, omdat ik in de eerste week niet wist wat ik concreet moest doen.** Ik had wel een planning, maar geen duidelijke eerste stap. Daardoor ging week 1 & 2 grotendeels verloren, en die achterstand heb ik niet meer ingehaald.

Bewijs: in week 1 leverde ik alleen begrippen op, en de feedback was letterlijk *"je loopt achter, houd je aan je planning"*. Alles daarna schoof op.

### Bijzaken (gevolgen of losse problemen)

| Bijzaak | Waarom het een bijzaak is |
|---|---|
| Geen buffer in de planning voor feedback | Week 3 ging bijna helemaal naar vijf feedbackpunten. Dat maakte de achterstand groter, maar was niet de oorzaak ervan |
| Geen concreet doel voor de nauwkeurigheid (presentatiefeedback) | Daardoor kon ik niet meten of ik "goed genoeg" was. Maakt het werk minder scherp, maar veroorzaakte de vertraging niet |
| Technische problemen (Python 3.15 te nieuw voor TensorFlow, bestanden in VS Code krijgen) | Eenmalig opgelost; vertraging, geen oorzaak |
| Te veel emoji in de presentatie (presentatiefeedback) | Gaat over uitstraling, niet over de inhoud |
| Ik heb nooit Python geprogrammeerd | Dit is mijn startpunt, geen fout. Juist daarom had ik een duidelijke eerste stap nodig |

**Conclusie:** als ik alleen de bijzaken oplos (bijvoorbeeld een buffer-week), blijf ik alsnog te laat beginnen. Als ik het hoofdprobleem oplos (vanaf dag 1 weten wat ik ga doen), heb ik tijd over om ook de bijzaken op te vangen.

### Wat anderen zeiden over de moeilijkheid

Ik kreeg ook de feedback dat **overfitting een te makkelijk onderwerp** was. Dat klopt met wat ik zelf zie: ik volgde een bekend voorbeeld uit het boek en mijn resultaat lijkt sterk op dat van het boek. Het laat zien dat ik de basis beheers, maar nog niet dat ik een onbekend probleem zelf kan oplossen.

## 5. Kritisch naar mijn bronnen en AI-output

**Het boek (Deep Learning with Python, Chollet).** Betrouwbaar: geschreven door de maker van Keras en veel gebruikt in het onderwijs. Maar het IMDB-voorbeeld is een *schoolvoorbeeld*: de data is netjes, precies 50/50 positief en negatief, en alleen Engelse filmreviews. Mijn 88,5% zegt dus weinig over hoe goed dit model werkt op echte reviews van bijvoorbeeld een webwinkel of op Nederlandse tekst.

**Feedback.** Ook feedback heb ik gecontroleerd. "Probeer 5 epochs" klonk logisch, maar mijn meting liet zien dat het slechter was. Een idee is pas waar als het gemeten is.

**AI-output (Claude).** Ik heb AI veel gebruikt: voor code, uitleg en het verwerken van feedback. Daar ben ik kritisch op geweest:
- **Gecontroleerd door te meten:** de keuze voor 3 epochs komt niet van de AI, maar uit mijn eigen experiment (3 runs, gemiddeld, gekozen op de validation set en niet op de testset).
- **Gecontroleerd met de data:** de AI-uitleg "dit woord is negatief" heb ik nagekeken in de word explorer. Het woord "olivia" stond in maar 36 reviews, precies 50/50, en toch gaf het model er een negatieve betekenis aan. De uitleg van het model klopte dus niet altijd met de werkelijkheid.
- **Grenzen eerlijk benoemd:** de AI noemde BERT als beter alternatief. Dat heb ik niet zelf getest, en dat zeg ik er ook bij.
- **Waar ik minder kritisch was:** een deel van de code (vooral de app) heb ik door de AI laten schrijven en daarna laten uitleggen. Het risico is dat mijn code meer laat zien dan ik zelf kan. Ik heb dit beperkt met een uitleg per regel (`codeExplanation.md`), maar de volgende keer wil ik eerst zelf een poging doen.

## 6. Maatschappelijke context

Sentimentanalyse wordt in het echt gebruikt om klantreviews, social media en klachten automatisch te beoordelen. Mijn onderzoek laat drie risico's zien die daar ook spelen:

1. **Overfitting op toeval kan oneerlijk zijn.** Mijn model gaf betekenis aan een naam ("olivia") die niets over de film zegt. In een echt systeem kan een model op dezelfde manier leren dat bepaalde namen, dialecten of schrijfstijlen "negatief" zijn. Dat is bias, en het raakt groepen mensen ongelijk.
2. **Het model mist betekenis.** "Not bad at all" wordt als negatief gelezen, omdat het model de woordvolgorde niet ziet. Wie sarcastisch, ontkennend of in een andere taal schrijft, wordt vaker verkeerd beoordeeld.
3. **Een hoge score geeft schijnzekerheid.** 88,5% klinkt goed, maar dat is gemeten op schone schooldata. Wie zo'n systeem inzet zonder het te testen op de echte doelgroep, neemt beslissingen op basis van een getal dat niet klopt.

Daarom vind ik **uitlegbaarheid** belangrijk (Responsible AI): doordat mijn app laat zien *waarom* het model iets kiest, zie je ook *wanneer* je het niet moet vertrouwen.

## 7. Advies voor de volgende learning group

In volgorde van belangrijkheid. Advies 1 lost het hoofdprobleem op; de rest ondersteunt dat.

| # | Advies | Onderbouwing |
|---|---|---|
| 1 | **Begin op dag 1: schrijf vóór de start de eerste concrete taak op (bijvoorbeeld "voorbeeld X draaien en uitleggen") en lever in week 1 al een klein werkend stukje code op.** | Mijn hoofdprobleem: week 1 wist ik niet wat ik moest doen en ging verloren. Die achterstand heb ik nooit ingehaald. |
| 2 | **Kies een moeilijker onderwerp, maar bouw het op vanuit wat ik nu kan.** | Feedback: overfitting was te makkelijk. Ik heb laten zien dat ik de basis goed kan; nu moet ik laten zien dat ik ook een onbekend probleem aankan. Mijn overfitting-kennis (validation set, eerlijk vergelijken) neem ik mee. |
| 3 | **Stel vooraf een meetbaar doel (bijvoorbeeld "minstens X% accuracy, beter dan logistic regression").** | Presentatiefeedback. Zonder doel kon ik niet zeggen of 88,5% goed genoeg was. Met een doel kan ik bij elke versie gericht meten of het beter wordt. |
| 4 | **Houd na elk feedbackmoment een halve week vrij in de planning.** | Week 3 ging volledig naar feedback. Dat was nuttig, maar het maakte mijn achterstand groter. |
| 5 | **Gebruik AI als docent, niet als schrijver: eerst zelf proberen, dan AI. Controleer elke bewering met een meting of bron.** | Waar ik meten combineerde met AI (epochs, "olivia") werd mijn werk sterker. Waar de AI code schreef, begreep ik het minder goed. |
| 6 | **Behoud wat werkte: interactieve demo, uitleg waarom het model iets kiest, en kijk vanaf het begin wie last kan hebben van fouten van het model.** | Dit kreeg de meeste positieve feedback. Bias en schijnzekerheid ontdekte ik pas in week 3; eerder had ik er mijn dataset en tests op kunnen kiezen. Presenteer met minder emoji voor een professionelere uitstraling. |

**Concreet voor mijn volgende learning group:** een moeilijker onderwerp, een eerste taak die al vaststaat vóór week 1, een meetbaar doel voor de nauwkeurigheid, een buffer na elk feedbackmoment, en een vaste regel in elk weekdocument: *"Wat heeft de AI gedaan, en hoe heb ik het gecontroleerd?"*
