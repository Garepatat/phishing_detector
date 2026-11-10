# Reflectie artefact – Handwritten Digit Recognition

## Wat heb ik gemaakt?

Voor mijn Deep Learning-MVP heb ik met Python en TensorFlow een neuraal netwerk gebouwd dat handgeschreven cijfers van 0 tot en met 9 herkent. Ik heb daarvoor de MNIST-dataset gebruikt. Mijn onderzoeksvraag was hoe het aantal epochs de nauwkeurigheid en generalisatie van het model beïnvloedt. Daarom heb ik hetzelfde model getraind met 3 en met 10 epochs.

Het model haalt ongeveer 97% nauwkeurigheid op de testdata. Met 10 epochs steeg de trainingsnauwkeurigheid van 96,80% naar 99,25%, maar de testnauwkeurigheid ging maar van 96,89% naar 96,94%. De validatienauwkeurigheid was het hoogst bij epoch 5 (97,32%) en daalde daarna licht. Dat zijn tekenen van overfitting.

## Wat heb ik geleerd?

De belangrijkste les is dat meer trainen niet automatisch een beter model oplevert. Ik verwachtte dat 10 epochs duidelijk beter zou zijn dan 3, maar het model werd vooral beter in het onthouden van de trainingsdata en nauwelijks beter op nieuwe data. Door naar validatie- en testnauwkeurigheid te kijken en niet alleen naar trainingsnauwkeurigheid, begrijp ik nu wat overfitting in de praktijk betekent.

Daarnaast heb ik geleerd hoe ik een dataset inlaad en voorbereid, een eenvoudig neuraal netwerk bouw en train, verschillende resultaten meet en voorspellingen doe op nieuwe afbeeldingen. Dit was voor mij de eerste keer dat ik zelf een deep learning-model van begin tot eind heb gemaakt.

## Waar moet ik kritisch op zijn?

Ik ben te laat begonnen met mijn artefact. In de eerste week kreeg ik te horen dat ik achterstand opliep. Gelukkig heb ik die achterstand ingehaald, maar dat kostte extra tijd en druk die ik had kunnen voorkomen.

De oorzaak was dat ik te veel gefocust was op mijn project. Dit is mijn eerste jaar waarin ik tegelijk in een learning group en een project group werk. Ik heb onderschat hoeveel aandacht allebei nodig hebben en heb mijn tijd niet goed verdeeld. Ik moet een betere balans vinden, zodat het ene niet ten koste gaat van het andere.

## Hoe ga ik het aanpakken in de learning group?

Mijn doel is dat mijn learning group elke week genoeg aandacht krijgt, zodat ik niet opnieuw achterstand oploop. Dit ga ik daarvoor concreet doen:

- **Elke maandag mijn week plannen.** Op maandag zet ik in TickTick welke taken ik die week voor mijn artefact ga doen. Ik plan minimaal 6 uur per week in, verdeeld over 2 vaste momenten van 3 uur.
- **Mijn geplande uren vasthouden.** Die 6 uur gebruik ik alleen voor mijn artefact. Na elk moment vink ik de taak af in TickTick, zodat ik precies zie hoeveel uur ik eraan heb gewerkt.
- **Aan het eind van de week reflecteren.** Aan het eind van elke week kijk ik terug: loop ik achter in de learning group en hoeveel heb ik deze week gedaan? Op basis daarvan bepaal ik wat ik de volgende week beter kan doen en pas ik mijn planning aan.
- **In de eerste week een eerste versie maken.** Bij een nieuwe opdracht in de learning group heb ik aan het eind van de eerste week een eerste werkende versie, ook als die nog eenvoudig is.
- **Achterstand binnen 2 dagen melden.** Merk ik dat ik achterloop, dan meld ik dat binnen 2 dagen aan mijn docent, samen met een plan om het in te halen.