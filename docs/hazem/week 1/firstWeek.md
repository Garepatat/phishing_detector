# Documentation learning group

**Topic:** Foundations & fundamentals of deep learning
**My part:** overfitting

---

Voordat ik begin met bouwen wil ik eerst kennis leren over meerdere begrippen, bij elk begrip ga ik een voorbeeld bedenken zodat ik het beter kan onthouden, de begrippen zijn:

- Machine learning
- Tensor
- Layer
- Weights
- Loss function
- Gradient descent

---

### Machine learning

Normaal programmeer je: jij schrijft regels ("als x dan y"), de computer voert ze uit. Bij machine learning draai je dat om: je geeft de computer veel voorbeelden (input + het juiste antwoord), en de computer ontdekt zelf de regel.

Voorbeeld: in plaats van dat jij 1000 regels schrijft om te bepalen of een filmreview positief of negatief is ("als het woord 'geweldig' voorkomt, dan positief"), geef je het model 25.000 reviews mét het juiste label (positief/negatief), en het model zoekt zelf uit welke patronen daarbij horen.

---

### Tensor

Een tensor is gewoon een bak met getallen, in verschillende vormen:

- Eén getal = scalar (0D tensor) → bv. `5`
- Een rijtje getallen = vector (1D tensor) → bv. `[5, 2, 8]`
- Een tabel met getallen = matrix (2D tensor) → bv. een spreadsheet met rijen en kolommen
- Een plaatje = 3D tensor → hoogte × breedte × kleur (rood/groen/blauw per pixel)

Waarom belangrijk: alles wat een neural network doet, is uiteindelijk rekenen met deze bakken getallen. Een filmreview wordt omgezet naar een vector van getallen, een foto naar een 3D-tensor, etc. Het netwerk "ziet" nooit tekst of plaatjes — het ziet alleen tensors.

---

### Layer

Een layer is een stap die data transformeert: er gaat een tensor in, en er komt een andere tensor uit — hopelijk een versie die bruikbaarder is voor het probleem.

Zie het als een filter. Stel je hebt een foto van een hond. De eerste layer pikt misschien simpele dingen op (randen, kleuren). De volgende layer combineert die tot vormen (oren, poten). Een laatste layer combineert dat tot "dit is een hond". Een neural network = een stapel van dit soort layers achter elkaar.

---

### Weights (gewichten)

Dit zijn de getallen die het model leert. Elke layer heeft een set gewichten. Je kan het zien als de "kennis" van het model — in het begin zijn deze willekeurig (het model weet nog niks), en tijdens het trainen worden ze steeds een beetje bijgesteld zodat het model betere voorspellingen doet.

Concreet: een layer doet ongeveer `output = input × gewicht + bias`. Door te trainen vindt het model de juiste waarden voor die gewichten.

---

### Loss function

Dit is de meetlat voor hoe fout het model zit. Na elke voorspelling vergelijkt de loss function de output van het model met het juiste antwoord, en geeft daar een getal aan: hoe hoger, hoe slechter de voorspelling.

Voorbeeld: model voorspelt "80% kans positief" voor een review die eigenlijk negatief is → hoge loss (grote fout).

Voorspelt het "95% kans negatief" voor diezelfde negatieve review → lage loss (kleine fout).

---

### Gradient descent

Dit is hoe het model zichzelf bijstelt om de loss (de fout) steeds kleiner te maken.

Simpele analogie: stel je staat op een berg in de mist en wil naar het laagste punt (= laagste loss). Je voelt onder je voeten in welke richting het omlaag helt, en zet een klein stapje die kant op. Dat herhaal je steeds opnieuw. Gradient descent doet precies dit, maar dan met de gewichten van het model: na elke batch data kijkt het "in welke richting moet ik de gewichten aanpassen om de loss kleiner te maken", en zet een klein stapje die kant op.

---

### feedback die ik heb gekregen

ik heb nog niet zo veel dus ik heb ook niet veel feedback gekregen.

wat ik wel heb gekregen is dat ik achterloop en dat ik me echt moet houden aan me planning die ik heb gemaakt