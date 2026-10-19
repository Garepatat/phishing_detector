Je gebruikt TensorFlow om:
- Een neural network te bouwen.
- Het model te trainen.
- Het model te testen.
- Voorspellingen te maken.

Wat is Matplotlib?

Matplotlib is een bibliotheek waarmee je afbeeldingen en grafieken laat zien.

- om de handgeschreven cijfers zichtbaar te maken.
- plt is een afkorting voor matplotlib.pyplot


De MNIST-dataset bevat in totaal 70.000 afbeeldingen.
- 60 000 trainingdataset
- 10 000 testdataset
- 6000 validationset

- x_train	Afbeeldingen waarmee het model leert
- y_train	Correcte antwoorden bij die afbeeldingen
- x_test	Afbeeldingen waarmee je het model test
- y_test	Correcte antwoorden bij de testafbeeldingen

Stel dat x_train[0] een afbeelding bevat van het cijfer 5.
Dan staat in y_train[0] het getal 5.

Dus:
- x = de afbeelding
- y = het juiste antwoord
Dit heet supervised learning, omdat je het model tijdens het trainen voorbeelden geeft met de juiste antwoorden.

for epochs in [3, 10]?
Dit is een for-loop.

Je vertelt Python dat het hetzelfde experiment twee keer moet uitvoeren.


Met set_random_seed(42) probeer je ervoor te zorgen dat beide modellen met dezelfde willekeurige beginwaarden starten.


- Een neuron is een klein rekenelement in het netwerk dat getallen ontvangt, een berekening uitvoert en een uitkomst doorgeeft.
- Deze neuronen leren samen patronen herkennen in de afbeeldingen.


- Een optimizer past de interne gewichten van het netwerk aan.
- De loss function meet hoe verkeerd de voorspelde kansen zijn vergeleken met het juiste cijfer.

met accuracy zeg je dat je tijdens het trainen wilt weten hoeveel voorspellingen correct zijn.
Stel dat het model 100 afbeeldingen bekijkt en 95 correct herkent.


How the Neural Network Works    

Input: The model receives an image of a handwritten digit (28 × 28 pixels).

Pixel Values: The image is converted into 784 values between 0 and 1.
Elke pixel heeft een waarde tussen 0 en 255.

Hidden Layer: The 784 values are sent to 64 neurons.

Calculations: Each neuron multiplies the pixel values by weights, adds a bias and applies ReLU.

Neuron Outputs: The 64 neurons produce 64 new values.

Output Layer: The 10 output neurons use these values to calculate scores for digits 0–9.

Softmax: Converts the scores into probabilities.

Prediction: The model chooses the digit with the highest probability.

How the Model Learns

The model makes a prediction.

The loss function measures the error using the correct answer.

The Adam optimizer adjusts the weights and biases using backpropagation.

This process repeats during training, helping the model recognize digits more accurately