# Handwritten Digit Recognition – MVP Presentation

## 1. What did I make?

For my Deep Learning MVP, I created a simple neural network that can recognize handwritten digits from 0 to 9.

I built this project using Python and TensorFlow.

I used the MNIST dataset, which contains thousands of images of handwritten digits. Each image is 28 by 28 pixels.

My goal was to see how well a neural network can recognize digits and whether training it for more epochs improves its accuracy.

## 2. How does my program work?

My program works in a few steps.

First, I load the MNIST dataset.

Then, I create a neural network that learns to recognize patterns in the images.

After that, I train the model using the training data.

Finally, I test the model using images it has not seen during training.

The model predicts which digit is shown in each image.

## 3. What did I investigate?

My research question was:

**How does the number of training epochs affect the accuracy and generalisation of a neural network for handwritten digit recognition?**

To investigate this, I trained the same neural network with two different numbers of epochs:

- 3 epochs
- 10 epochs

One epoch means the model goes through the entire training dataset once.

I wanted to find out whether more training would lead to better results.

## 4. What were my results?

These are the results of my experiment:

| Result | 3 Epochs | 10 Epochs |
|---|---|---|
| Training accuracy | 96.80% | 99.25% |
| Validation accuracy | 97.15% | 96.98% |
| Test accuracy | 96.89% | 96.94% |

After 3 epochs, the model achieved a test accuracy of 96.89%.

After 10 epochs, the test accuracy was 96.94%.

The training accuracy improved a lot, but the test accuracy improved only a little.

This means that training for more epochs did not make the model much better at recognizing new images.

## 5. What is overfitting?

One important thing I discovered was overfitting.

Overfitting happens when a model becomes very good at recognizing its training data but does not improve on new data.

In my experiment, the training accuracy increased to 99.25%, but the validation accuracy decreased slightly.

This shows signs of overfitting.

The highest validation accuracy was 97.32% at epoch 5.

After that, the model kept improving on the training data, but not on the validation data.

## 6. What did I achieve?

I successfully created a working neural network that recognizes handwritten digits.

I learned how to:

- Load and prepare a dataset.
- Build a simple neural network.
- Train a model using different numbers of epochs.
- Measure training, validation, and test accuracy.
- Make predictions on new images.
- Recognize signs of overfitting.

My model achieved approximately 97% accuracy on the test dataset.

## 7. What is my conclusion?

My experiment showed that more training does not always mean better results.

When I increased the number of epochs from 3 to 10, the training accuracy improved, but the test accuracy stayed almost the same.

I also discovered signs of overfitting after several epochs.

My conclusion is that **training a model for more epochs does not always improve its ability to recognize new data**.

## 8. What can I improve next?

As a next step, I want to add graphs that show the training and validation accuracy.

I could also experiment with different numbers of neurons or use early stopping to reduce overfitting.

This would help me understand how to improve the performance of my neural network.