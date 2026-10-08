# Learning rate and Gradient descent concepts

## 1. Structure of a deep learning model

A deep learning model is made of a neural network. A neural network is basically a combination of neurons that transforms an input into an output. Each neuron makes its own transformation over the data that it receives from the previous neurons and gives it to the next one.
Moreover each neuron has a weight associated to it. The weight is used to parameterize the transformation made in the neuron.
Indeed we can say that the output generated is the result of combining all the weights.
This whole process is made during one cycle of the learning process.

---

## 2. HOW DOES THE SYSTEM LEARNS?

The system is involved in what is called the training loop.
In order to adjust the ouput we need to adjust the weight on each neuron. The optimizer is in charge of carrying out this task.

The objective of the optimizer is to find the combination of weight that produces the less loss.
To find this, we draw a graph where you have an axis that shows the loss and other axises (for each neuron you draw an axis). The coordinates of the point drawn in the graph will tell you the loss produced to that combination of weights.

To know how the weight should be adjusted, the gradient descent and the learning rate are used.
The gradient descent applies partial derivatives to know how each independent coordinate/weight should be updated (the derivative is the tangent to the point on the graph, so depending on its inclination the point/weight on the graph should be moving in one direction or another. When the derivative is 0 you are in a local/global minimum/maximum)
The learning rate is a fixed parameter that will tell how big is the step the point will make in each iteration.

To know the new weights in each iteration we use the following formula:

> `new_weight = old_weight - (learning_rate * derivative)` -> the '-' shows the descending part

This adjustment is made independently on each neuron using backpropagation.

*In this case we will use two weights/neurons to make the visual representation of this process in a 3D graph.*

---

## 3. PROGRAM BUILD (3D graph)

### WEEK 1

The lifespan of a neural network is basically divided in two parts:
1. Training period
2. Prediction period

The training period only consists of adjusting the weight on the neurons using a dataset.
Having the weights adjusted you can use the model to predict other things.

Loss functions:
1. Mean squared error
2. Binary Cross-Entropy
...

The loss function ("mountains" on the graph) is already known before the training starts, so you can assume that you can spot the optimal values for the weight without the training.

When moving on to a more complex neural network (thousands of neurons/dimensions on the graph) it is almost impossible to find these values.

For this simple visualizer we will use a neural network with two weight, easy to understand, plot and visualize.

### WEEK 2

As we are building a lightweight program, we are going to use the numerical finite difference to calculate the partial derivatives. This is a way to approximate partial derivatives with great precision without having to import big libraries.

$$\frac{\partial L}{\partial w_1} \approx \frac{L(w_1 + \epsilon, w_2) - L(w_1 - \epsilon, w_2)}{2\epsilon}$$

The program works by recording every step along the trace and then printing it over the loss function.
To update the position each time we will use the following formula:

$$w_1 \leftarrow w_1 - \alpha \cdot dw_1$$
$$w_2 \leftarrow w_2 - \alpha \cdot dw_2$$

We substract the gradient multipllied by the learning rate (step-size) from the current position. By doing this we ensure that the we are trying to go downhill every time (the gradient vector always points uphill).
The formulas will be embedded in a loop where we will record every step.

Using this implementation the program will always find the local minima (when the gradient is 0 and the formula will always return the current location). But it heavily depends on the hyperparameters' values.

### WEEK 3

This week we will focus more on the visual aspect of the application. The mathematical basis had been set up.

To get better visuals in the web app, we will be using "streamlit".
Streamlit is an open-source python framework that allows you to create interactive web apps using only python.
Using this framework we can build the app by only using simple functions what makes it easier.

I have also divided the "frontend" logic and the maths "backend" into 2 different files to have a better organization of the code.

Regarding the mathematical backend, I have added two more loss functions to let the user try different situations.

The last thing needed for this week is to add a live visualizer to see how each step is updated. However I have some problems regarding the implementation and the compatibility between the different libraries so for now I will only add a slidebar to allow the user see how each step is updated. To do this, I added javascript code embedded in python to be able to updated the path without redrawing the graph every time.