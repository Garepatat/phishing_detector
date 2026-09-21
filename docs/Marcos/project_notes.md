Learning rate and gradient descent concepts

1. Structure of a deep learning model

A deep learning model is made of a neural network. A neural network is basically a combination of neurons that transforms an input into an output. Each neuron makes its own transformation over the data that it receives from the previous neurons and gives it to the next one.
Moreover each neuron has a weight associated to it. The weight is used to parameterize the transformation made in the neuron.
Indeed we can say that the output generated is the result of combining all the weights.
This whole process is made during one cycle of the learning process.

2. HOW DOES THE SYSTEM LEARNS?

The system is involved in what is called the training loop.
In order to adjust the ouput we need to adjust the weight on each neuron. The optimizer is in charge of carrying out this task.

The objective of the optimizer is to find the combination of weight that produces the less loss.
To find this, we draw a graph where you have an axis that shows the loss and other axises (for each neuron you draw an axis). The coordinates of the point drawn in the graph will tell you the loss produced to that combination of weights.

To know how the weight should be adjusted, the gradient descent and the learning rate are used.
The gradient descent applies partial derivatives to know how each independent coordinate/weight should be updated (the derivative is the tangent to the point on the graph, so depending on its inclination the point/weight on the graph should be moving in one direction or another. When the derivative is 0 you are in a local/global minimum/maximum)
The learning rate is a fixed parameter that will tell how big is the step the point will make in each iteration.

To know the new weights in each iteration we use the following formula:
    new_weight = old_weight - (learning_rate * derivative) -> the '-' shows the descending part

This adjustment is made independently on each neuron using backpropagation.

*In this case we will use two weights/neurons to make the visual representation of this process in a 3D graph.