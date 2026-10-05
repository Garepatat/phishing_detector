import numpy as np
import plotly.graph_objects as go

# We create a figure using Gaussian Bells curves [e^(-(x^2 + y^2))]
def lossFunction(w1, w2):
    # (w1 +- 1) -> adjust each valley/peak in its corresponding quadrant to create the shape
    peak1 = np.exp(-((w1 + 1)**2 + (w2 - 1)**2))
    peak2 = np.exp(-((w1 - 1)**2 + (w2 + 1)**2))
    valley1 = np.exp(-((w1 - 1)**2 + (w2 - 1)**2))
    valley2 = np.exp(-((w1 + 1)**2 + (w2 + 1)**2))

    # Formula of the figure scaled to [0.2, -0.2]
    return 0.2 * (peak1 + peak2 - valley1 - valley2)

# We are applying the numerical finite difference (epsilon = 10⁻⁵)
# It is a numerical approximation of a partial derivative
def compute_gradients(w1, w2, epsilon=1e-5):
    # Partial derivative for w1
    loss_w1_north = lossFunction(w1 + epsilon, w2)
    loss_w1_south = lossFunction(w1 - epsilon, w2)
    dw1 = (loss_w1_north - loss_w1_south) / (2 * epsilon)
    
    # Partial derivative for w2
    loss_w2_east = lossFunction(w1, w2 + epsilon)
    loss_w2_west = lossFunction(w1, w2 - epsilon)
    dw2 = (loss_w2_east - loss_w2_west) / (2 * epsilon)
    
    return dw1, dw2

# Creates the grid
# np.linspaces divides the space between two points in x equal parts
w1_values = np.linspace(-2, 2, 100) # x-axis
w2_values = np.linspace(-2, 2, 100) # y-axis

# np.meshgrid creates two 2D arrays from two 1D vectors
# W1 contains the x coordinate of every pair of coordinates
# W2 contains the y coordinate of every pair of coordinates
W1, W2 = np.meshgrid(w1_values, w2_values)

# Calculate the loss value for each tuple of coordinates
# lossFunction -> inside this function we do matricial operations
# lossValues -> an array containing the loss value for each coordinate
lossValues = lossFunction(W1, W2)

# Hyperparameters & Initial Position
w1_start, w2_start = -1, 1  # Starting coordinate on the hill
learning_rate = 0.5
iterations = 40 # epoch

# Lists to store the path coordinates for plotting
path_w1 = [w1_start]
path_w2 = [w2_start]
path_loss = [lossFunction(w1_start, w2_start)]

# Gradient Descent Loop
curr_w1, curr_w2 = w1_start, w2_start

for _ in range(iterations):
    # Calculate gradients at the current location
    dw1, dw2 = compute_gradients(curr_w1, curr_w2)
    
    # Update position (step downhill)
    curr_w1 -= learning_rate * dw1
    curr_w2 -= learning_rate * dw2
    
    # Record the new location and loss height
    path_w1.append(curr_w1)
    path_w2.append(curr_w2)
    path_loss.append(lossFunction(curr_w1, curr_w2))

# Draws the 3D figure
fig3D = go.Figure(data=[go.Surface(z=lossValues, x=W1, y=W2)])

fig3D.add_trace(go.Scatter3d(
    x=path_w1,
    y=path_w2,
    z=path_loss,
    mode='lines+markers',
    line=dict(color='black', width=5),
    marker=dict(
        size=[10] + [4] * (len(path_w1) - 1),  # Prominent start marker
        color='black'
    ),
    name='Gradient Descent Path'
))

fig3D.update_layout(
    title="Loss Landscape",
    scene=dict(
        xaxis_title="Weight 1",
        yaxis_title="Weight 2",
        zaxis_title='Loss',
    ),
    width=800,
    height=800
)

fig3D.show()