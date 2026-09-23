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

# Draws the 3D figure
fig3D = go.Figure(data=[go.Surface(z=lossValues, x=W1, y=W2)])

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