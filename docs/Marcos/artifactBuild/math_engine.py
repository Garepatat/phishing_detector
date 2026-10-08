import numpy as np

# LOSS FUNCTIONS

# We create a figure using Gaussian Bells curves [e^(-(x^2 + y^2))]
def loss_non_convex(w1, w2):
    # (w1 +- 1) -> adjust each valley/peak in its corresponding quadrant
    peak1 = np.exp(-((w1 + 1)**2 + (w2 - 1)**2))
    peak2 = np.exp(-((w1 - 1)**2 + (w2 + 1)**2))
    valley1 = np.exp(-((w1 - 1)**2 + (w2 - 1)**2))
    valley2 = np.exp(-((w1 + 1)**2 + (w2 + 1)**2))

    # Formula of the figure scaled to [0.2, -0.2]
    return 0.2 * (peak1 + peak2 - valley1 - valley2)

# Saddle Point landscape
def loss_saddle_point(w1, w2):
    # Hyperbolic paraboloid (saddle point at origin (0,0))
    return 0.1 * (w1**2 - w2**2)

# Convex Bowl landscape
def loss_convex_bowl(w1, w2):
    # Simple parabolic bowl with one global minimum at (0,0)
    return 0.15 * (w1**2 + w2**2)

# Dictionary mapping names to loss functions
LANDSCAPES = {
    "Non-Convex Surface (Multiple Valleys)": loss_non_convex,
    "Saddle Point": loss_saddle_point,
    "Convex Bowl (Single Minimum)": loss_convex_bowl
}


# Numerical Gradient Function (Central Finite Difference)
def compute_gradients(loss_fn, w1, w2, epsilon=1e-5):
    # Partial derivative for w1
    loss_w1_north = loss_fn(w1 + epsilon, w2)
    loss_w1_south = loss_fn(w1 - epsilon, w2)
    dw1 = (loss_w1_north - loss_w1_south) / (2 * epsilon)

    # Partial derivative for w2
    loss_w2_east = loss_fn(w1, w2 + epsilon)
    loss_w2_west = loss_fn(w1, w2 - epsilon)
    dw2 = (loss_w2_east - loss_w2_west) / (2 * epsilon)

    return dw1, dw2


# Gradient Descent Optimization Loop
def run_gradient_descent(loss_fn, w1_start, w2_start, learning_rate, iterations):
    path_w1 = [w1_start]
    path_w2 = [w2_start]
    path_loss = [loss_fn(w1_start, w2_start)]

    curr_w1, curr_w2 = w1_start, w2_start

    for _ in range(iterations):
        # Calculate gradients at the current location
        dw1, dw2 = compute_gradients(loss_fn, curr_w1, curr_w2)

        # Update position (step downhill)
        curr_w1 -= learning_rate * dw1
        curr_w2 -= learning_rate * dw2

        # Record the new location and loss height
        path_w1.append(curr_w1)
        path_w2.append(curr_w2)
        path_loss.append(loss_fn(curr_w1, curr_w2))

    return path_w1, path_w2, path_loss