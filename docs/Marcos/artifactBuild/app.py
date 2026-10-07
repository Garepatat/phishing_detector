import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Import backend math logic
from math_engine import LANDSCAPES, run_gradient_descent

# Set page config for Streamlit layout
st.set_page_config(page_title="3D Gradient Descent Visualizer", layout="wide")
st.title("Interactive 3D Loss Landscape & Gradient Descent")

# Sidebar Controls
st.sidebar.header("1. Select Landscape")
selected_landscape_name = st.sidebar.selectbox(
    "Loss Landscape",
    list(LANDSCAPES.keys())
)
selected_loss_fn = LANDSCAPES[selected_landscape_name]

st.sidebar.header("2. Hyperparameters & Initial Position")
w1_start = st.sidebar.slider("Starting Weight 1 (w1)", -2.0, 2.0, -1.0, 0.05)
w2_start = st.sidebar.slider("Starting Weight 2 (w2)", -2.0, 2.0, 1.0, 0.05)
learning_rate = st.sidebar.slider("Learning Rate (η)", 0.001, 1.000, 0.500, 0.005)
iterations = st.sidebar.slider("Iterations (Epochs)", 5, 100, 40, 5)


# Execute Optimization Loop
path_w1, path_w2, path_loss = run_gradient_descent(selected_loss_fn, w1_start, w2_start, learning_rate, iterations)

# Live Coordinates Tracking (Metrics Display)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Final Weight 1 (w1)", f"{path_w1[-1]:.4f}")
col2.metric("Final Weight 2 (w2)", f"{path_w2[-1]:.4f}")
col3.metric("Final Loss L(w1, w2)", f"{path_loss[-1]:.4f}")
col4.metric("Total Steps", len(path_w1) - 1)

# Creates the grid & computes mesh values
w1_values = np.linspace(-2, 2, 100) # x-axis
w2_values = np.linspace(-2, 2, 100) # y-axis
W1, W2 = np.meshgrid(w1_values, w2_values)
lossValues = selected_loss_fn(W1, W2)

# Draws the 3D figure inside Streamlit
fig3D = go.Figure(data=[go.Surface(z=lossValues, x=W1, y=W2, opacity=0.85)])

fig3D.add_trace(go.Scatter3d(
    x=path_w1,
    y=path_w2,
    z=path_loss,
    mode='lines+markers',
    line=dict(color='black', width=5),
    marker=dict(
        size=[10] + [4] * (len(path_w1) - 1), # Prominent start marker
        color='black'
    ),
    name='Gradient Descent Path'
))

fig3D.update_layout(
    title="Loss Landscape",
    scene=dict(
        xaxis_title="Weight 1",
        yaxis_title="Weight 2",
        zaxis_title="Loss",
    ),
    width=800,
    height=750,
    margin=dict(l=0, r=0, b=0, t=30)
)

st.plotly_chart(fig3D, use_container_width=True)