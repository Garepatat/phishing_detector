import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Import backend math logic
from math_engine import LANDSCAPES, run_gradient_descent

# Set page config for Streamlit layout
st.set_page_config(page_title="3D Gradient Descent Visualizer", layout="wide")
st.title("Interactive 3D Loss Landscape & Gradient Descent")

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# Execute Optimization Loop
# ---------------------------------------------------------
path_w1, path_w2, path_loss = run_gradient_descent(
    selected_loss_fn, w1_start, w2_start, learning_rate, iterations
)


# ---------------------------------------------------------
# Live Coordinates Tracking (Metrics Display)
# ---------------------------------------------------------
# Display final metrics (we removed the per-epoch inspector)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Final Weight 1 (w1)", f"{path_w1[-1]:.4f}")
col2.metric("Final Weight 2 (w2)", f"{path_w2[-1]:.4f}")
col3.metric("Final Loss L(w1, w2)", f"{path_loss[-1]:.4f}")
col4.metric("Total Steps", len(path_w1) - 1)


# ---------------------------------------------------------
# Creates the grid & computes mesh values
# ---------------------------------------------------------
w1_values = np.linspace(-2, 2, 100) # x-axis
w2_values = np.linspace(-2, 2, 100) # y-axis
W1, W2 = np.meshgrid(w1_values, w2_values)
lossValues = selected_loss_fn(W1, W2)

# Base surface used by the animated figure
base_surface = go.Surface(z=lossValues, x=W1, y=W2, opacity=0.85)

# ---------------------------------------------------------
# Colores según el tema activo de Streamlit
# ---------------------------------------------------------
try:
    is_dark = st.context.theme.type == "dark"   # Streamlit >= 1.46
except Exception:
    is_dark = (st.get_option("theme.base") == "dark")

text_color = "#FAFAFA" if is_dark else "#31333F"
grid_color = "rgba(250,250,250,0.15)" if is_dark else "rgba(49,51,63,0.15)"
transparent = "rgba(0,0,0,0)"


def build_figure():
    n = len(path_w1)

    start_point = go.Scatter3d(
        x=[path_w1[0]], y=[path_w2[0]], z=[path_loss[0]],
        mode='markers', marker=dict(size=10, color="#FAFAFA"),
        name='Start')
    path_trace = go.Scatter3d(
        x=[path_w1[0]], y=[path_w2[0]], z=[path_loss[0]],
        mode='lines+markers', line=dict(color="#FFA421", width=5),
        marker=dict(size=4, color=text_color), name='Gradient Descent Path')
    marker_trace = go.Scatter3d(
        x=[path_w1[0]], y=[path_w2[0]], z=[path_loss[0]],
        mode='markers', marker=dict(size=8, color='red', symbol='diamond'),
        name='Current Position')

    # 0 = superficie, 1 = inicio, 2 = camino, 3 = marcador
    fig = go.Figure(data=[base_surface, start_point, path_trace, marker_trace])

    steps = [dict(
        method='restyle',
        label=str(i),
        args=[{'x': [list(path_w1[:i + 1]), [path_w1[i]]],
               'y': [list(path_w2[:i + 1]), [path_w2[i]]],
               'z': [list(path_loss[:i + 1]), [path_loss[i]]]},
              [2, 3]]) for i in range(n)]

    axis_style = dict(backgroundcolor=transparent, gridcolor=grid_color,
                      zerolinecolor=grid_color, showbackground=False,
                      color=text_color)

    fig.update_layout(
        title="Loss Landscape",
        paper_bgcolor=transparent,
        plot_bgcolor=transparent,
        font=dict(family="Source Sans Pro, sans-serif", color=text_color),
        scene=dict(
            xaxis=dict(title="Weight 1", **axis_style),
            yaxis=dict(title="Weight 2", **axis_style),
            zaxis=dict(title="Loss", **axis_style),
            bgcolor=transparent,
        ),
        sliders=[dict(active=0, pad={'t': 50}, steps=steps,
                      font=dict(color=text_color),
                      currentvalue=dict(prefix="Paso: ", font=dict(color=text_color)))],
        legend=dict(font=dict(color=text_color)),
        height=750,
        margin=dict(l=0, r=0, b=0, t=30),
    )
    return fig


KEEP_CAMERA_JS = """
var gd = document.getElementById('{plot_id}');
var cam = null;

gd.on('plotly_relayout', function(e) {
    if (e['scene.camera']) { cam = e['scene.camera']; }
});

function restoreCamera() {
    if (cam) { setTimeout(function() { Plotly.relayout(gd, {'scene.camera': cam}); }, 0); }
}
gd.on('plotly_sliderchange', restoreCamera);
gd.on('plotly_restyle', restoreCamera);
"""

html = build_figure().to_html(
    full_html=False,
    include_plotlyjs="cdn",
    post_script=KEEP_CAMERA_JS,
    config={"responsive": True},
    default_height="750px",
)

# Quita el margen por defecto del iframe y asegura fondo transparente
html = "<style>html,body{margin:0;padding:0;background:transparent;}</style>" + html

components.html(html, height=760, scrolling=False)