import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Import backend math logic
from math_engine import LANDSCAPES, OPTIMIZERS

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

st.sidebar.header("2. Initial Position & Iterations")

# Shared settings: every optimizer starts at the same point and runs the same number of steps
w1_start = st.sidebar.slider("Starting Weight 1 (w1)", -2.0, 2.0, -1.0, 0.05)
w2_start = st.sidebar.slider("Starting Weight 2 (w2)", -2.0, 2.0, 1.0, 0.05)
iterations = st.sidebar.slider("Iterations (Epochs)", 5, 100, 40, 5)

st.sidebar.header("3. Optimizers")
selected_optimizers = st.sidebar.multiselect(
    "Optimizers to compare",
    list(OPTIMIZERS.keys()),
    default=list(OPTIMIZERS.keys())
)

# Colors and marker symbols used to tell the optimizers apart on the graph
OPTIMIZER_STYLES = {
    "SGD": dict(color="#FFA421", symbol="circle"),
    "Momentum": dict(color="#FF4B4B", symbol="square"),
    "Adam": dict(color="#21C354", symbol="diamond"),
}

# Hyperparameters of each optimizer
# Adam's step size does not depend on how steep the terrain is, so it needs a smaller η
optimizer_params = {}
for name in selected_optimizers:
    with st.sidebar.expander(f"{name} hyperparameters", expanded=False):
        if name == "SGD":
            optimizer_params[name] = dict(
                learning_rate=st.slider("Learning Rate (η)", 0.001, 1.000, 0.500, 0.005, key="sgd_lr"))
        elif name == "Momentum":
            optimizer_params[name] = dict(
                learning_rate=st.slider("Learning Rate (η)", 0.001, 1.000, 0.100, 0.005, key="mom_lr"),
                momentum=st.slider("Momentum (β)", 0.0, 0.99, 0.9, 0.01, key="mom_beta"))
        elif name == "Adam":
            optimizer_params[name] = dict(
                learning_rate=st.slider("Learning Rate (η)", 0.001, 0.500, 0.050, 0.001, key="adam_lr"),
                beta1=st.slider("β1 (1st moment decay)", 0.0, 0.99, 0.9, 0.01, key="adam_b1"),
                beta2=st.slider("β2 (2nd moment decay)", 0.9, 0.9999, 0.999, 0.0001,
                                format="%.4f", key="adam_b2"))

if not selected_optimizers:
    st.info("Select at least one optimizer in the sidebar to start the simulation.")
    st.stop()


# Execute Optimization Loops
# runs[name] = (path_w1, path_w2, path_loss)
runs = {
    name: OPTIMIZERS[name](selected_loss_fn, w1_start, w2_start,
                           iterations=iterations, **optimizer_params[name])
    for name in selected_optimizers
}


# Comparison table with the final result of each optimizer
st.subheader("Optimizer comparison")
comparison_rows = []
for name, (path_w1, path_w2, path_loss) in runs.items():
    best_step = int(np.argmin(path_loss))
    comparison_rows.append({
        "Optimizer": name,
        "Final w1": round(path_w1[-1], 4),
        "Final w2": round(path_w2[-1], 4),
        "Final Loss": round(path_loss[-1], 4),
        "Lowest Loss": round(path_loss[best_step], 4),
        "Reached at step": best_step,
    })
st.dataframe(comparison_rows, hide_index=True, width="stretch")


# Creates the grid & computes mesh values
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
lossValues = selected_loss_fn(W1, W2)

# Base surface used by the animated figure
# A single-hue colorscale keeps the colored optimizer paths easy to see on top of it
base_surface = go.Surface(z=lossValues, x=W1, y=W2, opacity=0.85,
                          colorscale="Blues", showscale=False)

# Fixed axis ranges so the view does not jump when a path leaves the landscape
z_padding = 0.1 * (lossValues.max() - lossValues.min())
z_range = [lossValues.min() - z_padding, lossValues.max() + z_padding]

# Drawing graphs & visuals logic (streamlit and embedded javascript)
try:
    is_dark = st.context.theme.type == "dark"   # Streamlit >= 1.46
except Exception:
    is_dark = (st.get_option("theme.base") == "dark")

text_color = "#FAFAFA" if is_dark else "#31333F"
grid_color = "rgba(250,250,250,0.15)" if is_dark else "rgba(49,51,63,0.15)"
transparent = "rgba(0,0,0,0)"


def build_figure():
    # Each optimizer adds two traces (path + current position) after the surface and start point
    traces = [base_surface, go.Scatter3d(
        x=[w1_start], y=[w2_start], z=[selected_loss_fn(w1_start, w2_start)],
        mode='markers', marker=dict(size=10, color=text_color),
        name='Start')]
    animated_indices = []

    for name, (path_w1, path_w2, path_loss) in runs.items():
        style = OPTIMIZER_STYLES[name]
        traces.append(go.Scatter3d(
            x=[path_w1[0]], y=[path_w2[0]], z=[path_loss[0]],
            mode='lines+markers', line=dict(color=style["color"], width=5),
            marker=dict(size=3, color=style["color"]),
            name=f'{name} Path', legendgroup=name))
        traces.append(go.Scatter3d(
            x=[path_w1[0]], y=[path_w2[0]], z=[path_loss[0]],
            mode='markers',
            marker=dict(size=7, color=style["color"], symbol=style["symbol"],
                        line=dict(color=text_color, width=2)),
            name=f'{name} Position', legendgroup=name, showlegend=False))
        animated_indices += [len(traces) - 2, len(traces) - 1]

    fig = go.Figure(data=traces)

    # Every slider step updates the path and the position marker of all optimizers at once
    steps = []
    for i in range(iterations + 1):
        xs, ys, zs = [], [], []
        for path_w1, path_w2, path_loss in runs.values():
            xs += [list(path_w1[:i + 1]), [path_w1[i]]]
            ys += [list(path_w2[:i + 1]), [path_w2[i]]]
            zs += [list(path_loss[:i + 1]), [path_loss[i]]]
        steps.append(dict(method='restyle', label=str(i),
                          args=[{'x': xs, 'y': ys, 'z': zs}, animated_indices]))

    axis_style = dict(backgroundcolor=transparent, gridcolor=grid_color,
                      zerolinecolor=grid_color, showbackground=False,
                      color=text_color)

    fig.update_layout(
        title="Loss Landscape",
        paper_bgcolor=transparent,
        plot_bgcolor=transparent,
        font=dict(family="Source Sans Pro, sans-serif", color=text_color),
        scene=dict(
            xaxis=dict(title="Weight 1", range=[-2, 2], **axis_style),
            yaxis=dict(title="Weight 2", range=[-2, 2], **axis_style),
            zaxis=dict(title="Loss", range=z_range, **axis_style),
            bgcolor=transparent,
        ),
        sliders=[dict(active=0, pad={'t': 50}, steps=steps,
                      font=dict(color=text_color),
                      currentvalue=dict(prefix="Step: ", font=dict(color=text_color)))],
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

html = "<style>html,body{margin:0;padding:0;background:transparent;}</style>" + html

components.html(html, height=760, scrolling=False)
