# Exploration Plan: Interactive Learning Rate & Gradient Descent Visualizer

## Overview
* **Theme:** Foundations & fundamentals of deep learning (Chapters 1, 2, 4, and 5 of *Deep Learning with Python*)
* **Artifact Format:** An interactive web-based visualizer
* **Core Concept:** A real-time 3D simulation showing how a neural network uses learning rates and partial derivatives (gradients) to navigate a loss landscape and update its weights step-by-step.
* **Tech Stack:** 

---

## Sprint 1: Math Foundations & Web MVP

### Week 1: 3D Loss Landscape & Tensors
* **Task:** Define a 2-weight Loss function $L(w_1, w_2)$ and compute a 3D surface mesh grid using NumPy and Plotly.
* **Learning:** Tensor representations, scalar loss evaluation, and mapping a 2D weight space $(w_1, w_2)$ to a 3D elevation height $L$ (Chapters 1 & 2).
* **Deliverable:** A local Python script that renders an interactive 3D loss surface plot.

### Week 2: Partial Derivatives & Weight Updates
* **Task:** Simple Vanilla SGD optimizer. Implement backpropagation using partial derivatives ($\frac{\partial L}{\partial w_1}$ and $\frac{\partial L}{\partial w_2}$) to construct the gradient vector $\nabla L$, and write the iterative weight update loop:
  $$w_{\text{new}} = w_{\text{old}} - \eta \cdot \nabla L$$
* **Learning:** Multivariable calculus of gradient vectors and how varying step size ($\eta$) controls trajectory across steep terrain.
* **Deliverable:** An animated 3D plot displaying the step-by-step coordinate path of a weight vector moving downhill.

### Week 3: Interactive Web MVP
* **Task:** Integrate the Python backend into a web framework (Streamlit or Gradio) and connect UI sliders to the execution loop in real time.
* **Learning:** Web UI integration for machine learning backends and state management for interactive web apps.
* **Deliverable:** A local web application where users can adjust a Learning Rate slider ($\eta$) and trigger live gradient updates on screen.

---

## Sprint 2: Optimizers, Dual Views & Polish

### Week 4: Advanced Optimizers (The Intentional Variation)
* **Task:** Implement alternative optimizers (Momentum, Adam) and construct UI controls to overlay their trajectories on the same loss terrain.
* **Learning:** The mechanics of momentum vectors and adaptive learning rates (Chapter 5) in traversing valleys and local minima.
* **Deliverable:** An updated web interface allowing side-by-side trajectory comparisons between SGD, Momentum, and Adam on the same 3D map.

### Week 5: Dual Visualizations & Numerical Stability
* **Task:** Build a dual-view dashboard combining the 3D Weight Trajectory plot with a 2D Loss vs. Epochs curve, and implement exception handling for numerical overflow (`NaN` errors when $\eta$ is set too high).
* **Learning:** Technical UI layout design, multi-graph state synchronization, and handling mathematical edge cases in dynamic applications.
* **Deliverable:** A stable application featuring dual synchronous plots and automated visual warnings for unstable learning rates.

### Week 6: Refactoring, Documentation & Final Showcase
* **Task:** Refactor the Python code, finalize documentation, commit the complete Markdown exploration plan to GitLab, and prepare the live presentation deck.
* **Learning:** Code refactoring best practices, technical documentation writing, and demonstrating live technical artifacts.
* **Deliverable:** A fully documented GitLab repository and a finished web visualizer ready for the final Sprint demonstration.