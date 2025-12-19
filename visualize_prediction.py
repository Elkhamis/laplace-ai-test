# visualize_prediction.py
"""
Load saved model and show prediction on a new random BC.
"""

# ------------------------------------------------------------
# FIX: Safe Matplotlib backend for macOS + Windows + PyCharm
# ------------------------------------------------------------
import platform
import matplotlib

if platform.system() == "Darwin":  # macOS
    try:
        matplotlib.use("macosx")
    except Exception:
        matplotlib.use("TkAgg")    # fallback
else:  # Windows / Linux
    matplotlib.use("TkAgg")

# Now safe to import pyplot
import matplotlib.pyplot as plt

# ------------------------------------------------------------
import numpy as np
import joblib
import os
from generate_and_train import make_random_boundary, solve_laplace_dirichlet, GRID_N, compute_field_from_V

MODEL_PATH = "saved_models/laplace_mlp.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found. Run generate_and_train.py first.")

model = joblib.load(MODEL_PATH)
print("Loaded model:", MODEL_PATH)

# create a new random BC
bc = make_random_boundary(GRID_N)
V_true = solve_laplace_dirichlet(bc)

# prepare input (boundary map)
bc_input = np.nan_to_num(bc, nan=0.0).flatten().astype(np.float32)
V_pred_flat = model.predict(bc_input.reshape(1, -1))[0]
V_pred = V_pred_flat.reshape(GRID_N, GRID_N)

Ex_true, Ey_true = compute_field_from_V(V_true)
Ex_pred, Ey_pred = compute_field_from_V(V_pred)

plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.title("Boundary Conditions (input)")
plt.imshow(np.nan_to_num(bc, nan=0.0))
plt.colorbar()
plt.gca().invert_yaxis()

plt.subplot(2, 2, 2)
plt.title("True Potential")
plt.contourf(V_true, levels=30)
plt.colorbar()
plt.gca().invert_yaxis()

plt.subplot(2, 2, 3)
plt.title("Predicted Potential")
plt.contourf(V_pred, levels=30)
plt.colorbar()
plt.gca().invert_yaxis()

plt.subplot(2, 2, 4)
plt.title("Field Comparison (vectors overlay)")
plt.contourf(V_true, levels=30, alpha=0.6)
plt.streamplot(np.arange(GRID_N), np.arange(GRID_N), Ex_true.T, Ey_true.T, density=1.0)
plt.streamplot(np.arange(GRID_N), np.arange(GRID_N), Ex_pred.T, Ey_pred.T, density=0.5)
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()