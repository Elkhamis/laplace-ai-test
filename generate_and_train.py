# generate_and_train.py
"""
AI-Based Laplace solver dataset + training.
Improvements:
 - SOR solver (faster convergence)
 - Safe matplotlib backend selection (macOS/Windows/PyCharm)
"""
# --- backend safety (do not remove) ---
import platform
import matplotlib
if platform.system() == "Darwin":  # macOS
    try:
        matplotlib.use("macosx")
    except Exception:
        matplotlib.use("TkAgg")
else:
    matplotlib.use("TkAgg")
# --- end backend safety ---
import matplotlib.pyplot as plt

import numpy as np
import os
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

# ---------------- PARAMETERS ----------------
GRID_N = 32
N_SAMPLES = 2000
TRAIN_TEST_SPLIT = 0.2
MAX_ITERS_LAPLACE = 5000
TOL = 1e-5
HIDDEN = (256, 256)
MAX_ITER_MLP = 300
SAVE_DIR = "saved_models"
MODEL_FILENAME = "laplace_mlp.joblib"
# --------------------------------------------

np.random.seed(42)

def solve_laplace_dirichlet(bc, method='sor', max_iters=MAX_ITERS_LAPLACE, tol=TOL, omega=None):
    """
    Solve Laplace on NxN grid with Dirichlet BC.
    method: 'gs' (Gauss-Seidel) or 'sor' (Successive Over-Relaxation)
    omega: relaxation factor for SOR. If None, compute approximate optimal value.
    """
    N = bc.shape[0]
    V = np.zeros_like(bc, dtype=float)
    bvals = bc[~np.isnan(bc)]
    if bvals.size > 0:
        V.fill(np.mean(bvals))
    V[~np.isnan(bc)] = bc[~np.isnan(bc)]
    interior = np.isnan(bc)

    if method == 'sor':
        # heuristic for omega (close to optimal for Poisson on square grid)
        if omega is None:
            omega = 2.0 / (1.0 + np.sin(np.pi / N))
        for it in range(max_iters):
            max_diff = 0.0
            # red-black ordering could be used; keep simple ordering
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    if interior[i, j]:
                        new_v = 0.25 * (V[i+1, j] + V[i-1, j] + V[i, j+1] + V[i, j-1])
                        v_new = (1 - omega) * V[i, j] + omega * new_v
                        diff = abs(v_new - V[i, j])
                        if diff > max_diff:
                            max_diff = diff
                        V[i, j] = v_new
            if max_diff < tol:
                # print(f"SOR converged in {it+1} iters, omega={omega:.4f}")
                break
    else:
        # Gauss-Seidel (original)
        for it in range(max_iters):
            max_diff = 0.0
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    if interior[i, j]:
                        new_v = 0.25 * (V[i+1, j] + V[i-1, j] + V[i, j+1] + V[i, j-1])
                        diff = abs(new_v - V[i, j])
                        if diff > max_diff:
                            max_diff = diff
                        V[i, j] = new_v
            if max_diff < tol:
                break
    return V

def make_random_boundary(N):
    bc = np.full((N, N), np.nan, dtype=float)
    sides = ['top', 'bottom', 'left', 'right']
    k = np.random.randint(1, 4)
    chosen = np.random.choice(sides, size=k, replace=False)
    for side in chosen:
        mode = np.random.choice(['const', 'vary'])
        if side == 'top':
            if mode == 'const':
                bc[0, :] = np.random.uniform(-10, 10)
            else:
                x = np.linspace(-1, 1, N)
                bc[0, :] = np.random.uniform(-10, 10) * (0.5 + 0.5 * np.sin(2 * np.random.randint(1,4) * np.pi * (x+1)/2))
        if side == 'bottom':
            if mode == 'const':
                bc[-1, :] = np.random.uniform(-10, 10)
            else:
                x = np.linspace(-1, 1, N)
                bc[-1, :] = np.random.uniform(-10, 10) * (0.5 + 0.5 * np.cos(2 * np.random.randint(1,4) * np.pi * (x+1)/2))
        if side == 'left':
            if mode == 'const':
                bc[:, 0] = np.random.uniform(-10, 10)
            else:
                y = np.linspace(-1, 1, N)
                bc[:, 0] = np.random.uniform(-10, 10) * (0.5 + 0.5 * np.sin(2 * np.random.randint(1,4) * np.pi * (y+1)/2))
        if side == 'right':
            if mode == 'const':
                bc[:, -1] = np.random.uniform(-10, 10)
            else:
                y = np.linspace(-1, 1, N)
                bc[:, -1] = np.random.uniform(-10, 10) * (0.5 + 0.5 * np.cos(2 * np.random.randint(1,4) * np.pi * (y+1)/2))
    return bc

def create_dataset(N, samples, solver_method='sor'):
    X = []; Y = []
    print("Creating dataset: solving Laplace for random BCs...")
    for s in range(samples):
        bc = make_random_boundary(N)
        V = solve_laplace_dirichlet(bc, method=solver_method)
        bc_input = np.nan_to_num(bc, nan=0.0)
        X.append(bc_input.flatten())
        Y.append(V.flatten())
        if (s+1) % 200 == 0:
            print(f"  generated {s+1}/{samples}")
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

def train_model(X_train, y_train):
    print("Training MLPRegressor...")
    pipeline = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=HIDDEN, activation='relu', solver='adam',
                     max_iter=MAX_ITER_MLP, random_state=42, verbose=True)
    )
    pipeline.fit(X_train, y_train)
    return pipeline

def compute_field_from_V(V, grid_spacing=1.0):
    V = V.astype(float)
    Ex = np.zeros_like(V); Ey = np.zeros_like(V)
    N = V.shape[0]
    for i in range(1,N-1):
        for j in range(1,N-1):
            dVdx = (V[i,j+1] - V[i,j-1]) / (2*grid_spacing)
            dVdy = (V[i+1,j] - V[i-1,j]) / (2*grid_spacing)
            Ex[i,j] = -dVdx
            Ey[i,j] = -dVdy
    Ex[:,0] = -(V[:,1] - V[:,0])
    Ex[:,-1] = -(V[:,-1] - V[:,-2])
    Ey[0,:] = -(V[1,:] - V[0,:])
    Ey[-1,:] = -(V[-1,:] - V[-2,:])
    return Ex, Ey

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    X, Y = create_dataset(GRID_N, N_SAMPLES, solver_method='sor')
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=TRAIN_TEST_SPLIT, random_state=42)
    print("Shapes:", X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    model = train_model(X_train, y_train)
    print("Predicting on test set...")
    y_pred = model.predict(X_test)
    mse = np.mean((y_pred - y_test)**2)
    mae = np.mean(np.abs(y_pred - y_test))
    print(f"Test MSE: {mse:.6e}, MAE: {mae:.6e}")
    model_path = os.path.join(SAVE_DIR, MODEL_FILENAME)
    joblib.dump(model, model_path)
    print("Saved model to:", model_path)
    # Save one visualization (same as before)
    sample_idx = 0
    bc_input = X_test[sample_idx].reshape(GRID_N, GRID_N)
    V_true = y_test[sample_idx].reshape(GRID_N, GRID_N)
    V_pred = y_pred[sample_idx].reshape(GRID_N, GRID_N)
    Ex_true, Ey_true = compute_field_from_V(V_true)
    Ex_pred, Ey_pred = compute_field_from_V(V_pred)
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.title("True Potential (sample)")
    plt.contourf(V_true, levels=30); plt.colorbar()
    plt.streamplot(np.arange(GRID_N), np.arange(GRID_N), Ex_true.T, Ey_true.T, density=1.0)
    plt.gca().invert_yaxis()
    plt.subplot(1,2,2)
    plt.title("Predicted Potential (sample)")
    plt.contourf(V_pred, levels=30); plt.colorbar()
    plt.streamplot(np.arange(GRID_N), np.arange(GRID_N), Ex_pred.T, Ey_pred.T, density=1.0)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    df = pd.DataFrame({"mse": np.mean((y_pred - y_test)**2, axis=1)})
    df.to_csv(os.path.join(SAVE_DIR, "test_mse_per_sample.csv"), index=False)
    print("Saved test mse csv.")

if __name__ == "__main__":
    main()