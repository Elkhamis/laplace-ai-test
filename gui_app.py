# gui_app.py
"""
Simple Tkinter GUI for drawing boundary conditions and:
 - Solve (SOR) the Laplace eq. (ground-truth solver)
 - Predict using trained model (saved_models/laplace_mlp.joblib)
"""
# --- backend safety (do not remove) ---
import platform
import matplotlib

if platform.system() == "Darwin":
    try:
        matplotlib.use("macosx")
    except Exception:
        matplotlib.use("TkAgg")
else:
    matplotlib.use("TkAgg")
# --- end backend safety ---
import matplotlib.pyplot as plt

import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import joblib
import os
from generate_and_train import GRID_N, make_random_boundary, solve_laplace_dirichlet, compute_field_from_V

MODEL_PATH_DEFAULT = "saved_models/laplace_mlp.joblib"


class LaplaceGUI:
    def __init__(self, master):
        self.master = master
        master.title("Laplace Solver / Predictor GUI")
        self.N = GRID_N
        self.cell_size = 12
        self.canvas_size = self.N * self.cell_size
        self.current_value = tk.DoubleVar(value=10.0)
        self.bc = np.full((self.N, self.N), np.nan, dtype=float)
        self.model = None
        self._build_ui()
        self._draw_grid()

    def _build_ui(self):
        left = ttk.Frame(self.master)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(self.master)
        right.grid(row=0, column=1, sticky="nsew")
        # Controls
        ttk.Label(left, text="Boundary value:").pack(pady=(8, 0))
        self.slider = ttk.Scale(left, from_=-10, to=10, orient='horizontal', variable=self.current_value)
        self.slider.pack(fill='x', padx=8)
        ttk.Button(left, text="Set to 0", command=lambda: self.current_value.set(0.0)).pack(fill='x', padx=8, pady=4)
        ttk.Button(left, text="Random BC", command=self._random_bc).pack(fill='x', padx=8, pady=4)
        ttk.Button(left, text="Clear BC", command=self._clear_bc).pack(fill='x', padx=8, pady=4)
        ttk.Button(left, text="Solve (True - SOR)", command=self._solve_true).pack(fill='x', padx=8, pady=8)
        ttk.Button(left, text="Load Model", command=self._load_model).pack(fill='x', padx=8, pady=2)
        ttk.Button(left, text="Predict (Model)", command=self._predict_model).pack(fill='x', padx=8, pady=4)
        ttk.Button(left, text="Save BC as CSV", command=self._save_bc_csv).pack(fill='x', padx=8, pady=4)
        ttk.Button(left, text="Quit", command=self.master.quit).pack(fill='x', padx=8, pady=12)
        # Canvas for drawing BC (show grid)
        self.canvas = tk.Canvas(right, width=self.canvas_size, height=self.canvas_size, bg='white')
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        # Matplotlib figure for output
        self.fig, self.axs = plt.subplots(1, 2, figsize=(6, 3))
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas_fig.get_tk_widget().pack(fill='both', expand=True)
        plt.tight_layout()

    def _draw_grid(self):
        self.canvas.delete("all")
        cs = self.cell_size
        for i in range(self.N):
            for j in range(self.N):
                x0, y0 = j * cs, i * cs
                rect = self.canvas.create_rectangle(x0, y0, x0 + cs, y0 + cs, outline='#ccc',
                                                    fill=self._color_for_cell(i, j))
        # draw border thicker
        self.canvas.create_rectangle(0, 0, self.canvas_size, self.canvas_size, outline='black', width=2)

    def _color_for_cell(self, i, j):
        if np.isnan(self.bc[i, j]):
            return 'white'
        # map value to color ramp
        val = self.bc[i, j]
        # scale between -10..10
        clipped = max(-10, min(10, val))
        # simple red-blue mapping
        if clipped >= 0:
            r = int(255 * (clipped / 10.0))
            return f'#{r:02x}0000'
        else:
            b = int(255 * (-clipped / 10.0))
            return f'#0000{b:02x}'

    def _on_canvas_click(self, event):
        i = int(event.y // self.cell_size)
        j = int(event.x // self.cell_size)
        # only allow setting edges (boundaries)
        if i in (0, self.N - 1) or j in (0, self.N - 1):
            self.bc[i, j] = float(self.current_value.get())
            self._draw_grid()
        else:
            messagebox.showinfo("Info", "You can only set boundary cells (edges).")

    def _random_bc(self):
        self.bc = make_random_boundary(self.N)
        self._draw_grid()

    def _clear_bc(self):
        self.bc = np.full((self.N, self.N), np.nan, dtype=float)
        self._draw_grid()

    def _solve_true(self):
        if np.all(np.isnan(self.bc)):
            messagebox.showwarning("Warning", "Boundary is empty. Set boundaries first.")
            return
        V = solve_laplace_dirichlet(self.bc, method='sor')
        Ex, Ey = compute_field_from_V(V)
        self._plot_results(V, Ex, Ey, title_prefix="True (SOR)")

    def _load_model(self):
        path = MODEL_PATH_DEFAULT
        if not os.path.exists(path):
            messagebox.showwarning("Warning", f"Model not found at {path}. Run training first.")
            return
        self.model = joblib.load(path)
        messagebox.showinfo("Model", f"Loaded model: {path}")

    def _predict_model(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Load a model first (Load Model).")
            return
        if np.all(np.isnan(self.bc)):
            messagebox.showwarning("Warning", "Boundary is empty. Set boundaries first.")
            return
        bc_input = np.nan_to_num(self.bc, nan=0.0).flatten().astype(np.float32).reshape(1, -1)
        V_pred_flat = self.model.predict(bc_input)[0]
        V_pred = V_pred_flat.reshape(self.N, self.N)
        Ex, Ey = compute_field_from_V(V_pred)
        self._plot_results(V_pred, Ex, Ey, title_prefix="Predicted (model)")

    def _plot_results(self, V, Ex, Ey, title_prefix="Result"):
        self.axs[0].clear();
        self.axs[1].clear()
        im = self.axs[0].imshow(V, origin='upper')
        self.axs[0].set_title(f"{title_prefix} - Potential")
        self.fig.colorbar(im, ax=self.axs[0])
        # vector magnitude
        mag = np.sqrt(Ex ** 2 + Ey ** 2)
        im2 = self.axs[1].imshow(mag, origin='upper')
        self.axs[1].set_title(f"{title_prefix} - |E|")
        self.fig.colorbar(im2, ax=self.axs[1])
        # streamlines overlay on left (optional)
        # redraw
        self.canvas_fig.draw()

    def _save_bc_csv(self):
        path = "saved_models/bc_for_gui.csv"
        os.makedirs("saved_models", exist_ok=True)
        np.savetxt(path, np.nan_to_num(self.bc, nan=0.0), delimiter=",")
        messagebox.showinfo("Saved", f"Saved BC to {path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = LaplaceGUI(root)
    root.mainloop()