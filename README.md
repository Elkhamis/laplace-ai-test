# AI-Based Laplace Equation Solver

This project implements an **AI-based solver for the 2D Laplace equation** using a neural network. It allows you to generate datasets, train a model, visualize predictions, and interactively set boundary conditions through a GUI.

## Features

- **Dataset Generation**: Random Dirichlet boundary conditions on a 32x32 grid
- **Ground Truth Solver**: Successive Over-Relaxation (SOR) solver for faster convergence
- **Machine Learning**: MLPRegressor model to approximate the Laplace solution
- **Visualization**: Matplotlib plots of potential and electric field vectors
- **GUI**: Tkinter interface to draw boundaries, solve, predict, and save BCs

---

## Project Structure

laplace-ai-test/
├─ generate_and_train.py      # Dataset generation + MLP training
├─ gui_app.py                 # Tkinter GUI for boundary input and prediction
├─ visualize_prediction.py    # Script to visualize model prediction on random BC
├─ requirements.txt           # Required Python packages
├─ saved_models/              # Directory to save trained model & CSVs

---

## Requirements

- Python 3.8+
- Numpy
- Pandas
- Matplotlib
- scikit-learn
- joblib
- Tkinter (usually included with Python)

Install dependencies via:

```bash
pip install -r requirements.txt


⸻

Usage

1. Train the model

python generate_and_train.py

	•	Generates 2000 random samples of Laplace solutions
	•	Trains MLPRegressor on the dataset
	•	Saves the trained model to saved_models/laplace_mlp.joblib
	•	Saves sample MSE per test sample to CSV

2. Run the GUI

python gui_app.py

	•	Draw boundary conditions on a 32x32 grid
	•	Solve using SOR (true solution)
	•	Load the trained model and predict solutions
	•	Save BCs as CSV if needed

3. Visualize predictions on a random BC

python visualize_prediction.py

	•	Loads trained model
	•	Generates a random boundary condition
	•	Shows comparison between true and predicted potential and fields

⸻

Notes / Best Practices
	•	Backend Safety: The code sets matplotlib backend safely for macOS, Windows, and PyCharm.
	•	Boundary Conditions: Only edges can be set manually in the GUI.
	•	Model: The trained MLP predicts flattened potential arrays; reshaped in scripts for visualization.
	•	Grid Size: Default is 32x32 (GRID_N = 32), adjustable in code.

⸻

Example Output
	•	True potential vs predicted potential
	•	Vector field visualization of the electric field
	•	Interactive GUI to experiment with boundaries
