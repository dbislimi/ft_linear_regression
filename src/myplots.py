import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"

def save_plot(filename):
	PLOT_DIR.mkdir(parents=True, exist_ok=True)
	full_path = PLOT_DIR / filename
	plt.savefig(full_path)
	plt.close()
	print(f"Plot {filename} saved to: {full_path}")

def plot_learning_curve(cost_history: list[int]):
	plt.plot(range(len(cost_history)), cost_history)
	plt.title("Learning Curve")
	plt.xlabel("iteration")
	plt.ylabel("cost (avg error)")
	plt.grid(True)
	save_plot("learning_curve.png")

def plot_accuracy(Xs, Ys, theta0, theta1):
	predictions = [theta0 + theta1 * x for x in Xs]

	min_val = min(min(Ys), min(predictions))
	max_val = max(max(Ys), max(predictions))
	plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfection (y=x)')

	total_error = sum([abs(p - y) for p, y in zip(predictions, Ys)])
	avg = total_error / len(Ys)
	plt.scatter(Ys, predictions, c='blue', label='Predictions')

	plt.grid(True)
	plt.gca().set_axisbelow(True)
	plt.title(f"Model accuracy\nAverage error : {avg:.2f} €")
	plt.xlabel("Real Price (CSV)")
	plt.ylabel("Estimate Price (AI)")
	plt.legend()
	save_plot("accuracy_plot.png")
	plt.close()

def plot_3d_gradient_descent(x, y, t0_history, t1_history, cost_history):
	fig = plt.figure(figsize=(12, 8))
	ax = fig.add_subplot(111, projection='3d')

	min_t0, max_t0 = min(t0_history) - 0.5, max(t0_history) + 0.5
	min_t1, max_t1 = min(t1_history) - 0.5, max(t1_history) + 0.5
	T0_grid = np.linspace(min_t0, max_t0, 50)
	T1_grid = np.linspace(min_t1, max_t1, 50)
	T0, T1 = np.meshgrid(T0_grid, T1_grid)

	# formule MSE: J = 1/(2m) * sum(error**2)
	m = len(x)
	Z = np.zeros_like(T0)
	for i in range(T0.shape[0]):
		for j in range(T0.shape[1]):
			t0_sim = T0[i, j]
			t1_sim = T1[i, j]
			predictions = t0_sim + t1_sim * np.array(x)
			errors = (predictions - np.array(y)) ** 2
			Z[i, j] = np.sum(errors) / (2 * m)

	ax.plot_surface(T0, T1, np.log(Z + 1e-9), cmap='viridis', alpha=0.6)

	size = len(t0_history)
	ax.plot(t0_history, t1_history, np.log(np.array(cost_history) + 1e-9), 
			color='red', marker='o', markersize=3, label='Descente', zorder=10)

	ax.scatter(t0_history[0], t1_history[0], np.log(cost_history[0] + 1e-9), c='blue', marker='x', s=100, label='Depart')
	ax.scatter(t0_history[size-1], t1_history[size-1], np.log(cost_history[size-1] + 1e-9), c='fuchsia', marker='*', s=500, label='Arrival')
	ax.legend()
	ax.set_title("Gradient Descent")
	ax.set_xlabel('Theta 0')
	ax.set_ylabel('Theta 1')
	ax.set_zlabel('Log(Cost)')
	ax.view_init(elev=20, azim=-50)
	# plt.show()
	save_plot("gradient_descent.png")
	plt.close()


def animate_learning(Xs, Ys, t0_history, t1_history):
	fig, ax = plt.subplots(figsize=(10, 6))

	ax.scatter(Xs, Ys, c="blue", label="Data")

	line, = ax.plot([], [], c="red", linewidth=3, label="Training in progress...")
	iter_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

	ax.set_xlabel("Km")
	ax.set_ylabel("Price")
	ax.set_xlim(min(Xs), max(Xs))
	ax.set_ylim(min(Ys), max(Ys))
	ax.legend()
	ax.set_title("Linear Regression Animation")

	def init():
		line.set_data([], [])
		iter_text.set_text('')
		return line, iter_text
	
	def update(frame):
		t0 = t0_history[frame]
		t1 = t1_history[frame]

		x_vals = np.array([min(Xs), max(Xs)])
		y_vals = t0 + t1 * x_vals

		line.set_data(x_vals, y_vals)
		iter_text.set_text(f'Iteration : {frame}')
		return line, iter_text
	
	num_frames = 100
	skip_step = max(1, len(t0_history) // num_frames)
	frames_indices = range(0, len(t0_history), skip_step)
	anim = FuncAnimation(fig, update, frames=frames_indices, 
						init_func=init, interval=30)

	print("Saving training.gif ...")
	PLOT_DIR.mkdir(parents=True, exist_ok=True)
	anim.save(PLOT_DIR / "training.gif", writer='pillow', fps=30)
	print("training.gif saved")
	plt.close()
