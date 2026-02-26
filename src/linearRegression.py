from myplots import *
from utils import get_data, save_data

def normalize(l: list[int]): 
    if not l: return [], 0, 0
    maxv, minv = max(l), min(l)
    diff = maxv - minv
    if diff == 0: return [0.0 for _ in l], 0, minv
    norm_list = [(e - minv) / diff for e in l]
    return norm_list, maxv - minv, minv

def train(x: list[int], y: list[int], iterations=1000, alpha=0.1):
	x_norm, dx, min_x = normalize(x)
	y_norm, dy, min_y = normalize(y)
	data_lenght = len(x_norm)
	theta0 = 0
	theta1 = 0
	theta0_history = []
	theta1_history = []
	cost_history = []
	for _ in range(iterations):
		s0 = 0
		s1 = 0
		current_cost = 0
		for i in range(data_lenght):
			estimation = theta0 + theta1 * x_norm[i]
			error = estimation - y_norm[i]
			s0 += error
			s1 += error * x_norm[i]
			current_cost += error ** 2
		cost_history.append(current_cost / (2 * data_lenght))
		theta0 -= alpha * (s0 / data_lenght)
		theta1 -= alpha * (s1 / data_lenght)
		theta0_history.append(theta0)
		theta1_history.append(theta1)
	plot_3d_gradient_descent(x_norm, y_norm, theta0_history, theta1_history, cost_history)
	animate_learning(x_norm, y_norm, theta0_history, theta1_history)
	theta1 = (dy * theta1) / dx 
	theta0 = min_y + (dy * theta0) - (min_x * theta1)
	return theta0, theta1, cost_history

def main():
	x, y = get_data()
	if not x or not y:
		print("Error: unable to load data correctly")
		return
	theta0, theta1, cost_history = train(x, y)
	save_data(theta0, theta1)
	plot_learning_curve(cost_history)
	plot_accuracy(x, y, theta0, theta1)

if __name__ == "__main__":
     main()