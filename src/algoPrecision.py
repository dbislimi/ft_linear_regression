from utils import get_data, get_thetas

def calculate_precision():
	t0, t1 = get_thetas()
	x, y = get_data()
	n = len(y)

	if n == 0:
		print("Error: no data.")
		return
	avg_y = sum(y) / n
	ss_tot = sum((price - avg_y)**2 for price in y)

	if ss_tot == 0:
		print("Warning: Variance == 0.")
		return
	ss_res = sum((price - (t0 + t1 * mileage))**2 for mileage, price in zip(x, y))
	r_squared = 1 - (ss_res / ss_tot)
	print(f"Precision: {r_squared * 100:.4f}%")

if __name__ == "__main__":
	calculate_precision()