from utils import get_thetas

def predict():
	theta0, theta1 = get_thetas()
	while (1):
		try:
			mileage = float(input("Please enter a valid mileage: "))
			if mileage < 0:
				raise ValueError("Mileage must be positive.")
			estimation = theta0 + theta1 * mileage
			print(f"Price with this mileage is estimate to {estimation:.2f}")
			break
		except ValueError as e:
			print(f"insert a valid value. ({e})")

if __name__ == "__main__":
	predict()