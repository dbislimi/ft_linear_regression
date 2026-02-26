import json
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def get_thetas():
	try:
		with open(DATA_DIR / "thetas.json", "r") as f:
			t = json.load(f)
			t0, t1 = t["theta0"], t["theta1"]
			return t0, t1
	except Exception as e:
		print(f"Error : {e}\nThetas are set to 0.")
		return 0,0
	
def get_data():
    try:
        with open(DATA_DIR / "data.csv", mode='r') as f:
            reader = csv.DictReader(f)
            mileages, prices = zip(*[(int(row['km']), int(row['price'])) for row in reader])
            return mileages, prices
    except Exception as e:
        print(f"Error : {e}")
        return [], []

def save_data(theta0, theta1):
    data = {
         "theta0": theta0,
         "theta1": theta1
	}
    try:
        with open(DATA_DIR / "thetas.json", mode="w") as f:
            json.dump(data, f, indent=4)
    except OSError as e:
        print(f"Error : {e}")
