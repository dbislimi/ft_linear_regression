# Car Price Prediction

A simple linear regression project to predict car prices based on mileage using gradient descent.

## Quick Start

### Install dependencies
```bash
pip install numpy matplotlib pandas
```

### Train the model
```bash
python src/linearRegression.py
```

### Predict a price
```bash
python src/estimatePrice.py
```

## Project Structure

```
dren/
├── README.md
├── data/
│   ├── data.csv          # Dataset (km, price)
│   └── thetas.json       # Trained coefficients
└── src/
    ├── linearRegression.py
    ├── estimatePrice.py
    ├── myplots.py
    ├── algoPrecision.py
    └── utils.py
```

## How it works

1. **Training**: Normalizes the data and uses gradient descent to find the best linear relationship between mileage and price
2. **Visualization**: Displays cost curves and learning animation
3. **Prediction**: Uses trained coefficients to estimate car prices

## Configuration

Modify these parameters in `linearRegression.py`:
- `iterations=1000` - Number of training iterations
- `alpha=0.1` - Learning rate

The model saves coefficients (theta0, theta1) to `data/thetas.json` for later predictions.
