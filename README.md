# ft_linear_regression

Predicts car prices from mileage using gradient descent. Written in Python without sklearn or any ML library.

## Usage

```bash
pip install numpy matplotlib pandas
python src/linearRegression.py   # train
python src/estimatePrice.py      # predict a price
python src/algoPrecision.py      # check R² score
```

## How it works

The dataset is normalized first (zero mean, unit variance) so gradient descent converges properly. Then theta0 and theta1 are updated iteratively to minimize MSE:

```
theta0 := theta0 - alpha * (1/m) * sum(h(xi) - yi)
theta1 := theta1 - alpha * (1/m) * sum((h(xi) - yi) * xi)
```

After training (1000 iterations, learning rate 0.1), the coefficients are denormalized back to the original scale and saved to `data/thetas.json`.

For prediction, `estimatePrice.py` loads the thetas and applies them directly to the input mileage.

`algoPrecision.py` computes R² to evaluate how well the model fits.

## Config

In `linearRegression.py`:

- `iterations = 1000`
- `alpha = 0.1`

## Files

```
├── data/
│   ├── data.csv              - mileage/price dataset
│   └── thetas.json           - saved model (generated after training)
└── src/
    ├── linearRegression.py   - training loop
    ├── estimatePrice.py      - prediction
    ├── algoPrecision.py      - R² score
    ├── myplots.py            - cost curve + regression plots
    └── utils.py              - helpers
```
