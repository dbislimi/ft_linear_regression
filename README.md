# ft_linear_regression

Predicts car prices from mileage using gradient descent — written in Python from scratch, without sklearn or any ML library. The point isn't the prediction, it's understanding what a training loop actually does.

## Quick Start

```bash
pip install numpy matplotlib pandas
python src/linearRegression.py   # train the model
python src/estimatePrice.py      # predict a price
python src/algoPrecision.py      # measure R²
```

## How it works

**Training**

The data is normalized first (zero mean, unit variance) — not just for cleanliness, but because gradient descent converges much faster when features are on similar scales. Without normalization, a badly chosen learning rate either diverges or crawls.

Then θ₀ and θ₁ are updated iteratively to minimize MSE:

```
θ₀ := θ₀ - α · (1/m) Σ (hθ(xᵢ) - yᵢ)
θ₁ := θ₁ - α · (1/m) Σ (hθ(xᵢ) - yᵢ) · xᵢ
```

After 1000 iterations with `alpha = 0.1`, the learned coefficients are saved to `data/thetas.json`.

**Prediction**

Loads θ₀ and θ₁ from the saved file, denormalizes them back to the original scale, and returns the estimated price for a given mileage.

**Precision**

`algoPrecision.py` computes R² — the proportion of variance in prices that the model explains. A value close to 1 means the line fits well; close to 0 means it doesn't.

## Project structure

```
├── data/
│   ├── data.csv          # mileage, price dataset
│   └── thetas.json       # learned coefficients (generated after training)
├── plots/        # (generated after training)
└── src/
    ├── linearRegression.py   # training + gradient descent
    ├── estimatePrice.py      # prediction interface
    ├── algoPrecision.py      # R² computation
    ├── myplots.py            # cost curve + regression visualization
    └── utils.py              # shared helpers
```

## Configuration

In `linearRegression.py`:

- `iterations = 1000` — number of gradient descent steps
- `alpha = 0.1` — learning rate
