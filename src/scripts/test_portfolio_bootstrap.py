import pandas as pd
import numpy as np
from monte_carlo.block_bootstrap import portfolio_block_bootstrap_simulation

# Dummy data for validation
np.random.seed(42)
dates = pd.date_range("2020-01-01", periods=100)
data = pd.DataFrame(
    np.random.normal(0, 0.01, (100, 2)), index=dates, columns=["strat1", "strat2"]
)
weights = {"EW": np.array([0.5, 0.5])}

# Run simulation
sims = portfolio_block_bootstrap_simulation(data, weights, n_sims=100, n_days=50)

print("Simulations shape:", sims["EW"].shape)
print("Equity path start:", sims["EW"][0, 0])
print("Equity path end:", sims["EW"][0, -1])
