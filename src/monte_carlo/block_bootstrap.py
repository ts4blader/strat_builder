import numpy as np
import pandas as pd
from arch.bootstrap import optimal_block_length
from tqdm.auto import tqdm


class BlockBootstrapStats:
    def __init__(self, min, max, mean, median, std, percentile_5, percentile_95):
        self.min = min
        self.max = max
        self.mean = mean
        self.median = median
        self.std = std
        self.percentile_5 = percentile_5
        self.percentile_95 = percentile_95


class BlockBootstrapResult:
    def __init__(self, data: pd.DataFrame, stats: BlockBootstrapStats):
        self.data = data
        self.stats = stats


def get_optimal_block_size(ret: pd.Series, method: str = "circular") -> int:
    if method not in ["stationary", "circular"]:
        raise TypeError(f"Wrong mode {method}")

    # Politis & White (2004) optimal block length on a 1D return series
    clean_ret = ret.dropna().to_numpy(dtype=float)
    returns_simple = np.exp(clean_ret) - 1.0
    opt = optimal_block_length(returns_simple)

    if method == "stationary":
        block_size = int(np.round(opt.loc[0]["stationary"]))
    else:
        block_size = int(np.round(opt.loc[0]["circular"]))

    return max(1, block_size)


# def circular_bootstrap_path(ret, block_size, n_bars, rng):
#     T = len(ret)
#     block_size = min(T, max(1, block_size))
#     n_blocks = int(np.ceil(n_bars / block_size))
#     max_start_idx = T - block_size

#     start_idx = rng.integers(0, max_start_idx + 1, size=n_blocks)
#     r = np.concatenate([ret[s : s + block_size] for s in start_idx])[:n_bars]
#     return r


def circular_bootstrap_path(
    ret: np.ndarray, block_size: int, n_bars: int, rng
) -> np.ndarray:
    T = len(ret)
    block_size = min(T, max(1, block_size))
    n_blocks = int(np.ceil(n_bars / block_size))

    start_idx = rng.integers(0, T, size=n_blocks)
    offsets = np.arange(block_size)
    # Wrap around T so blocks at the tail continue from index 0
    block_indices = (start_idx[:, None] + offsets[None, :]) % T
    sampled = ret[block_indices].ravel()[:n_bars]
    return sampled


def block_bootstrap_simulation(
    df: pd.DataFrame,
    n_sims: int = 10_000,
    n_days: int = 252,
    method: str = "circular",
    seed: int | None = None,
    tqdm_hidden=True,
):
    """
    Monte Carlo simulation for portfolios using block bootstrap.
    """
    block_length = get_optimal_block_size(df, method)
    rng = np.random.default_rng(seed if seed is not None else 42)

    # Pre-allocate results list for simulations
    results = []

    for _ in tqdm(range(n_sims), desc="Block Bootstrap", leave=not tqdm_hidden):
        # Generate indices for the bootstrap using the existing helper
        # Applying the bootstrap to the index of the dataframe
        indices = circular_bootstrap_path(np.arange(len(df)), block_length, n_days, rng)

        # Select rows
        sampled_series = df.iloc[indices]
        sampled_series.index = np.arange(n_days)  # Reset index for column concatenation
        results.append(sampled_series)

    # Compute statistics on final returns
    final_data = pd.concat(results, axis=1)
    final_returns = (1 + final_data).prod(axis=0) - 1

    # Placeholder stats calculation
    stats = BlockBootstrapStats(
        min=final_returns.min(),
        max=final_returns.max(),
        mean=final_returns.mean(),
        median=final_returns.median(),
        std=final_returns.std(),
        percentile_5=final_returns.quantile(0.05),
        percentile_95=final_returns.quantile(0.95),
    )

    return BlockBootstrapResult(data=final_data, stats=stats)
