import numpy as np


def generate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    num_steps: int,
    num_paths: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate stock price paths using Geometric Brownian Motion.

    Args:
        S0: Initial stock price.
        mu: Drift (annualised expected return).
        sigma: Volatility (annualised).
        T: Time horizon in years.
        num_steps: Number of time steps.
        num_paths: Number of simulation paths.
        seed: Random seed for reproducibility.

    Returns:
        Array of shape (num_paths, num_steps + 1) with simulated prices.
    """
    dt = T / num_steps

    # Pre-compute drift and diffusion per step
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Generate random shocks with independent seed per path (matches C++ version)
    Z = np.empty((num_paths, num_steps))
    for i in range(num_paths):
        rng = np.random.default_rng(seed + i)
        Z[i] = rng.standard_normal(num_steps)

    # Log returns for each step
    log_returns = drift + diffusion * Z

    # Cumulative sum of log returns, prepend zero for initial price
    log_paths = np.concatenate(
        [np.zeros((num_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
    )

    return S0 * np.exp(log_paths)
