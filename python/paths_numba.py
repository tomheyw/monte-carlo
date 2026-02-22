import numpy as np
from numba import njit, prange


@njit(parallel=True)
def _generate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    num_steps: int,
    num_paths: int,
    seed: int,
) -> np.ndarray:
    dt = T / num_steps
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    paths = np.empty((num_paths, num_steps + 1))

    for i in prange(num_paths):
        # Per-path RNG seeded with seed + i (matches C++ version)
        rng = np.random.seed(seed + i)
        paths[i, 0] = S0
        log_sum = np.log(S0)

        for j in range(1, num_steps + 1):
            log_sum += drift + diffusion * np.random.randn()
            paths[i, j] = np.exp(log_sum)

    return paths


def generate_gbm_paths(
    S0: float = 100.0,
    mu: float = 0.05,
    sigma: float = 0.2,
    T: float = 1.0,
    num_steps: int = 252,
    num_paths: int = 100_000,
    seed: int = 42,
) -> np.ndarray:
    """Generate GBM paths using Numba with parallel loop.

    First call triggers JIT compilation.
    """
    return _generate_gbm_paths(S0, mu, sigma, T, num_steps, num_paths, seed)
