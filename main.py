import time

from python.paths_numpy import generate_gbm_paths as paths_fn_numpy
from paths_module import generate_gbm_paths as paths_fn_cpp  # type: ignore
from paths_parallel import generate_gbm_paths as paths_fn_cpp_parallel  # type: ignore
from python.paths_numba import generate_gbm_paths as paths_fn_numba


def main():
    args = {
        "S0": 100,
        "mu": 0.05,
        "sigma": 0.2,
        "T": 1.0,
        "num_steps": 252,
        "num_paths": 1_000_000,
    }

    # NumPy
    start = time.perf_counter()
    paths = paths_fn_numpy(**args)
    elapsed = time.perf_counter() - start
    print(f"NumPy: {elapsed:.4f}s — shape {paths.shape}")

    # Numba (warmup JIT, then benchmark)
    paths_fn_numba(**{**args, "num_paths": 1})  # compile
    start = time.perf_counter()
    paths_numba = paths_fn_numba(**args)
    elapsed = time.perf_counter() - start
    print(f"Numba: {elapsed:.4f}s — shape {paths_numba.shape}")

    # C++
    start = time.perf_counter()
    paths_cpp = paths_fn_cpp(**args)
    elapsed = time.perf_counter() - start
    print(f"C++: {elapsed:.4f}s — shape {paths_cpp.shape}")

    # C++ with OpenMP
    start = time.perf_counter()
    paths_cpp_parallel = paths_fn_cpp_parallel(**args)
    elapsed = time.perf_counter() - start
    print(f"C++ with OpenMP: {elapsed:.4f}s — shape {paths_cpp_parallel.shape}")



if __name__ == "__main__":
    main()
