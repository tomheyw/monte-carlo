# monte-carlo

Fast Monte Carlo simulation in Python and C++ (with parallelism).

- Python (NumPy, Numba)
- C++ (pybind11, OpenMP)
- Benchmarking and reproducibility

## Build

`uv pip install -e .`

## Usage

Run `main.py` to benchmark all implementations.

## Performance Comparison

| Implementation       | Time (seconds) |
|----------------------|----------------|
| **NumPy**            | 9.57           |
| **C++**              | 3.51           |
| **Numba**            | 0.80           |
| **C++ with OpenMP**  | 0.37           |
