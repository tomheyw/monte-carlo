#include <random>
#include <vector>
#include <cmath>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>


namespace py = pybind11;

py::array_t<double> generate_gbm_paths(
    double S0, 
    double mu, 
    double sigma, 
    double T, 
    int num_steps, 
    int num_paths, 
    int seed = 42
) 
{
    double dt = T / num_steps;
    
    py::array_t<double> paths({num_paths, num_steps + 1});
    auto buf = paths.mutable_unchecked<2>();
    double drift = (mu - 0.5 * sigma * sigma) * dt;
    double diffusion = sigma * std::sqrt(dt);
    
    py::gil_scoped_release release;  // Release GIL for parallel execution

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_paths; ++i) {
        buf(i, 0) = S0;  // Set initial price for each path
        std::normal_distribution<double> dist(0.0, 1.0);
        std::mt19937_64 rng(seed + i);  // Different reproducible seed for each path
        double log_sum { std::log(S0) };
        for (int j = 1; j <= num_steps; ++j) {
            double z = dist(rng);
            log_sum += drift + diffusion * z;
            buf(i, j) = std::exp(log_sum);
        }
    }

    py::gil_scoped_acquire acquire;  // Re-acquire GIL before returning to Python
    return paths;
}


PYBIND11_MODULE(paths_parallel, m)
{
    m.def(
        "generate_gbm_paths", 
        &generate_gbm_paths, 
        "Generate GBM paths", 
        py::arg("S0"), 
        py::arg("mu"), 
        py::arg("sigma"),
        py::arg("T"), 
        py::arg("num_steps"), 
        py::arg("num_paths"),
        py::arg("seed") = 42
    );
}
