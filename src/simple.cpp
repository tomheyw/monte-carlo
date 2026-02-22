#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>


namespace py = pybind11;

py::array_t<double> get_array() 
{
    std::vector<double> data {1, 2, 3, 4, 5};
    return py::array_t<double>(data.size(), data.data());
}

PYBIND11_MODULE(simple, m)
{
    m.def("get_array", &get_array, "Return hardcoded array");
}
