from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension("simple", ["src/simple.cpp"]),
    Pybind11Extension(
        "paths_module",
        ["src/paths_module.cpp"], 
        extra_compile_args=["-O3", "-ffast-math", "-march=native"]
    ),
    Pybind11Extension(
        "paths_parallel",
        ["src/paths_parallel.cpp"],
        extra_compile_args=["-O3", "-ffast-math", "-march=native", "-fopenmp"],
        extra_link_args=["-fopenmp"]
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
