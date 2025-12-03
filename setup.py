#!/usr/bin/env python3

import os
import sys
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup, find_packages

# Define the extension module
ext_modules = [
    Pybind11Extension(
        "tiered_torch",
        sources=[
            "pytorch_extension/tiered_torch.cpp",
            "src/pager.cpp",
            "src/io_uring_layer.cpp",
            "src/memory_manager.cpp",
        ],
        include_dirs=[
            "src",
            "pytorch_extension",
        ],
        libraries=[
            "uring",
            "pthread",
        ],
        cxx_std=17,
        define_macros=[
            ("VERSION_INFO", '"dev"'),
        ],
    ),
]

# Read README for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="tiered-torch",
    version="0.1.0",
    author="Tiered Memory Team",
    author_email="team@tieredmemory.ai",
    description="A high-performance tiered memory system for PyTorch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/tiered-memory/tiered-torch",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Hardware",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
        "pybind11>=2.10.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "flake8",
            "mypy",
        ],
        "metrics": [
            "prometheus-client>=0.14.0",
            "grafana-api>=1.0.3",
        ],
        "test": [
            "pytest-benchmark",
            "memory-profiler",
            "psutil",
        ],
    },
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    entry_points={
        "console_scripts": [
            "tiered-benchmark=tools.benchmark:main",
            "tiered-monitor=tools.monitor:main",
        ],
    },
)