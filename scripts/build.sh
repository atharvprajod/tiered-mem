#!/bin/bash

# Build script for tiered memory system

set -e

echo "=== Building Tiered Memory System ==="

# Check prerequisites
echo "1. Checking prerequisites..."

# Check for required tools
for tool in g++ cmake make python3 pip; do
    if ! command -v $tool &> /dev/null; then
        echo "Error: $tool is not installed"
        exit 1
    fi
done

# Check for required libraries
if ! pkg-config --exists liburing; then
    echo "Error: liburing is not installed"
    echo "Please install it: sudo apt-get install liburing-dev"
    exit 1
fi

# Check kernel version (needs 5.8+ for userfaultfd and io_uring)
kernel_version=$(uname -r | cut -d. -f1,2)
required_version="5.8"
if [ "$(printf '%s\n' "$required_version" "$kernel_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Warning: Kernel version $kernel_version may not support all features"
    echo "Recommended: Linux kernel 5.8 or higher"
fi

echo "✓ Prerequisites check passed"

# Ensure Python can locate user-installed packages (torch wheel)
PYTORCH_SITE="$HOME/.local/lib/python3.11/site-packages"
if [ -d "$PYTORCH_SITE" ]; then
    export PYTHONPATH="$PYTORCH_SITE:${PYTHONPATH:-}"
fi

# Auto-detect Torch_DIR if not provided
if [ -z "${Torch_DIR:-}" ]; then
    TORCH_CMAKE_PATH=$(
        python3 - <<'PY' 2>/dev/null
import os
try:
    import torch
    root = os.path.dirname(torch.__file__)
    print(os.path.join(root, "share", "cmake", "Torch"))
except Exception:
    pass
PY
    ) || TORCH_CMAKE_PATH=""
    if [ -n "$TORCH_CMAKE_PATH" ] && [ -d "$TORCH_CMAKE_PATH" ]; then
        export Torch_DIR="$TORCH_CMAKE_PATH"
        echo "   Detected Torch_DIR at $Torch_DIR"
    else
        echo "Warning: Could not determine Torch_DIR automatically. Set Torch_DIR before running."
    fi
fi

# Create build directory
echo "2. Setting up build directory..."
mkdir -p build
cd build

# Generate build files
echo "3. Generating build files..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_FLAGS="-O3 -march=native" \
    -DBUILD_TESTS=ON \
    -DBUILD_EXAMPLES=ON

echo "✓ Build files generated"

# Build the project
echo "4. Building project..."
make -j$(nproc)

echo "✓ Build completed"

# Build Python extension
echo "5. Building Python extension..."
cd ..

# Install Python dependencies
echo "   Installing Python dependencies..."
VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv --system-site-packages "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
pip install -e .
deactivate

echo "✓ Python extension built"

# Create necessary directories
echo "6. Setting up runtime environment..."
mkdir -p /mnt/nvme0 2>/dev/null || echo "Warning: Unable to create /mnt/nvme0 (insufficient permissions?). Please ensure it exists."
mkdir -p logs
mkdir -p data

echo "✓ Runtime environment setup completed"

# Run tests
echo "7. Running tests..."
if [ -f "build/test_tiered_memory" ]; then
    ./build/test_tiered_memory
    echo "✓ Tests passed"
else
    echo "Warning: Test executable not found"
fi

echo ""
echo "=== Build completed successfully! ==="
echo ""
echo "To run the basic example:"
echo "  python3 examples/basic_usage.py"
echo ""
echo "To monitor metrics:"
echo "  curl http://localhost:8080/metrics"
echo ""
echo "To run benchmarks:"
echo "  python3 tools/benchmark.py"
