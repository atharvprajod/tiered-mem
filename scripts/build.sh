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
pip install -e .

echo "✓ Python extension built"

# Create necessary directories
echo "6. Setting up runtime environment..."
mkdir -p /mnt/nvme0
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