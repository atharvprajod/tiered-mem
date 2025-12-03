"""
Tiered Memory System for PyTorch

A high-performance tiered memory system that enables training models larger than system DRAM
by transparently managing memory across DRAM and NVMe storage using userfaultfd and io_uring.
"""

from . import optim
from . import utils
from . import metrics

# Import C++ extension functions
try:
    from ._C import (
        initialize,
        empty,
        zeros,
        ones,
        randn,
        is_tiered,
        print_stats,
        gc,
        prefetch,
        evict,
        sync,
        TieredConfig,
    )
except ImportError as e:
    print(f"Warning: Could not import C++ extension: {e}")
    print("Please run 'pip install -e .' to build the extension")

# Version
__version__ = "0.1.0"

# Public API
__all__ = [
    # Core functions
    "initialize",
    "empty",
    "zeros", 
    "ones",
    "randn",
    "is_tiered",
    "print_stats",
    "gc",
    "prefetch",
    "evict",
    "sync",
    
    # Configuration
    "TieredConfig",
    
    # Submodules
    "optim",
    "utils",
    "metrics",
    
    # Version
    "__version__",
]

# Initialize default configuration
default_config = TieredConfig()