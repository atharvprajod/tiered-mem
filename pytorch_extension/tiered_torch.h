#ifndef TIERED_TORCH_H
#define TIERED_TORCH_H

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/core/Allocator.h>
#include <memory>
#include <mutex>
#include <string>

// Forward declarations
namespace tiered_memory {
    class UserfaultfdPager;
    class IORingLayer;
    class MemoryManager;
    struct ArenaConfig;
    struct IORingConfig;
    struct MemoryManagerConfig;
}

namespace tiered_torch {

// Configuration structure
struct TieredConfig {
    size_t arena_size_gb;
    size_t max_ram_gb;
    std::string backing_file;
    std::string eviction_policy;
    bool enable_prefetch;
    size_t prefetch_depth;
    bool enable_metrics;
    
    TieredConfig() : arena_size_gb(512),
                     max_ram_gb(4),
                     backing_file("/mnt/nvme0/tiered_arena.bin"),
                     eviction_policy("CLOCK"),
                     enable_prefetch(true),
                     prefetch_depth(4),
                     enable_metrics(true) {}
};

// Custom allocator for tiered memory
class TieredAllocator : public c10::Allocator {
public:
    TieredAllocator();
    ~TieredAllocator() override;
    
    // Initialize the allocator
    bool Initialize(const TieredConfig& config);
    
    // Allocate memory
    c10::DataPtr allocate(size_t nbytes) override;
    
    // Get memory stats
    struct Stats {
        size_t bytes_allocated;
        size_t bytes_reserved;
        size_t num_allocations;
        size_t num_deallocations;
        double fragmentation_ratio;
    };
    
    Stats GetStats() const;
    
    // Force garbage collection
    void GarbageCollect();
    
    // Implement c10::Allocator API
    void copy_data(void* dest, const void* src, std::size_t count) const override;
    
    // Get the underlying components
    tiered_memory::UserfaultfdPager* GetPager() const { return pager_.get(); }
    tiered_memory::MemoryManager* GetMemoryManager() const { return memory_manager_.get(); }
    
private:
    mutable std::mutex mutex_;
    std::unique_ptr<tiered_memory::UserfaultfdPager> pager_;
    std::unique_ptr<tiered_memory::IORingLayer> io_layer_;
    std::unique_ptr<tiered_memory::MemoryManager> memory_manager_;
    
    // Statistics
    mutable size_t bytes_allocated_;
    mutable size_t bytes_reserved_;
    mutable size_t num_allocations_;
    mutable size_t num_deallocations_;
    
    // Configuration
    TieredConfig config_;
    
    // Internal helpers
    void FreeAllocation(void* ptr, size_t num_pages);
    
    // Disable copy and assignment
    TieredAllocator(const TieredAllocator&) = delete;
    TieredAllocator& operator=(const TieredAllocator&) = delete;
};

// Global tiered allocator instance
class TieredAllocatorRegistry {
public:
    static TieredAllocatorRegistry& Instance();
    
    // Initialize the global allocator
    bool Initialize(const TieredConfig& config);
    
    // Get the global allocator
    TieredAllocator* GetAllocator() const { return allocator_.get(); }
    
    // Check if allocator is initialized
    bool IsInitialized() const { return initialized_; }
    
private:
    TieredAllocatorRegistry() : initialized_(false) {}
    
    std::unique_ptr<TieredAllocator> allocator_;
    bool initialized_;
    
    // Disable copy and assignment
    TieredAllocatorRegistry(const TieredAllocatorRegistry&) = delete;
    TieredAllocatorRegistry& operator=(const TieredAllocatorRegistry&) = delete;
};

// Tensor creation functions
at::Tensor tiered_empty(c10::IntArrayRef size, const c10::TensorOptions& options);
at::Tensor tiered_zeros(c10::IntArrayRef size, const c10::TensorOptions& options);
at::Tensor tiered_ones(c10::IntArrayRef size, const c10::TensorOptions& options);
at::Tensor tiered_randn(c10::IntArrayRef size, const c10::TensorOptions& options);

// Utility functions
bool IsTieredTensor(const at::Tensor& tensor);
void* GetTieredTensorData(const at::Tensor& tensor);
void PrintTieredStats();
void ForceTieredGC();

// Memory management functions
void PrefetchTensor(const at::Tensor& tensor);
void EvictTensor(const at::Tensor& tensor);
void SyncTieredMemory();

} // namespace tiered_torch

// Python bindings
namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Tiered memory extension for PyTorch";
    
    // Configuration
    py::class_<tiered_torch::TieredConfig>(m, "TieredConfig")
        .def(py::init<>())
        .def_readwrite("arena_size_gb", &tiered_torch::TieredConfig::arena_size_gb)
        .def_readwrite("max_ram_gb", &tiered_torch::TieredConfig::max_ram_gb)
        .def_readwrite("backing_file", &tiered_torch::TieredConfig::backing_file)
        .def_readwrite("eviction_policy", &tiered_torch::TieredConfig::eviction_policy)
        .def_readwrite("enable_prefetch", &tiered_torch::TieredConfig::enable_prefetch)
        .def_readwrite("prefetch_depth", &tiered_torch::TieredConfig::prefetch_depth)
        .def_readwrite("enable_metrics", &tiered_torch::TieredConfig::enable_metrics);
    
    // Initialization
    m.def("initialize",
          [](const tiered_torch::TieredConfig& config) {
              return tiered_torch::TieredAllocatorRegistry::Instance().Initialize(config);
          },
          "Initialize the tiered memory system",
          py::arg("config"));
    
    // Tensor creation
    m.def("empty", &tiered_torch::tiered_empty, "Create an empty tensor in tiered memory");
    m.def("zeros", &tiered_torch::tiered_zeros, "Create a zeros tensor in tiered memory");
    m.def("ones", &tiered_torch::tiered_ones, "Create a ones tensor in tiered memory");
    m.def("randn", &tiered_torch::tiered_randn, "Create a randn tensor in tiered memory");
    
    // Utility functions
    m.def("is_tiered", &tiered_torch::IsTieredTensor, "Check if tensor is in tiered memory");
    m.def("print_stats", &tiered_torch::PrintTieredStats, "Print tiered memory statistics");
    m.def("gc", &tiered_torch::ForceTieredGC, "Force garbage collection");
    
    // Memory management
    m.def("prefetch", &tiered_torch::PrefetchTensor, "Prefetch tensor pages");
    m.def("evict", &tiered_torch::EvictTensor, "Evict tensor pages");
    m.def("sync", &tiered_torch::SyncTieredMemory, "Sync dirty pages to disk");
}

#endif // TIERED_TORCH_H
