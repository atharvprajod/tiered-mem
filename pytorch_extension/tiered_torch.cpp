#include "tiered_torch.h"
#include "../src/pager.h"
#include "../src/io_uring_layer.h"
#include "../src/memory_manager.h"
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/core/Allocator.h>
#include <c10/core/CPUAllocator.h>
#include <iostream>
#include <mutex>

namespace tiered_torch {

// Global allocator instance
TieredAllocatorRegistry& TieredAllocatorRegistry::Instance() {
    static TieredAllocatorRegistry instance;
    return instance;
}

bool TieredAllocatorRegistry::Initialize(const TieredConfig& config) {
    if (initialized_) {
        return true;
    }
    
    allocator_ = std::make_unique<TieredAllocator>();
    if (!allocator_->Initialize(config)) {
        allocator_.reset();
        return false;
    }
    
    initialized_ = true;
    return true;
}

// TieredAllocator implementation
TieredAllocator::TieredAllocator() 
    : bytes_allocated_(0), bytes_reserved_(0), 
      num_allocations_(0), num_deallocations_(0) {}

TieredAllocator::~TieredAllocator() {
    if (memory_manager_) {
        memory_manager_->Stop();
    }
    if (io_layer_) {
        io_layer_->Stop();
    }
    if (pager_) {
        pager_->Stop();
    }
}

bool TieredAllocator::Initialize(const TieredConfig& config) {
    config_ = config;
    
    // Create arena configuration
    tiered_memory::ArenaConfig arena_config;
    arena_config.arena_size = config.arena_size_gb * 1024ULL * 1024 * 1024;
    arena_config.max_ram_pages = config.max_ram_gb * 1024 * 1024 * 1024 / 4096;
    arena_config.backing_file = config.backing_file;
    arena_config.enable_prefetch = config.enable_prefetch;
    arena_config.prefetch_depth = config.prefetch_depth;
    arena_config.enable_metrics = config.enable_metrics;
    
    // Create components
    pager_ = tiered_memory::CreatePager(arena_config);
    if (!pager_->Initialize()) {
        std::cerr << "Failed to initialize pager" << std::endl;
        return false;
    }
    
    // Create I/O layer configuration
    tiered_memory::IORingConfig io_config;
    io_config.backing_file = config.backing_file;
    io_config.queue_depth = 1024;
    
    io_layer_ = std::make_unique<tiered_memory::IORingLayer>(io_config, pager_.get());
    if (!io_layer_->Initialize()) {
        std::cerr << "Failed to initialize I/O layer" << std::endl;
        return false;
    }
    
    // Create memory manager configuration
    tiered_memory::MemoryManagerConfig mem_config;
    mem_config.eviction_policy = (config.eviction_policy == "LRU") ? tiered_memory::EvictionPolicy::LRU :
                                (config.eviction_policy == "CLOCK") ? tiered_memory::EvictionPolicy::CLOCK :
                                tiered_memory::EvictionPolicy::ADAPTIVE;
    mem_config.max_ram_pages = config.max_ram_gb * 1024 * 1024 * 1024 / 4096;
    mem_config.enable_prefetch = config.enable_prefetch;
    mem_config.prefetch_depth = config.prefetch_depth;
    
    memory_manager_ = std::make_unique<tiered_memory::MemoryManager>(
        mem_config, pager_.get(), io_layer_.get());
    if (!memory_manager_->Initialize()) {
        std::cerr << "Failed to initialize memory manager" << std::endl;
        return false;
    }
    
    // Start all components
    if (!pager_->Start()) {
        std::cerr << "Failed to start pager" << std::endl;
        return false;
    }
    
    if (!io_layer_->Start()) {
        std::cerr << "Failed to start I/O layer" << std::endl;
        return false;
    }
    
    if (!memory_manager_->Start()) {
        std::cerr << "Failed to start memory manager" << std::endl;
        return false;
    }
    
    std::cout << "Tiered memory system initialized successfully" << std::endl;
    return true;
}

c10::DataPtr TieredAllocator::allocate(size_t nbytes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!pager_) {
        // Fallback to CPU allocator
        return c10::GetCPUAllocator()->allocate(nbytes);
    }
    
    // Calculate number of pages needed
    size_t page_size = 4096;
    size_t num_pages = (nbytes + page_size - 1) / page_size;
    
    // Allocate from arena
    void* ptr = pager_->AllocatePages(num_pages);
    if (!ptr) {
        // Try garbage collection and retry
        GarbageCollect();
        ptr = pager_->AllocatePages(num_pages);
        
        if (!ptr) {
            // Fallback to CPU allocator
            std::cerr << "Failed to allocate from tiered memory, falling back to CPU" << std::endl;
            return c10::GetCPUAllocator()->allocate(nbytes);
        }
    }
    
    // Update statistics
    bytes_allocated_ += nbytes;
    bytes_reserved_ += num_pages * page_size;
    num_allocations_++;
    
    // Create DataPtr with custom deleter
    return {ptr, ptr, [](void* ptr) {
        // This will be called when the tensor is destroyed
        auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
        if (allocator) {
            allocator->raw_deallocate(ptr);
        }
    }, at::DeviceType::CPU};
}

void* TieredAllocator::raw_allocate(size_t nbytes) const {
    auto data_ptr = allocate(nbytes);
    return data_ptr.get();
}

void TieredAllocator::raw_deallocate(void* ptr) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!pager_ || !pager_->IsInArena(ptr)) {
        // Not our pointer, ignore
        return;
    }
    
    // Get page index
    size_t page_idx = pager_->GetPageIndex(ptr);
    PageMeta* meta = pager_->GetPageMeta(page_idx);
    
    if (meta) {
        // Calculate size (this is approximate for deallocation)
        size_t page_size = 4096;
        size_t nbytes = page_size; // Simplified
        
        // Update statistics
        bytes_allocated_ -= nbytes;
        bytes_reserved_ -= page_size;
        num_deallocations_++;
        
        // Free pages
        pager_->FreePages(ptr, 1);
    }
}

TieredAllocator::Stats TieredAllocator::GetStats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    Stats stats;
    stats.bytes_allocated = bytes_allocated_;
    stats.bytes_reserved = bytes_reserved_;
    stats.num_allocations = num_allocations_;
    stats.num_deallocations = num_deallocations_;
    
    // Calculate fragmentation
    if (bytes_reserved_ > 0) {
        stats.fragmentation_ratio = 1.0 - static_cast<double>(bytes_allocated_) / bytes_reserved_;
    } else {
        stats.fragmentation_ratio = 0.0;
    }
    
    return stats;
}

void TieredAllocator::GarbageCollect() {
    if (memory_manager_) {
        memory_manager_->SyncDirtyPages();
    }
}

// Tensor creation functions
at::Tensor tiered_empty(c10::IntArrayRef size, const c10::TensorOptions& options) {
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (!allocator) {
        throw std::runtime_error("Tiered memory system not initialized");
    }
    
    // Calculate total size
    size_t nbytes = 1;
    for (auto dim : size) {
        nbytes *= dim;
    }
    nbytes *= c10::elementSize(options.dtype());
    
    // Create tensor with custom allocator
    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        nbytes,
        allocator->allocate(nbytes),
        /*allocator=*/allocator,
        /*resizable=*/false
    );
    
    return at::empty(size, options.device(at::kCPU).pinned_memory(false));
}

at::Tensor tiered_zeros(c10::IntArrayRef size, const c10::TensorOptions& options) {
    auto tensor = tiered_empty(size, options);
    tensor.zero_();
    return tensor;
}

at::Tensor tiered_ones(c10::IntArrayRef size, const c10::TensorOptions& options) {
    auto tensor = tiered_empty(size, options);
    tensor.fill_(1);
    return tensor;
}

at::Tensor tiered_randn(c10::IntArrayRef size, const c10::TensorOptions& options) {
    auto tensor = tiered_empty(size, options);
    tensor.normal_(0, 1);
    return tensor;
}

// Utility functions
bool IsTieredTensor(const at::Tensor& tensor) {
    auto* allocator = tensor.storage().allocator();
    auto* tiered_allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    
    return allocator == tiered_allocator;
}

void* GetTieredTensorData(const at::Tensor& tensor) {
    if (!IsTieredTensor(tensor)) {
        return nullptr;
    }
    
    return tensor.data_ptr();
}

void PrintTieredStats() {
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (!allocator) {
        std::cout << "Tiered memory system not initialized" << std::endl;
        return;
    }
    
    auto stats = allocator->GetStats();
    std::cout << "Tiered Memory Statistics:" << std::endl;
    std::cout << "  Bytes allocated: " << stats.bytes_allocated / (1024.0 * 1024) << " MB" << std::endl;
    std::cout << "  Bytes reserved: " << stats.bytes_reserved / (1024.0 * 1024) << " MB" << std::endl;
    std::cout << "  Allocations: " << stats.num_allocations << std::endl;
    std::cout << "  Deallocations: " << stats.num_deallocations << std::endl;
    std::cout << "  Fragmentation: " << stats.fragmentation_ratio * 100 << "%" << std::endl;
    
    // Get pager stats
    auto* pager = allocator->GetPager();
    if (pager) {
        auto pager_stats = pager->GetStats();
        std::cout << "  Total faults: " << pager_stats.total_faults << std::endl;
        std::cout << "  Major faults: " << pager_stats.major_faults << std::endl;
        std::cout << "  Minor faults: " << pager_stats.minor_faults << std::endl;
        std::cout << "  Pages in RAM: " << pager_stats.pages_in_ram << std::endl;
        std::cout << "  Pages on disk: " << pager_stats.pages_on_disk << std::endl;
        std::cout << "  Pages in flight: " << pager_stats.pages_in_flight << std::endl;
    }
    
    // Get memory manager stats
    auto* memory_manager = allocator->GetMemoryManager();
    if (memory_manager) {
        auto mem_stats = memory_manager->GetMemoryStats();
        std::cout << "  Resident ratio: " << mem_stats.resident_ratio * 100 << "%" << std::endl;
        std::cout << "  Dirty ratio: " << mem_stats.dirty_ratio * 100 << "%" << std::endl;
        std::cout << "  Recent evictions: " << mem_stats.recent_evictions_ << std::endl;
        std::cout << "  Recent prefetches: " << mem_stats.recent_prefetches_ << std::endl;
    }
}

void ForceTieredGC() {
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (allocator) {
        allocator->GarbageCollect();
    }
}

// Memory management functions
void PrefetchTensor(const at::Tensor& tensor) {
    if (!IsTieredTensor(tensor)) {
        return;
    }
    
    // Get the underlying pages and prefetch them
    void* data_ptr = tensor.data_ptr();
    size_t nbytes = tensor.numel() * tensor.element_size();
    size_t page_size = 4096;
    size_t start_page = reinterpret_cast<uintptr_t>(data_ptr) / page_size;
    size_t num_pages = (nbytes + page_size - 1) / page_size;
    
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (allocator) {
        auto* pager = allocator->GetPager();
        if (pager) {
            std::vector<size_t> pages_to_prefetch;
            for (size_t i = 0; i < num_pages; i++) {
                pages_to_prefetch.push_back(start_page + i);
            }
            
            auto* memory_manager = allocator->GetMemoryManager();
            if (memory_manager) {
                memory_manager->PrefetchPages(pages_to_prefetch);
            }
        }
    }
}

void EvictTensor(const at::Tensor& tensor) {
    if (!IsTieredTensor(tensor)) {
        return;
    }
    
    // Mark pages for eviction
    void* data_ptr = tensor.data_ptr();
    size_t nbytes = tensor.numel() * tensor.element_size();
    size_t page_size = 4096;
    size_t start_page = reinterpret_cast<uintptr_t>(data_ptr) / page_size;
    size_t num_pages = (nbytes + page_size - 1) / page_size;
    
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (allocator) {
        auto* memory_manager = allocator->GetMemoryManager();
        if (memory_manager) {
            memory_manager->EvictPages(num_pages);
        }
    }
}

void SyncTieredMemory() {
    auto* allocator = TieredAllocatorRegistry::Instance().GetAllocator();
    if (allocator) {
        auto* memory_manager = allocator->GetMemoryManager();
        if (memory_manager) {
            memory_manager->SyncDirtyPages();
        }
    }
}

} // namespace tiered_torch