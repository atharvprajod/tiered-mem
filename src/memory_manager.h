#ifndef TIERED_MEMORY_MEMORY_MANAGER_H
#define TIERED_MEMORY_MEMORY_MANAGER_H

#include "pager.h"
#include "io_uring_layer.h"
#include <memory>
#include <vector>
#include <algorithm>
#include <chrono>

namespace tiered_memory {

enum class EvictionPolicy {
    LRU,
    CLOCK,
    ADAPTIVE
};

struct MemoryManagerConfig {
    EvictionPolicy eviction_policy;
    size_t max_ram_pages;
    double dirty_page_threshold;
    bool enable_prefetch;
    size_t prefetch_depth;
    size_t prefetch_lookahead;
    
    MemoryManagerConfig() : eviction_policy(EvictionPolicy::CLOCK),
                           max_ram_pages(1024 * 1024), // 4 GiB default
                           dirty_page_threshold(0.1),
                           enable_prefetch(true),
                           prefetch_depth(4),
                           prefetch_lookahead(16) {}
};

class MemoryManager {
public:
    MemoryManager(const MemoryManagerConfig& config, 
                  UserfaultfdPager* pager,
                  IORingLayer* io_layer);
    ~MemoryManager();
    
    // Initialize the memory manager
    bool Initialize();
    
    // Start background threads
    bool Start();
    
    // Stop background threads
    void Stop();
    
    // Handle page access
    void OnPageAccess(size_t page_idx);
    
    // Handle page allocation
    void OnPageAllocate(size_t page_idx);
    
    // Handle page eviction
    bool EvictPages(size_t num_pages);
    
    // Prefetch pages based on pattern
    void PrefetchPages(const std::vector<size_t>& accessed_pages);
    
    // Get memory usage statistics
    struct MemoryStats {
        size_t total_pages;
        size_t resident_pages;
        size_t dirty_pages;
        size_t pages_on_disk;
        size_t pages_in_flight;
        double resident_ratio;
        double dirty_ratio;
        size_t recent_evictions;
        size_t recent_prefetches;
        double avg_access_interval_us;
    };
    
    MemoryStats GetMemoryStats() const;
    
    // Set eviction policy
    void SetEvictionPolicy(EvictionPolicy policy);
    
    // Get eviction policy
    EvictionPolicy GetEvictionPolicy() const { return config_.eviction_policy; }
    
    // Force sync dirty pages
    size_t SyncDirtyPages(size_t max_pages = 0);
    
    // Get access pattern analysis
    struct AccessPattern {
        enum Type {
            SEQUENTIAL,
            RANDOM,
            STRIDED,
            UNKNOWN
        };
        
        Type type;
        size_t stride;
        double confidence;
    };
    
    AccessPattern AnalyzeAccessPattern() const;
    
private:
    // Background eviction thread
    void EvictionThread();
    
    // Background prefetch thread
    void PrefetchThread();
    
    // LRU eviction implementation
    size_t EvictLRU(size_t num_pages);
    
    // Clock eviction implementation
    size_t EvictClock(size_t num_pages);
    
    // Adaptive eviction implementation
    size_t EvictAdaptive(size_t num_pages);
    
    // Update page metadata
    void UpdatePageMetadata(size_t page_idx);
    
    // Check if page should be evicted
    bool ShouldEvictPage(size_t page_idx) const;
    
    // Find pages to prefetch
    std::vector<size_t> FindPrefetchCandidates(const std::vector<size_t>& accessed_pages);
    
    // Configuration
    MemoryManagerConfig config_;
    
    // Components
    UserfaultfdPager* pager_;
    IORingLayer* io_layer_;
    
    // Thread management
    pthread_t eviction_thread_;
    pthread_t prefetch_thread_;
    std::atomic<bool> running_;
    
    // LRU list (for LRU policy)
    std::vector<size_t> lru_list_;
    mutable pthread_mutex_t lru_mutex_;
    
    // Clock hand (for CLOCK policy)
    size_t clock_hand_;
    mutable pthread_mutex_t clock_mutex_;
    
    // Access history (for pattern detection)
    static constexpr size_t MAX_ACCESS_HISTORY = 1024;
    std::vector<size_t> access_history_;
    mutable pthread_mutex_t history_mutex_;
    
    // Statistics
    mutable pthread_mutex_t stats_mutex_;
    mutable size_t stats_recent_evictions_;
    mutable size_t stats_recent_prefetches_;
    mutable std::chrono::steady_clock::time_point stats_last_reset_;
    
    // Prefetch state
    std::vector<size_t> prefetch_queue_;
    mutable pthread_mutex_t prefetch_mutex_;
    
    // Disable copy and assignment
    MemoryManager(const MemoryManager&) = delete;
    MemoryManager& operator=(const MemoryManager&) = delete;
};

} // namespace tiered_memory

#endif // TIERED_MEMORY_MEMORY_MANAGER_H
