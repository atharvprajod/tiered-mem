#ifndef TIERED_MEMORY_PAGER_H
#define TIERED_MEMORY_PAGER_H

#include <sys/types.h>
#include <sys/ioctl.h>
#include <linux/userfaultfd.h>
#include <pthread.h>
#include <atomic>
#include <vector>
#include <memory>
#include <string>
#include <chrono>
#include <cstdint>

namespace tiered_memory {

enum class PageState {
    UNMAPPED,
    IN_RAM,
    ON_DISK,
    IN_FLIGHT
};

struct PageMeta {
    PageState state;
    uint64_t disk_offset;
    uint64_t last_access_ts;
    uint32_t refcount;
    bool is_dirty;
    
    PageMeta() : state(PageState::UNMAPPED), disk_offset(0), 
                 last_access_ts(0), refcount(0), is_dirty(false) {}
};

struct ArenaConfig {
    size_t arena_size;
    size_t page_size;
    size_t max_ram_pages;
    std::string backing_file;
    bool enable_prefetch;
    size_t prefetch_depth;
    bool enable_metrics;
    
    ArenaConfig() : arena_size(512ULL * 1024 * 1024 * 1024), // 512 GiB
                    page_size(4096), // 4 KiB
                    max_ram_pages(1024 * 1024), // 4 GiB default
                    backing_file("/mnt/nvme0/tiered_arena.bin"),
                    enable_prefetch(true),
                    prefetch_depth(4),
                    enable_metrics(true) {}
};

class UserfaultfdPager {
public:
    UserfaultfdPager(const ArenaConfig& config);
    ~UserfaultfdPager();
    
    // Initialize the pager
    bool Initialize();
    
    // Start the pager thread
    bool Start();
    
    // Stop the pager thread
    void Stop();
    
    // Get arena base address
    void* GetArenaBase() const { return arena_base_; }
    
    // Get arena size
    size_t GetArenaSize() const { return config_.arena_size; }
    
    // Allocate pages from arena
    void* AllocatePages(size_t num_pages, size_t alignment = 1);
    
    // Free pages back to arena
    void FreePages(void* ptr, size_t num_pages);
    
    // Get page metadata
    PageMeta* GetPageMeta(size_t page_idx);
    
    // Get page index from address
    size_t GetPageIndex(void* addr) const;
    
    // Check if address is in arena
    bool IsInArena(void* addr) const;
    
    // Force page eviction (for testing)
    bool EvictPage(size_t page_idx);
    
    // Prefetch pages
    void PrefetchPages(const std::vector<size_t>& page_indices);
    
    // Get statistics
    struct Stats {
        uint64_t total_faults;
        uint64_t major_faults;
        uint64_t minor_faults;
        uint64_t pages_in_ram;
        uint64_t pages_on_disk;
        uint64_t pages_in_flight;
        double avg_fault_latency_us;
        uint64_t total_evictions;
    };
    
    Stats GetStats() const;
    
private:
    // Pager thread main loop
    void PagerThread();
    
    // Handle page fault
    void HandlePageFault(const uffd_msg& msg);
    
    // Handle page missing fault
    void HandlePageMissing(void* addr, uint64_t flags);
    
    // Handle write protect fault
    void HandleWriteProtect(void* addr);
    
    // Copy page into arena
    bool CopyPage(void* dst, void* src, size_t len);
    
    // Zero fill page
    bool ZeroFillPage(void* addr, size_t len);
    
    // Find victim page for eviction
    size_t FindVictimPage();
    
    // Update page access timestamp
    void UpdateAccessTime(size_t page_idx);
    
    // Configuration
    ArenaConfig config_;
    
    // Arena management
    void* arena_base_;
    size_t num_pages_;
    std::vector<PageMeta> page_table_;
    
    // userfaultfd
    int uffd_;
    pthread_t pager_thread_;
    std::atomic<bool> running_;
    
    // Statistics
    mutable pthread_mutex_t stats_mutex_;
    Stats stats_;
    
    // Helper functions
    void* GetPageAddress(size_t page_idx) const;
    bool IsPageAligned(void* addr) const;
    
    // Disable copy and assignment
    UserfaultfdPager(const UserfaultfdPager&) = delete;
    UserfaultfdPager& operator=(const UserfaultfdPager&) = delete;
};

// Global pager instance
std::unique_ptr<UserfaultfdPager> CreatePager(const ArenaConfig& config);

} // namespace tiered_memory

#endif // TIERED_MEMORY_PAGER_H
