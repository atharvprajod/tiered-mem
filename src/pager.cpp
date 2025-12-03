#include "pager.h"
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <poll.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <cstring>

namespace tiered_memory {

// Global pager instance
std::unique_ptr<UserfaultfdPager> CreatePager(const ArenaConfig& config) {
    return std::make_unique<UserfaultfdPager>(config);
}

UserfaultfdPager::UserfaultfdPager(const ArenaConfig& config) 
    : config_(config), arena_base_(nullptr), num_pages_(0), 
      uffd_(-1), pager_thread_(0), running_(false) {
    
    // Initialize statistics
    memset(&stats_, 0, sizeof(stats_));
    pthread_mutex_init(&stats_mutex_, nullptr);
}

UserfaultfdPager::~UserfaultfdPager() {
    Stop();
    
    if (uffd_ >= 0) {
        close(uffd_);
    }
    
    if (arena_base_) {
        munmap(arena_base_, config_.arena_size);
    }
    
    pthread_mutex_destroy(&stats_mutex_);
}

bool UserfaultfdPager::Initialize() {
    // Create the virtual arena
    arena_base_ = mmap(nullptr, config_.arena_size, 
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    
    if (arena_base_ == MAP_FAILED) {
        std::cerr << "Failed to mmap arena: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Calculate number of pages
    num_pages_ = config_.arena_size / config_.page_size;
    
    // Initialize page table
    page_table_.resize(num_pages_);
    
    // Create userfaultfd
    uffd_ = syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK);
    if (uffd_ < 0) {
        std::cerr << "Failed to create userfaultfd: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Enable userfaultfd API
    struct uffdio_api api;
    api.api = UFFD_API;
    api.features = 0;
    
    if (ioctl(uffd_, UFFDIO_API, &api) < 0) {
        std::cerr << "Failed to enable userfaultfd API: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Register arena with userfaultfd
    struct uffdio_register reg;
    reg.range.start = (unsigned long)arena_base_;
    reg.range.len = config_.arena_size;
    reg.mode = UFFDIO_REGISTER_MODE_MISSING;
    
    if (ioctl(uffd_, UFFDIO_REGISTER, &reg) < 0) {
        std::cerr << "Failed to register memory range: " << strerror(errno) << std::endl;
        return false;
    }
    
    std::cout << "Initialized tiered memory pager:" << std::endl;
    std::cout << "  Arena size: " << config_.arena_size / (1024*1024*1024) << " GiB" << std::endl;
    std::cout << "  Page size: " << config_.page_size << " bytes" << std::endl;
    std::cout << "  Num pages: " << num_pages_ << std::endl;
    std::cout << "  Max RAM pages: " << config_.max_ram_pages << std::endl;
    
    return true;
}

bool UserfaultfdPager::Start() {
    if (running_.load()) {
        return true; // Already running
    }
    
    running_.store(true);
    
    if (pthread_create(&pager_thread_, nullptr, 
                       [](void* arg) -> void* {
                           static_cast<UserfaultfdPager*>(arg)->PagerThread();
                           return nullptr;
                       }, this) != 0) {
        std::cerr << "Failed to create pager thread" << std::endl;
        running_.store(false);
        return false;
    }
    
    return true;
}

void UserfaultfdPager::Stop() {
    if (!running_.load()) {
        return;
    }
    
    running_.store(false);
    
    if (pager_thread_) {
        pthread_join(pager_thread_, nullptr);
        pager_thread_ = 0;
    }
}

void UserfaultfdPager::PagerThread() {
    std::cout << "Pager thread started" << std::endl;
    
    while (running_.load()) {
        struct pollfd pfd;
        pfd.fd = uffd_;
        pfd.events = POLLIN;
        
        int ret = poll(&pfd, 1, 100); // 100ms timeout
        
        if (ret < 0) {
            if (errno == EINTR) continue;
            std::cerr << "Poll error: " << strerror(errno) << std::endl;
            break;
        }
        
        if (ret == 0) {
            continue; // Timeout
        }
        
        if (pfd.revents & POLLIN) {
            struct uffd_msg msg;
            ssize_t len = read(uffd_, &msg, sizeof(msg));
            
            if (len == 0) {
                std::cerr << "EOF on userfaultfd" << std::endl;
                break;
            }
            
            if (len < 0) {
                if (errno == EAGAIN) continue;
                std::cerr << "Read error on userfaultfd: " << strerror(errno) << std::endl;
                break;
            }
            
            if (msg.event == UFFD_EVENT_PAGEFAULT) {
                HandlePageFault(msg);
            }
        }
    }
    
    std::cout << "Pager thread stopped" << std::endl;
}

void UserfaultfdPager::HandlePageFault(const uffd_msg& msg) {
    void* fault_addr = (void*)msg.arg.pagefault.address;
    uint64_t flags = msg.arg.pagefault.flags;
    
    // Update statistics
    {
        pthread_mutex_lock(&stats_mutex_);
        stats_.total_faults++;
        pthread_mutex_unlock(&stats_mutex_);
    }
    
    if (flags & UFFD_PAGEFAULT_FLAG_WRITE) {
        HandleWriteProtect(fault_addr);
    } else {
        HandlePageMissing(fault_addr, flags);
    }
}

void UserfaultfdPager::HandlePageMissing(void* addr, uint64_t flags) {
    size_t page_idx = GetPageIndex(addr);
    
    if (page_idx >= num_pages_) {
        std::cerr << "Invalid page index: " << page_idx << std::endl;
        return;
    }
    
    PageMeta* meta = &page_table_[page_idx];
    
    // Update access time
    UpdateAccessTime(page_idx);
    
    switch (meta->state) {
        case PageState::UNMAPPED:
            // First time access - zero fill
            if (!ZeroFillPage(GetPageAddress(page_idx), config_.page_size)) {
                std::cerr << "Failed to zero fill page " << page_idx << std::endl;
            }
            meta->state = PageState::IN_RAM;
            meta->disk_offset = page_idx * config_.page_size;
            break;
            
        case PageState::ON_DISK:
            // Page is on disk - need to load it
            // For now, just zero fill (io_uring integration will handle actual I/O)
            if (!ZeroFillPage(GetPageAddress(page_idx), config_.page_size)) {
                std::cerr << "Failed to load page " << page_idx << std::endl;
            }
            meta->state = PageState::IN_RAM;
            
            // Update statistics
            {
                pthread_mutex_lock(&stats_mutex_);
                stats_.major_faults++;
                pthread_mutex_unlock(&stats_mutex_);
            }
            break;
            
        case PageState::IN_RAM:
            // Page is already in RAM - minor fault
            {
                pthread_mutex_lock(&stats_mutex_);
                stats_.minor_faults++;
                pthread_mutex_unlock(&stats_mutex_);
            }
            break;
            
        case PageState::IN_FLIGHT:
            // Page is being loaded - should not happen with proper synchronization
            std::cerr << "Page fault on page in flight: " << page_idx << std::endl;
            break;
    }
}

void UserfaultfdPager::HandleWriteProtect(void* addr) {
    size_t page_idx = GetPageIndex(addr);
    
    if (page_idx >= num_pages_) {
        std::cerr << "Invalid page index: " << page_idx << std::endl;
        return;
    }
    
    PageMeta* meta = &page_table_[page_idx];
    meta->is_dirty = true;
    
    // Make page writable
    struct uffdio_writeprotect wp;
    wp.range.start = (unsigned long)addr;
    wp.range.len = config_.page_size;
    wp.mode = 0; // Clear write protection
    
    if (ioctl(uffd_, UFFDIO_WRITEPROTECT, &wp) < 0) {
        std::cerr << "Failed to write protect page: " << strerror(errno) << std::endl;
    }
}

bool UserfaultfdPager::ZeroFillPage(void* addr, size_t len) {
    // Create a zero-filled page
    void* zero_page = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    
    if (zero_page == MAP_FAILED) {
        return false;
    }
    
    memset(zero_page, 0, len);
    
    // Copy the zero page into the arena
    bool success = CopyPage(addr, zero_page, len);
    
    munmap(zero_page, len);
    return success;
}

bool UserfaultfdPager::CopyPage(void* dst, void* src, size_t len) {
    struct uffdio_copy copy;
    copy.dst = (unsigned long)dst;
    copy.src = (unsigned long)src;
    copy.len = len;
    copy.mode = 0;
    
    if (ioctl(uffd_, UFFDIO_COPY, &copy) < 0) {
        std::cerr << "Failed to copy page: " << strerror(errno) << std::endl;
        return false;
    }
    
    return true;
}

void* UserfaultfdPager::AllocatePages(size_t num_pages, size_t alignment) {
    // Simple bump allocator for now
    // In a real implementation, this would be more sophisticated
    static size_t current_offset = 0;
    
    size_t aligned_offset = (current_offset + alignment - 1) & ~(alignment - 1);
    
    if (aligned_offset + num_pages > num_pages_) {
        return nullptr; // Out of space
    }
    
    void* ptr = GetPageAddress(aligned_offset);
    current_offset = aligned_offset + num_pages;
    
    // Initialize page metadata
    for (size_t i = 0; i < num_pages; i++) {
        page_table_[aligned_offset + i].refcount = 1;
    }
    
    return ptr;
}

void UserfaultfdPager::FreePages(void* ptr, size_t num_pages) {
    size_t page_idx = GetPageIndex(ptr);
    
    for (size_t i = 0; i < num_pages; i++) {
        page_table_[page_idx + i].refcount = 0;
        page_table_[page_idx + i].state = PageState::UNMAPPED;
    }
}

size_t UserfaultfdPager::GetPageIndex(void* addr) const {
    uintptr_t addr_val = (uintptr_t)addr;
    uintptr_t base_val = (uintptr_t)arena_base_;
    
    return (addr_val - base_val) / config_.page_size;
}

bool UserfaultfdPager::IsInArena(void* addr) const {
    uintptr_t addr_val = (uintptr_t)addr;
    uintptr_t base_val = (uintptr_t)arena_base_;
    
    return addr_val >= base_val && addr_val < base_val + config_.arena_size;
}

void* UserfaultfdPager::GetPageAddress(size_t page_idx) const {
    return (char*)arena_base_ + page_idx * config_.page_size;
}

PageMeta* UserfaultfdPager::GetPageMeta(size_t page_idx) {
    if (page_idx >= num_pages_) {
        return nullptr;
    }
    return &page_table_[page_idx];
}

void UserfaultfdPager::UpdateAccessTime(size_t page_idx) {
    auto now = std::chrono::steady_clock::now();
    auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()).count();
    
    page_table_[page_idx].last_access_ts = timestamp;
}

size_t UserfaultfdPager::FindVictimPage() {
    // Simple clock algorithm for now
    static size_t clock_hand = 0;
    
    for (size_t i = 0; i < num_pages_; i++) {
        size_t idx = (clock_hand + i) % num_pages_;
        
        if (page_table_[idx].state == PageState::IN_RAM && 
            page_table_[idx].refcount == 0) {
            clock_hand = (idx + 1) % num_pages_;
            return idx;
        }
    }
    
    return static_cast<size_t>(-1); // No victim found
}

bool UserfaultfdPager::EvictPage(size_t page_idx) {
    if (page_idx >= num_pages_) {
        return false;
    }
    
    PageMeta* meta = &page_table_[page_idx];
    
    if (meta->state != PageState::IN_RAM) {
        return false;
    }
    
    // For now, just mark as on disk (io_uring integration will handle actual I/O)
    meta->state = PageState::ON_DISK;
    
    // Update statistics
    {
        pthread_mutex_lock(&stats_mutex_);
        stats_.total_evictions++;
        pthread_mutex_unlock(&stats_mutex_);
    }
    
    return true;
}

void UserfaultfdPager::PrefetchPages(const std::vector<size_t>& page_indices) {
    if (!config_.enable_prefetch) {
        return;
    }
    
    // For now, just touch the pages to trigger loading
    // In a real implementation, this would use io_uring for async prefetch
    for (size_t page_idx : page_indices) {
        if (page_idx < num_pages_ && 
            page_table_[page_idx].state == PageState::ON_DISK) {
            // Trigger page fault to load the page
            void* page_addr = GetPageAddress(page_idx);
            volatile char* ptr = (volatile char*)page_addr;
            char val = *ptr; // Trigger page fault
            (void)val; // Suppress unused variable warning
        }
    }
}

UserfaultfdPager::Stats UserfaultfdPager::GetStats() const {
    pthread_mutex_lock(&stats_mutex_);
    Stats stats = stats_;
    
    // Calculate current page counts
    stats.pages_in_ram = 0;
    stats.pages_on_disk = 0;
    stats.pages_in_flight = 0;
    
    for (const auto& meta : page_table_) {
        switch (meta.state) {
            case PageState::IN_RAM:
                stats.pages_in_ram++;
                break;
            case PageState::ON_DISK:
                stats.pages_on_disk++;
                break;
            case PageState::IN_FLIGHT:
                stats.pages_in_flight++;
                break;
            default:
                break;
        }
    }
    
    pthread_mutex_unlock(&stats_mutex_);
    return stats;
}

} // namespace tiered_memory