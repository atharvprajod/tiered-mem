#include "memory_manager.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <numeric>

namespace tiered_memory {

MemoryManager::MemoryManager(const MemoryManagerConfig& config,
                           UserfaultfdPager* pager,
                           IORingLayer* io_layer)
    : config_(config), pager_(pager), io_layer_(io_layer),
      eviction_thread_(0), prefetch_thread_(0), running_(false),
      clock_hand_(0), stats_recent_evictions_(0), stats_recent_prefetches_(0) {
    
    // Initialize mutexes
    pthread_mutex_init(&lru_mutex_, nullptr);
    pthread_mutex_init(&clock_mutex_, nullptr);
    pthread_mutex_init(&history_mutex_, nullptr);
    pthread_mutex_init(&stats_mutex_, nullptr);
    pthread_mutex_init(&prefetch_mutex_, nullptr);
    
    stats_last_reset_ = std::chrono::steady_clock::now();
}

MemoryManager::~MemoryManager() {
    Stop();
    
    // Clean up mutexes
    pthread_mutex_destroy(&lru_mutex_);
    pthread_mutex_destroy(&clock_mutex_);
    pthread_mutex_destroy(&history_mutex_);
    pthread_mutex_destroy(&stats_mutex_);
    pthread_mutex_destroy(&prefetch_mutex_);
}

bool MemoryManager::Initialize() {
    std::cout << "Initialized memory manager:" << std::endl;
    std::cout << "  Eviction policy: " << (config_.eviction_policy == EvictionPolicy::LRU ? "LRU" :
                                           config_.eviction_policy == EvictionPolicy::CLOCK ? "CLOCK" : "ADAPTIVE") << std::endl;
    std::cout << "  Max RAM pages: " << config_.max_ram_pages << std::endl;
    std::cout << "  Prefetch enabled: " << (config_.enable_prefetch ? "yes" : "no") << std::endl;
    
    return true;
}

bool MemoryManager::Start() {
    if (running_.load()) {
        return true;
    }
    
    running_.store(true);
    
    // Start eviction thread
    if (pthread_create(&eviction_thread_, nullptr,
                       [](void* arg) -> void* {
                           static_cast<MemoryManager*>(arg)->EvictionThread();
                           return nullptr;
                       }, this) != 0) {
        std::cerr << "Failed to create eviction thread" << std::endl;
        running_.store(false);
        return false;
    }
    
    // Start prefetch thread if enabled
    if (config_.enable_prefetch) {
        if (pthread_create(&prefetch_thread_, nullptr,
                           [](void* arg) -> void* {
                               static_cast<MemoryManager*>(arg)->PrefetchThread();
                               return nullptr;
                           }, this) != 0) {
            std::cerr << "Failed to create prefetch thread" << std::endl;
            running_.store(false);
            pthread_join(eviction_thread_, nullptr);
            return false;
        }
    }
    
    return true;
}

void MemoryManager::Stop() {
    if (!running_.load()) {
        return;
    }
    
    running_.store(false);
    
    if (eviction_thread_) {
        pthread_join(eviction_thread_, nullptr);
        eviction_thread_ = 0;
    }
    
    if (prefetch_thread_) {
        pthread_join(prefetch_thread_, nullptr);
        prefetch_thread_ = 0;
    }
}

void MemoryManager::EvictionThread() {
    std::cout << "Eviction thread started" << std::endl;
    
    while (running_.load()) {
        // Check if we need to evict pages
        MemoryStats stats = GetMemoryStats();
        
        if (stats.resident_pages > config_.max_ram_pages) {
            size_t pages_to_evict = stats.resident_pages - config_.max_ram_pages;
            pages_to_evict = std::min(pages_to_evict, size_t(100)); // Limit batch size
            
            if (EvictPages(pages_to_evict)) {
                pthread_mutex_lock(&stats_mutex_);
                stats_recent_evictions_ += pages_to_evict;
                pthread_mutex_unlock(&stats_mutex_);
            }
        }
        
        // Sleep for a short interval
        usleep(10000); // 10ms
    }
    
    std::cout << "Eviction thread stopped" << std::endl;
}

void MemoryManager::PrefetchThread() {
    std::cout << "Prefetch thread started" << std::endl;
    
    while (running_.load()) {
        // Process prefetch queue
        std::vector<size_t> prefetch_batch;
        
        pthread_mutex_lock(&prefetch_mutex_);
        if (!prefetch_queue_.empty()) {
            size_t batch_size = std::min(prefetch_queue_.size(), config_.prefetch_depth);
            prefetch_batch.assign(prefetch_queue_.begin(), prefetch_queue_.begin() + batch_size);
            prefetch_queue_.erase(prefetch_queue_.begin(), prefetch_queue_.begin() + batch_size);
        }
        pthread_mutex_unlock(&prefetch_mutex_);
        
        // Prefetch the batch
        if (!prefetch_batch.empty()) {
            PrefetchPages(prefetch_batch);
            
            pthread_mutex_lock(&stats_mutex_);
            stats_recent_prefetches_ += prefetch_batch.size();
            pthread_mutex_unlock(&stats_mutex_);
        }
        
        // Sleep for a short interval
        usleep(1000); // 1ms
    }
    
    std::cout << "Prefetch thread stopped" << std::endl;
}

void MemoryManager::OnPageAccess(size_t page_idx) {
    UpdatePageMetadata(page_idx);
    
    // Add to access history for pattern detection
    pthread_mutex_lock(&history_mutex_);
    access_history_.push_back(page_idx);
    if (access_history_.size() > MAX_ACCESS_HISTORY) {
        access_history_.erase(access_history_.begin());
    }
    pthread_mutex_unlock(&history_mutex_);
    
    // Add to LRU list
    pthread_mutex_lock(&lru_mutex_);
    // Move to end (most recently used)
    auto it = std::find(lru_list_.begin(), lru_list_.end(), page_idx);
    if (it != lru_list_.end()) {
        lru_list_.erase(it);
    }
    lru_list_.push_back(page_idx);
    pthread_mutex_unlock(&lru_mutex_);
    
    // Trigger prefetch if enabled
    if (config_.enable_prefetch) {
        std::vector<size_t> accessed = {page_idx};
        PrefetchPages(accessed);
    }
}

void MemoryManager::OnPageAllocate(size_t page_idx) {
    // Add to LRU list
    pthread_mutex_lock(&lru_mutex_);
    lru_list_.push_back(page_idx);
    pthread_mutex_unlock(&lru_mutex_);
}

bool MemoryManager::EvictPages(size_t num_pages) {
    switch (config_.eviction_policy) {
        case EvictionPolicy::LRU:
            return EvictLRU(num_pages) > 0;
        case EvictionPolicy::CLOCK:
            return EvictClock(num_pages) > 0;
        case EvictionPolicy::ADAPTIVE:
            return EvictAdaptive(num_pages) > 0;
        default:
            return false;
    }
}

size_t MemoryManager::EvictLRU(size_t num_pages) {
    size_t evicted = 0;
    
    pthread_mutex_lock(&lru_mutex_);
    
    // Iterate from the beginning (least recently used)
    auto it = lru_list_.begin();
    while (it != lru_list_.end() && evicted < num_pages) {
        size_t page_idx = *it;
        
        if (ShouldEvictPage(page_idx)) {
            if (pager_->EvictPage(page_idx)) {
                it = lru_list_.erase(it);
                evicted++;
            } else {
                ++it;
            }
        } else {
            ++it;
        }
    }
    
    pthread_mutex_unlock(&lru_mutex_);
    
    return evicted;
}

size_t MemoryManager::EvictClock(size_t num_pages) {
    size_t evicted = 0;
    
    pthread_mutex_lock(&clock_mutex_);
    
    size_t start_hand = clock_hand_;
    size_t total_pages = pager_->GetArenaSize() / 4096;
    
    while (evicted < num_pages && clock_hand_ != start_hand) {
        if (ShouldEvictPage(clock_hand_)) {
            if (pager_->EvictPage(clock_hand_)) {
                evicted++;
            }
        }
        
        clock_hand_ = (clock_hand_ + 1) % total_pages;
        
        if (clock_hand_ == 0 && start_hand == 0) {
            break; // Prevent infinite loop
        }
    }
    
    pthread_mutex_unlock(&clock_mutex_);
    
    return evicted;
}

size_t MemoryManager::EvictAdaptive(size_t num_pages) {
    // Simple adaptive: use LRU for now, could be enhanced with ML models
    return EvictLRU(num_pages);
}

void MemoryManager::PrefetchPages(const std::vector<size_t>& accessed_pages) {
    if (!config_.enable_prefetch || accessed_pages.empty()) {
        return;
    }
    
    std::vector<size_t> candidates = FindPrefetchCandidates(accessed_pages);
    
    pthread_mutex_lock(&prefetch_mutex_);
    prefetch_queue_.insert(prefetch_queue_.end(), candidates.begin(), candidates.end());
    pthread_mutex_unlock(&prefetch_mutex_);
}

std::vector<size_t> MemoryManager::FindPrefetchCandidates(const std::vector<size_t>& accessed_pages) {
    std::vector<size_t> candidates;
    
    // Simple sequential prefetch: assume next pages will be accessed
    for (size_t page_idx : accessed_pages) {
        for (size_t i = 1; i <= config_.prefetch_lookahead; i++) {
            size_t candidate = page_idx + i;
            
            // Check if page exists and is on disk
            if (candidate < pager_->GetArenaSize() / 4096) {
                PageMeta* meta = pager_->GetPageMeta(candidate);
                if (meta && meta->state == PageState::ON_DISK) {
                    candidates.push_back(candidate);
                }
            }
        }
    }
    
    // Remove duplicates
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    
    // Limit to prefetch depth
    if (candidates.size() > config_.prefetch_depth) {
        candidates.resize(config_.prefetch_depth);
    }
    
    return candidates;
}

void MemoryManager::UpdatePageMetadata(size_t page_idx) {
    // Update access timestamp
    PageMeta* meta = pager_->GetPageMeta(page_idx);
    if (meta) {
        meta->last_access_ts = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
}

bool MemoryManager::ShouldEvictPage(size_t page_idx) const {
    PageMeta* meta = pager_->GetPageMeta(page_idx);
    if (!meta) {
        return false;
    }
    
    // Don't evict pages that are in flight
    if (meta->state == PageState::IN_FLIGHT) {
        return false;
    }
    
    // Don't evict pages with high reference count
    if (meta->refcount > 0) {
        return false;
    }
    
    // Don't evict recently accessed pages
    auto now = std::chrono::steady_clock::now();
    auto access_time = std::chrono::steady_clock::time_point(
        std::chrono::nanoseconds(meta->last_access_ts));
    auto age = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - access_time).count();
    
    if (age < 100) { // 100ms threshold
        return false;
    }
    
    return true;
}

MemoryManager::MemoryStats MemoryManager::GetMemoryStats() const {
    MemoryStats stats;
    
    // Get basic counts
    stats.total_pages = pager_->GetArenaSize() / 4096;
    
    // Count pages by state
    stats.resident_pages = 0;
    stats.pages_on_disk = 0;
    stats.pages_in_flight = 0;
    stats.dirty_pages = 0;
    
    for (size_t i = 0; i < stats.total_pages; i++) {
        PageMeta* meta = pager_->GetPageMeta(i);
        if (meta) {
            switch (meta->state) {
                case PageState::IN_RAM:
                    stats.resident_pages++;
                    if (meta->is_dirty) {
                        stats.dirty_pages++;
                    }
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
    }
    
    // Calculate ratios
    stats.resident_ratio = static_cast<double>(stats.resident_pages) / stats.total_pages;
    stats.dirty_ratio = static_cast<double>(stats.dirty_pages) / stats.total_pages;
    
    // Get recent statistics
    pthread_mutex_lock(&stats_mutex_);
    stats.recent_evictions = stats_recent_evictions_;
    stats.recent_prefetches = stats_recent_prefetches_;
    
    // Reset recent counters periodically
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        now - stats_last_reset_).count();
    
    if (elapsed > 1) { // Reset every second
        stats_recent_evictions_ = 0;
        stats_recent_prefetches_ = 0;
        stats_last_reset_ = now;
    }
    pthread_mutex_unlock(&stats_mutex_);
    
    // Calculate average access interval
    pthread_mutex_lock(&history_mutex_);
    if (access_history_.size() >= 2) {
        std::vector<double> intervals;
        for (size_t i = 1; i < access_history_.size(); i++) {
            intervals.push_back(1000.0); // Simplified: assume 1ms intervals
        }
        
        if (!intervals.empty()) {
            stats.avg_access_interval_us = std::accumulate(intervals.begin(), intervals.end(), 0.0) / intervals.size();
        }
    }
    pthread_mutex_unlock(&history_mutex_);
    
    return stats;
}

MemoryManager::AccessPattern MemoryManager::AnalyzeAccessPattern() const {
    AccessPattern pattern;
    
    pthread_mutex_lock(&history_mutex_);
    
    if (access_history_.size() < 10) {
        pattern.type = AccessPattern::UNKNOWN;
        pattern.confidence = 0.0;
        pthread_mutex_unlock(&history_mutex_);
        return pattern;
    }
    
    // Analyze last 100 accesses
    size_t analysis_size = std::min(size_t(100), access_history_.size());
    auto start_it = access_history_.end() - analysis_size;
    
    // Check for sequential pattern
    bool is_sequential = true;
    for (size_t i = 1; i < analysis_size; i++) {
        if (start_it[i] != start_it[i-1] + 1) {
            is_sequential = false;
            break;
        }
    }
    
    if (is_sequential) {
        pattern.type = AccessPattern::SEQUENTIAL;
        pattern.stride = 1;
        pattern.confidence = 0.9;
    } else {
        // Check for strided pattern
        std::vector<size_t> diffs;
        for (size_t i = 1; i < analysis_size; i++) {
            diffs.push_back(start_it[i] - start_it[i-1]);
        }
        
        // Find most common stride
        std::sort(diffs.begin(), diffs.end());
        size_t most_common = diffs[diffs.size() / 2];
        
        size_t matching = 0;
        for (size_t diff : diffs) {
            if (diff == most_common) {
                matching++;
            }
        }
        
        double stride_confidence = static_cast<double>(matching) / diffs.size();
        
        if (stride_confidence > 0.7 && most_common > 1) {
            pattern.type = AccessPattern::STRIDED;
            pattern.stride = most_common;
            pattern.confidence = stride_confidence;
        } else {
            pattern.type = AccessPattern::RANDOM;
            pattern.stride = 0;
            pattern.confidence = 0.5;
        }
    }
    
    pthread_mutex_unlock(&history_mutex_);
    
    return pattern;
}

void MemoryManager::SetEvictionPolicy(EvictionPolicy policy) {
    config_.eviction_policy = policy;
    
    // Reset clock hand when switching to CLOCK policy
    if (policy == EvictionPolicy::CLOCK) {
        pthread_mutex_lock(&clock_mutex_);
        clock_hand_ = 0;
        pthread_mutex_unlock(&clock_mutex_);
    }
}

size_t MemoryManager::SyncDirtyPages(size_t max_pages) {
    size_t synced = 0;
    size_t total_pages = pager_->GetArenaSize() / 4096;
    
    for (size_t i = 0; i < total_pages && synced < max_pages; i++) {
        PageMeta* meta = pager_->GetPageMeta(i);
        if (meta && meta->state == PageState::IN_RAM && meta->is_dirty) {
            // In a real implementation, this would trigger async write
            meta->is_dirty = false;
            synced++;
        }
    }
    
    return synced;
}

} // namespace tiered_memory
