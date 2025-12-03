#ifndef TIERED_MEMORY_IO_URING_LAYER_H
#define TIERED_MEMORY_IO_URING_LAYER_H

#include <liburing.h>
#include <pthread.h>
#include <atomic>
#include <queue>
#include <memory>
#include <functional>
#include <unordered_map>
#include <chrono>
#include <string>
#include <cstdint>

namespace tiered_memory {

// Forward declarations
class UserfaultfdPager;

struct IORingConfig {
    unsigned int queue_depth;
    unsigned int flags;
    std::string backing_file;
    size_t buffer_pool_size;
    
    IORingConfig() : queue_depth(1024),
                     flags(0),
                     backing_file("/mnt/nvme0/tiered_arena.bin"),
                     buffer_pool_size(1024) {}
};

struct IOOperation {
    enum Type {
        READ,
        WRITE,
        FADVISE
    };
    
    Type type;
    size_t page_idx;
    void* buffer;
    size_t size;
    off_t offset;
    std::function<void(bool)> callback;
    
    IOOperation() : type(READ), page_idx(0), buffer(nullptr), 
                   size(0), offset(0) {}
};

class IORingLayer {
public:
    IORingLayer(const IORingConfig& config, UserfaultfdPager* pager);
    ~IORingLayer();
    
    // Initialize the I/O ring
    bool Initialize();
    
    // Start the I/O threads
    bool Start();
    
    // Stop the I/O threads
    void Stop();
    
    // Submit a read operation
    bool SubmitRead(size_t page_idx, void* buffer, size_t size, 
                    off_t offset, std::function<void(bool)> callback = nullptr);
    
    // Submit a write operation
    bool SubmitWrite(size_t page_idx, const void* buffer, size_t size,
                     off_t offset, std::function<void(bool)> callback = nullptr);
    
    // Submit a prefetch operation
    bool SubmitPrefetch(off_t offset, size_t size);
    
    // Get statistics
    struct Stats {
        uint64_t submitted_reads;
        uint64_t completed_reads;
        uint64_t submitted_writes;
        uint64_t completed_writes;
        uint64_t io_errors;
        double avg_read_latency_us;
        double avg_write_latency_us;
        uint32_t pending_ops;
        uint32_t completion_queue_len;
    };
    
    Stats GetStats() const;
    
    // Buffer pool management
    void* AllocateBuffer();
    void FreeBuffer(void* buffer);
    
private:
    // I/O submission thread
    void SubmissionThread();
    
    // I/O completion thread
    void CompletionThread();
    
    // Process completed I/O operations
    void ProcessCompletion(struct io_uring_cqe* cqe);
    
    // Configuration
    IORingConfig config_;
    UserfaultfdPager* pager_;
    
    // io_uring instance
    struct io_uring ring_;
    int backing_fd_;
    
    // Thread management
    pthread_t submission_thread_;
    pthread_t completion_thread_;
    std::atomic<bool> running_;
    
    // Operation tracking
    std::atomic<uint64_t> next_op_id_;
    std::unordered_map<uint64_t, std::unique_ptr<IOOperation>> pending_ops_;
    mutable pthread_mutex_t pending_ops_mutex_;
    
    // Buffer pool
    std::queue<void*> buffer_pool_;
    pthread_mutex_t buffer_pool_mutex_;
    std::vector<void*> allocated_buffers_;
    
    // Statistics
    mutable pthread_mutex_t stats_mutex_;
    Stats stats_;
    
    // Timing
    std::unordered_map<uint64_t, std::chrono::steady_clock::time_point> op_start_time_;
    pthread_mutex_t timing_mutex_;
    
    // Disable copy and assignment
    IORingLayer(const IORingLayer&) = delete;
    IORingLayer& operator=(const IORingLayer&) = delete;
};

// Helper functions
void* AllocateAlignedBuffer(size_t size, size_t alignment);
void FreeAlignedBuffer(void* buffer);

} // namespace tiered_memory

#endif // TIERED_MEMORY_IO_URING_LAYER_H
