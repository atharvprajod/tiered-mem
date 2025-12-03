#include "io_uring_layer.h"
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <sys/mman.h>
#include <algorithm>
#include <iostream>
#include <chrono>
#include <cstring>

namespace tiered_memory {

// Helper function to allocate aligned buffer
void* AllocateAlignedBuffer(size_t size, size_t alignment) {
    void* ptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
}

void FreeAlignedBuffer(void* buffer) {
    free(buffer);
}

IORingLayer::IORingLayer(const IORingConfig& config, UserfaultfdPager* pager)
    : config_(config), pager_(pager), backing_fd_(-1),
      submission_thread_(0), completion_thread_(0), running_(false),
      next_op_id_(1) {
    
    // Initialize statistics
    memset(&stats_, 0, sizeof(stats_));
    
    // Initialize mutexes
    pthread_mutex_init(&pending_ops_mutex_, nullptr);
    pthread_mutex_init(&buffer_pool_mutex_, nullptr);
    pthread_mutex_init(&stats_mutex_, nullptr);
    pthread_mutex_init(&timing_mutex_, nullptr);
}

IORingLayer::~IORingLayer() {
    Stop();
    
    if (backing_fd_ >= 0) {
        close(backing_fd_);
    }
    
    // Clean up buffer pool
    for (void* buffer : allocated_buffers_) {
        FreeAlignedBuffer(buffer);
    }
    
    // Clean up mutexes
    pthread_mutex_destroy(&pending_ops_mutex_);
    pthread_mutex_destroy(&buffer_pool_mutex_);
    pthread_mutex_destroy(&stats_mutex_);
    pthread_mutex_destroy(&timing_mutex_);
}

bool IORingLayer::Initialize() {
    // Initialize io_uring
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    
    if (io_uring_queue_init_params(config_.queue_depth, &ring_, &params) < 0) {
        std::cerr << "Failed to initialize io_uring: " << strerror(errno) << std::endl;
        return false;
    }
    
    // Open backing file
    backing_fd_ = open(config_.backing_file.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
    if (backing_fd_ < 0) {
        std::cerr << "Failed to open backing file: " << strerror(errno) << std::endl;
        io_uring_queue_exit(&ring_);
        return false;
    }
    
    // Pre-allocate backing file (optional, for better performance)
    if (ftruncate(backing_fd_, 512ULL * 1024 * 1024 * 1024) < 0) {
        std::cerr << "Failed to pre-allocate backing file: " << strerror(errno) << std::endl;
        // Non-fatal error, continue
    }
    
    // Initialize buffer pool
    for (size_t i = 0; i < config_.buffer_pool_size; i++) {
        void* buffer = AllocateAlignedBuffer(4096, 4096);
        if (buffer) {
            buffer_pool_.push(buffer);
            allocated_buffers_.push_back(buffer);
        }
    }
    
    std::cout << "Initialized io_uring layer:" << std::endl;
    std::cout << "  Queue depth: " << config_.queue_depth << std::endl;
    std::cout << "  Backing file: " << config_.backing_file << std::endl;
    std::cout << "  Buffer pool size: " << allocated_buffers_.size() << std::endl;
    
    return true;
}

bool IORingLayer::Start() {
    if (running_.load()) {
        return true;
    }
    
    running_.store(true);
    
    // Start submission thread
    if (pthread_create(&submission_thread_, nullptr,
                       [](void* arg) -> void* {
                           static_cast<IORingLayer*>(arg)->SubmissionThread();
                           return nullptr;
                       }, this) != 0) {
        std::cerr << "Failed to create submission thread" << std::endl;
        running_.store(false);
        return false;
    }
    
    // Start completion thread
    if (pthread_create(&completion_thread_, nullptr,
                       [](void* arg) -> void* {
                           static_cast<IORingLayer*>(arg)->CompletionThread();
                           return nullptr;
                       }, this) != 0) {
        std::cerr << "Failed to create completion thread" << std::endl;
        running_.store(false);
        pthread_join(submission_thread_, nullptr);
        return false;
    }
    
    return true;
}

void IORingLayer::Stop() {
    if (!running_.load()) {
        return;
    }
    
    running_.store(false);
    
    if (submission_thread_) {
        pthread_join(submission_thread_, nullptr);
        submission_thread_ = 0;
    }
    
    if (completion_thread_) {
        pthread_join(completion_thread_, nullptr);
        completion_thread_ = 0;
    }
    
    io_uring_queue_exit(&ring_);
}

void IORingLayer::SubmissionThread() {
    std::cout << "I/O submission thread started" << std::endl;
    
    while (running_.load()) {
        // Check for pending operations
        pthread_mutex_lock(&pending_ops_mutex_);
        bool has_pending = !pending_ops_.empty();
        pthread_mutex_unlock(&pending_ops_mutex_);
        
        if (!has_pending) {
            // No pending operations, sleep briefly
            usleep(100);
            continue;
        }
        
        // Get an SQE
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
        if (!sqe) {
            // No available SQEs, wait for completions
            usleep(10);
            continue;
        }
        
        // Get the next operation
        pthread_mutex_lock(&pending_ops_mutex_);
        auto it = pending_ops_.begin();
        uint64_t op_id = it->first;
        std::unique_ptr<IOOperation> op = std::move(it->second);
        pending_ops_.erase(it);
        pthread_mutex_unlock(&pending_ops_mutex_);
        
        // Record operation start time
        pthread_mutex_lock(&timing_mutex_);
        op_start_time_[op_id] = std::chrono::steady_clock::now();
        pthread_mutex_unlock(&timing_mutex_);
        
        // Prepare the operation
        switch (op->type) {
            case IOOperation::READ:
                io_uring_prep_read(sqe, backing_fd_, op->buffer, op->size, op->offset);
                {
                    pthread_mutex_lock(&stats_mutex_);
                    stats_.submitted_reads++;
                    pthread_mutex_unlock(&stats_mutex_);
                }
                break;
                
            case IOOperation::WRITE:
                io_uring_prep_write(sqe, backing_fd_, op->buffer, op->size, op->offset);
                {
                    pthread_mutex_lock(&stats_mutex_);
                    stats_.submitted_writes++;
                    pthread_mutex_unlock(&stats_mutex_);
                }
                break;
                
            case IOOperation::FADVISE:
                io_uring_prep_fadvise(sqe, backing_fd_, op->offset, op->size, POSIX_FADV_WILLNEED);
                break;
        }
        
        // Set user data
        sqe->user_data = op_id;
        
        // Store operation for completion handling
        pthread_mutex_lock(&pending_ops_mutex_);
        pending_ops_[op_id] = std::move(op);
        pthread_mutex_unlock(&pending_ops_mutex_);
        
        // Submit the operation
        io_uring_submit(&ring_);
    }
    
    std::cout << "I/O submission thread stopped" << std::endl;
}

void IORingLayer::CompletionThread() {
    std::cout << "I/O completion thread started" << std::endl;
    
    while (running_.load()) {
        // Wait for completion
        struct io_uring_cqe* cqe;
        int ret = io_uring_wait_cqe(&ring_, &cqe);
        
        if (ret < 0) {
            if (errno == EINTR) continue;
            std::cerr << "Error waiting for completion: " << strerror(errno) << std::endl;
            break;
        }
        
        // Process the completion
        ProcessCompletion(cqe);
        
        // Mark the CQE as seen
        io_uring_cqe_seen(&ring_, cqe);
    }
    
    std::cout << "I/O completion thread stopped" << std::endl;
}

void IORingLayer::ProcessCompletion(struct io_uring_cqe* cqe) {
    uint64_t op_id = cqe->user_data;
    int res = cqe->res;
    
    // Get the operation
    pthread_mutex_lock(&pending_ops_mutex_);
    auto it = pending_ops_.find(op_id);
    if (it == pending_ops_.end()) {
        pthread_mutex_unlock(&pending_ops_mutex_);
        std::cerr << "Unknown operation ID: " << op_id << std::endl;
        return;
    }
    
    std::unique_ptr<IOOperation> op = std::move(it->second);
    pending_ops_.erase(it);
    pthread_mutex_unlock(&pending_ops_mutex_);
    
    // Calculate latency
    pthread_mutex_lock(&timing_mutex_);
    auto start_it = op_start_time_.find(op_id);
    if (start_it != op_start_time_.end()) {
        auto end_time = std::chrono::steady_clock::now();
        auto latency = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_it->second).count();
        
        pthread_mutex_lock(&stats_mutex_);
        if (op->type == IOOperation::READ) {
            stats_.avg_read_latency_us = (stats_.avg_read_latency_us * stats_.completed_reads + latency) / 
                                         (stats_.completed_reads + 1);
            stats_.completed_reads++;
        } else if (op->type == IOOperation::WRITE) {
            stats_.avg_write_latency_us = (stats_.avg_write_latency_us * stats_.completed_writes + latency) / 
                                          (stats_.completed_writes + 1);
            stats_.completed_writes++;
        }
        pthread_mutex_unlock(&stats_mutex_);
        
        op_start_time_.erase(start_it);
    }
    pthread_mutex_unlock(&timing_mutex_);
    
    // Handle the result
    bool success = (res >= 0);
    if (!success) {
        std::cerr << "I/O operation failed: " << strerror(-res) << std::endl;
        pthread_mutex_lock(&stats_mutex_);
        stats_.io_errors++;
        pthread_mutex_unlock(&stats_mutex_);
    }
    
    // Call the callback if provided
    if (op->callback) {
        op->callback(success);
    }
    
    // Return buffer to pool if it's a read operation
    if (op->type == IOOperation::READ && op->buffer) {
        FreeBuffer(op->buffer);
    }
}

bool IORingLayer::SubmitRead(size_t page_idx, void* buffer, size_t size, 
                            off_t offset, std::function<void(bool)> callback) {
    if (!running_.load()) {
        return false;
    }
    
    auto op = std::make_unique<IOOperation>();
    op->type = IOOperation::READ;
    op->page_idx = page_idx;
    op->buffer = buffer;
    op->size = size;
    op->offset = offset;
    op->callback = callback;
    
    uint64_t op_id = next_op_id_++;
    
    pthread_mutex_lock(&pending_ops_mutex_);
    pending_ops_[op_id] = std::move(op);
    pthread_mutex_unlock(&pending_ops_mutex_);
    
    return true;
}

bool IORingLayer::SubmitWrite(size_t page_idx, const void* buffer, size_t size,
                             off_t offset, std::function<void(bool)> callback) {
    if (!running_.load()) {
        return false;
    }
    
    // Allocate a buffer and copy the data
    void* write_buffer = AllocateBuffer();
    if (!write_buffer) {
        return false;
    }
    
    memcpy(write_buffer, buffer, size);
    
    auto op = std::make_unique<IOOperation>();
    op->type = IOOperation::WRITE;
    op->page_idx = page_idx;
    op->buffer = write_buffer;
    op->size = size;
    op->offset = offset;
    op->callback = [this, callback, write_buffer](bool success) {
        if (callback) {
            callback(success);
        }
        FreeBuffer(write_buffer);
    };
    
    uint64_t op_id = next_op_id_++;
    
    pthread_mutex_lock(&pending_ops_mutex_);
    pending_ops_[op_id] = std::move(op);
    pthread_mutex_unlock(&pending_ops_mutex_);
    
    return true;
}

bool IORingLayer::SubmitPrefetch(off_t offset, size_t size) {
    if (!running_.load()) {
        return false;
    }
    
    auto op = std::make_unique<IOOperation>();
    op->type = IOOperation::FADVISE;
    op->page_idx = 0;
    op->buffer = nullptr;
    op->size = size;
    op->offset = offset;
    
    uint64_t op_id = next_op_id_++;
    
    pthread_mutex_lock(&pending_ops_mutex_);
    pending_ops_[op_id] = std::move(op);
    pthread_mutex_unlock(&pending_ops_mutex_);
    
    return true;
}

void* IORingLayer::AllocateBuffer() {
    pthread_mutex_lock(&buffer_pool_mutex_);
    
    if (buffer_pool_.empty()) {
        pthread_mutex_unlock(&buffer_pool_mutex_);
        return AllocateAlignedBuffer(4096, 4096);
    }
    
    void* buffer = buffer_pool_.front();
    buffer_pool_.pop();
    pthread_mutex_unlock(&buffer_pool_mutex_);
    
    return buffer;
}

void IORingLayer::FreeBuffer(void* buffer) {
    pthread_mutex_lock(&buffer_pool_mutex_);
    
    if (buffer_pool_.size() < config_.buffer_pool_size) {
        buffer_pool_.push(buffer);
        pthread_mutex_unlock(&buffer_pool_mutex_);
    } else {
        pthread_mutex_unlock(&buffer_pool_mutex_);
        FreeAlignedBuffer(buffer);
    }
}

IORingLayer::Stats IORingLayer::GetStats() const {
    pthread_mutex_lock(&stats_mutex_);
    Stats stats = stats_;
    
    // Get pending operation count
    pthread_mutex_lock(&pending_ops_mutex_);
    stats.pending_ops = pending_ops_.size();
    pthread_mutex_unlock(&pending_ops_mutex_);
    
    // Get completion queue length
    stats.completion_queue_len = *ring_.cq.khead - *ring_.cq.ktail;
    
    pthread_mutex_unlock(&stats_mutex_);
    return stats;
}

} // namespace tiered_memory