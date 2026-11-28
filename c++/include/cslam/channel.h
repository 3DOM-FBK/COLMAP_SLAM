// Thread-safe FIFO queue that connects two modules running on different threads.
// The producer push()es and close()s when done; the consumer pop()s until it
// gets std::nullopt.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>

namespace cslam {

template <typename T>
class Channel {
public:
    // capacity 0 = unbounded. With a capacity, push() blocks while the queue is
    // full, so a slow consumer slows the producer down instead of using memory.
    explicit Channel(std::size_t capacity = 0) : capacity_(capacity) {}

    // Returns false (and drops the value) if the channel is closed.
    bool push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return closed_ || capacity_ == 0 || queue_.size() < capacity_; });
        if (closed_) return false;
        queue_.push_back(std::move(value));
        not_empty_.notify_one();
        return true;
    }

    // Blocks until a value is available. Returns std::nullopt once the channel
    // is closed and empty.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) return std::nullopt;
        T value = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return value;
    }

    // Non-blocking pop.
    std::optional<T> tryPop() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty()) return std::nullopt;
        T value = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return value;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    // No more values will be pushed. Values already queued can still be popped.
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    std::size_t capacity_;
    std::deque<T> queue_;
    bool closed_ = false;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_, not_full_;
};

}  // namespace cslam
