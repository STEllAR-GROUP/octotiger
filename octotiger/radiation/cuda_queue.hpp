// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <algorithm>
#include <exception>
#include <mutex>
#include <utility>

#include <hpx/include/future.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/threading/thread.hpp>

namespace octotiger::radiation {

// Eager aggregation as in the hydro GPU executor. Two workers per locality
// can overlap transfers and kernels. Additional HPX tasks lend their block
// until completion, so no copies of the host fields or waiting for a full
// batch are needed. Each active driver owns one CUDA stream and buffer.
// Launch must finish using all borrowed blocks before it returns or throws.
template<typename Block, auto Launch, int Limit>
class cuda_queue {
    static_assert(Limit > 0);
    struct request {
        const Block* data;
        hpx::promise<void> ready;
        request* next;
    };
    std::mutex mutex;
    request* head = nullptr;
    request* tail = nullptr;
    bool active[2] = {};

public:
    void submit(const Block& b, int limit) {
        std::unique_lock<std::mutex> lock(mutex);
        if (active[0] && active[1]) {
            // The queued request borrows this stack until the driver signals it.
            hpx::this_thread::disable_interruption guard;
            request item{&b, {}, nullptr};
            auto done = item.ready.get_future();
            if (tail) tail->next = &item;
            else head = &item;
            tail = &item;
            lock.unlock();
            done.get();
            return;
        }
        const int driver = active[0] ? 1 : 0;
        active[driver] = true;
        lock.unlock();
        limit = std::clamp(limit, 1, Limit);
        std::exception_ptr failure;
        try {
            const Block* first = &b;
            Launch(&first, 1, driver);
        } catch (...) {
            failure = std::current_exception();
        }
        for (;;) {
            request* jobs[Limit];
            const Block* blocks[Limit];
            lock.lock();
            if (!head) {
                active[driver] = false;
                break;
            }
            int count = 0;
            while (head && count < limit) {
                jobs[count] = head;
                blocks[count++] = head->data;
                head = head->next;
            }
            if (!head) tail = nullptr;
            lock.unlock();
            std::exception_ptr error;
            try {
                Launch(blocks, count, driver);
            } catch (...) {
                error = std::current_exception();
            }
            for (int i = 0; i < count; ++i) {
                // The submitting task can return as soon as it is signaled.
                auto ready = std::move(jobs[i]->ready);
                if (error) ready.set_exception(error);
                else ready.set_value();
            }
        }
        lock.unlock();
        if (failure) std::rethrow_exception(failure);
    }
};

} // namespace octotiger::radiation
