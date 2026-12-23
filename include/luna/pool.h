#pragma once
#include <functional>

namespace luna {

class ThreadPool {
public:
    explicit ThreadPool(int n = 0);
    ~ThreadPool();
    void parallel_for(int total, const std::function<void(int)>& body);
    int size() const { return n_; }

private:
    void loop();
    void work();
    int n_;
    struct Impl;
    Impl* impl_;
};

// Pool global (usado pelo matmul)
ThreadPool& global_pool();

}
