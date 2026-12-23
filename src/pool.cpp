#include "luna/pool.h"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <algorithm>

namespace luna {

struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv, done_cv;
    const std::function<void(int)>* body = nullptr;  // aponta pro do chamador (sem copiar)
    int total = 0;
    int grain = 1;
    std::atomic<int> next{0};
    std::atomic<int> remaining{0};
    int gen = 0;
    bool stop = false;
};

ThreadPool::ThreadPool(int n) : impl_(new Impl()) {
    const int hw = (int)std::thread::hardware_concurrency();
    if (n <= 0) {
        // LUNA_THREADS deixa o usuário ajustar sem recompilar — útil tanto
        // num PC com muitos núcleos (teto de 4 é conservador demais) quanto
        // num Android fraco (às vezes vale usar MENOS que todos os núcleos
        // pra não jogar o aparelho inteiro pro throttle térmico).
        const char* env = std::getenv("LUNA_THREADS");
        char* fim = nullptr;
        long v = env ? std::strtol(env, &fim, 10) : 0;
        if (env && fim != env && *fim == '\0' && v > 0) {
            // Teto de segurança: LUNA_THREADS=1000 criava 1000 threads
            // (pilha + contenção) e deixava tudo mais lento, sem aviso.
            // 2x os núcleos já cobre qualquer oversubscribe sensato.
            const long teto = hw > 0 ? 2L * hw : 8;
            if (v > teto) {
                std::fprintf(stderr,
                    "[pool] LUNA_THREADS=%ld acima do teto (%ld = 2x nucleos); usando %ld\n",
                    v, teto, teto);
                v = teto;
            }
            n = (int)v;
        } else {
            if (env && *env)
                std::fprintf(stderr,
                    "[pool] LUNA_THREADS='%s' invalido; usando o padrao\n", env);
            n = hw;
            if (n < 1) n = 1;
#if defined(__aarch64__) || defined(__arm__)
            // Celulares são big.LITTLE (ex: Helio G80 = 2 rápidos + 6 lentos): dividir o
            // trabalho igualmente entre 8 threads deixa os rápidos esperando os lentos.
            // Teste com `luna bench` e LUNA_THREADS=N pra achar o melhor no seu aparelho.
            if (n > 4) n = 4;
#else
            if (n > 8) n = 8;
#endif
        }
    }
    n_ = n;
    // Quem chama parallel_for também trabalha (work() no chamador), então
    // são n_-1 workers: antes eram n_ workers + chamador = n_+1 threads
    // disputando n_ núcleos — LUNA_THREADS=4 rodava 5, e =1 não era
    // serial de verdade (2 threads). Agora size() = threads trabalhando.
    for (int i = 0; i + 1 < n_; ++i)
        impl_->workers.emplace_back([this]{ loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lk(impl_->m);
        impl_->stop = true;
        ++impl_->gen;
    }
    impl_->cv.notify_all();
    for (auto& t : impl_->workers) if (t.joinable()) t.join();
    delete impl_;
}

void ThreadPool::work() {
    // Pega `grain` linhas por vez: com 1 so, 4 threads brigavam por um
    // contador atomico a cada linha (151936 vezes so na cabeca de saida).
    const int total = impl_->total, grain = impl_->grain;
    const auto& body = *impl_->body;
    while (true) {
        int i = impl_->next.fetch_add(grain);
        if (i >= total) break;
        int e = i + grain < total ? i + grain : total;
        for (; i < e; ++i) body(i);
    }
    if (impl_->remaining.fetch_sub(1) == 1) {
        std::unique_lock<std::mutex> lk(impl_->m);
        impl_->done_cv.notify_one();
    }
}

void ThreadPool::loop() {
    int last = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(impl_->m);
            impl_->cv.wait(lk, [&]{ return impl_->stop || impl_->gen != last; });
            if (impl_->stop) return;
            last = impl_->gen;
        }
        work();
    }
}

void ThreadPool::parallel_for(int total, const std::function<void(int)>& body) {
    if (total <= 0) return;
    if (n_ <= 1 || total == 1) {
        for (int i = 0; i < total; ++i) body(i);
        return;
    }
    {
        std::unique_lock<std::mutex> lk(impl_->m);
        impl_->body = &body;
        impl_->total = total;
        impl_->grain = std::max(1, total / (n_ * 16));
        impl_->next.store(0);
        impl_->remaining.store(n_);  // (n_-1) workers + o chamador
        ++impl_->gen;
    }
    impl_->cv.notify_all();
    work();
    std::unique_lock<std::mutex> lk(impl_->m);
    impl_->done_cv.wait(lk, [this]{ return impl_->remaining.load() == 0; });
}

ThreadPool& global_pool() {
    static ThreadPool pool(0);
    return pool;
}

}
