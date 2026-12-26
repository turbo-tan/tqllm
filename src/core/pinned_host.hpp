#pragma once
// Pinned host memory can run out before the RAM does: under WSL 2 and on Windows the system limits it for all programs
// together and gives no figure. So nothing is planned around it: a cache of experts takes what it is given, and when a later
// buffer is refused the cache gives as much back as that buffer needs (pin_or_give_back).
// Pure: the CUDA calls are in pinned_host_cuda.hpp.
#include <algorithm>
#include <cstddef>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

// What the user reads when nothing could be given back. The server's queue knows a memory fault by its first words.
inline std::string pin_refused_text(size_t bytes, bool wsl) {
    const size_t mb = (bytes + (size_t(1) << 20) - 1) >> 20;
    return "out of memory: the system did not let the server pin " + std::to_string(mb) + " MB more of the RAM for the graphics card" +
           (wsl ? " (WSL 2 gives only part of the RAM, to all programs together)" : "") +
           ". Close other programs that use the card, or start with a smaller --context.";
}

// Who can give pinned memory back. fn(bytes): bytes given back, 0 when none can go now.
class PinnedGiver {
  public:
    explicit PinnedGiver(std::function<size_t(size_t)> fn) : fn_(std::move(fn)) {
        auto & [mu, all] = givers(); std::lock_guard<std::mutex> lk(mu); all.push_back(this);
    }
    ~PinnedGiver() { auto & [mu, all] = givers(); std::lock_guard<std::mutex> lk(mu); all.erase(std::remove(all.begin(), all.end(), this), all.end()); }
    PinnedGiver(const PinnedGiver &) = delete;
    PinnedGiver & operator=(const PinnedGiver &) = delete;
    static size_t give_back(size_t bytes) {
        std::vector<PinnedGiver *> all;
        { auto & [mu, reg] = givers(); std::lock_guard<std::mutex> lk(mu); all = reg; }
        size_t given = 0;
        for (auto * g : all) if (given < bytes) try { given += g->fn_(bytes - given); } catch (...) {}  // it keeps what it has
        return given;
    }
  private:
    static std::pair<std::mutex, std::vector<PinnedGiver *>> & givers() { static std::pair<std::mutex, std::vector<PinnedGiver *>> g; return g; }
    std::function<size_t(size_t)> fn_;
};
// One block that must leave room for `beside` bytes pinned later: nullptr when they do not fit together, and nothing is held
// then. `beside` goes first: a refused block takes no time, a large one that has to go again does. 0: only the block.
template <class Alloc, class Free>
inline char * pin_whole(size_t bytes, size_t beside, Alloc alloc, Free release) {
    char * room = beside ? alloc(beside) : nullptr;
    if (beside && !room) return nullptr;
    char * p = alloc(bytes);
    if (room) release(room);
    return p;
}
// alloc(): false when refused. Asked again for as long as something is given back for it. false: refused for good.
template <class Alloc>
inline bool pin_or_give_back(size_t bytes, Alloc alloc) {
    while (!alloc()) if (!PinnedGiver::give_back(bytes)) return false;
    return true;
}

}  // namespace tqllm
