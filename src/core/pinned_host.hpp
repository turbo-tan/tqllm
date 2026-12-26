#pragma once
// Pinned host memory can run out before the RAM does: under WSL 2 and on Windows the system limits it for all programs
// together and gives no figure. So nothing is planned around it: a cache of experts takes what it is given, and when a later
// buffer is refused the cache gives as much back as that buffer needs (pin_or_give_back).
// Pure: the CUDA calls are in pinned_host_cuda.hpp.
#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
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

// Who can give pinned memory back. fn(bytes): bytes given back, 0 when none can go now. first: asked before the others (memory
// that lies idle goes before a cache in use). A giver that goes waits for a call of its fn on another thread. The calls do not
// wait for each other: fn may itself wait for a thread that asks here.
class PinnedGiver {
  public:
    explicit PinnedGiver(std::function<size_t(size_t)> fn, bool first = false) : slot_(std::make_shared<Slot>()) {
        slot_->fn = std::move(fn);
        auto & [mu, all] = givers(); std::lock_guard<std::mutex> lk(mu); all.insert(first ? all.begin() : all.end(), slot_);
    }
    ~PinnedGiver() {
        { auto & [mu, all] = givers(); std::lock_guard<std::mutex> lk(mu); all.erase(std::remove(all.begin(), all.end(), slot_), all.end()); }
        std::unique_lock<std::shared_mutex> gone(slot_->busy); slot_->fn = nullptr;
    }
    PinnedGiver(const PinnedGiver &) = delete;
    PinnedGiver & operator=(const PinnedGiver &) = delete;
    static size_t give_back(size_t bytes) noexcept {
        thread_local bool inside = false;
        if (inside) return 0;  // a giver that pins memory itself does not ask again
        struct Inside { bool & on; explicit Inside(bool & b) : on(b) { on = true; } ~Inside() { on = false; } } mark(inside);
        size_t given = 0;
        try {
            std::vector<std::shared_ptr<Slot>> all;
            { auto & [mu, reg] = givers(); std::lock_guard<std::mutex> lk(mu); all = reg; }
            for (auto & g : all) if (!given) try {  // one at a time: part of the bytes may be free, so the caller asks the system again
                std::shared_lock<std::shared_mutex> stays(g->busy);
                if (g->fn) given = g->fn(bytes);
            } catch (...) {}  // it keeps what it has
        } catch (...) {}  // no memory for the list
        return given;
    }
  private:
    struct Slot { std::shared_mutex busy; std::function<size_t(size_t)> fn; };
    static std::pair<std::mutex, std::vector<std::shared_ptr<Slot>>> & givers() { static std::pair<std::mutex, std::vector<std::shared_ptr<Slot>>> g; return g; }
    std::shared_ptr<Slot> slot_;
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
// short_of(): the last refusal was for memory; nothing is given back for another error.
template <class Alloc, class Short>
inline bool pin_or_give_back(size_t bytes, Alloc alloc, Short short_of) {
    while (!alloc()) if (!short_of() || !PinnedGiver::give_back(bytes)) return false;
    return true;
}
template <class Alloc>
inline bool pin_or_give_back(size_t bytes, Alloc alloc) { return pin_or_give_back(bytes, alloc, [] { return true; }); }

}  // namespace tqllm
