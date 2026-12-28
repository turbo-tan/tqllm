#pragma once
// How many of the oldest K/V positions are read through stand-ins. The card holds a copy of that number (two uploads), and
// attention reads the stand-ins below it and the exact rows from it on, so the two must agree. The host's number moves only
// after the uploads succeeded; if one failed, the card may hold half of it, and sync() repeats them before the next use.
// Pure C++: tests/compacted_prefix.cpp.
#include <cstdint>

namespace tqllm {

class CompactedPrefix {
public:
    int64_t end() const { return end_; }
    template <class Upload> void move(int64_t end, Upload && upload) {
        behind_ = true;
        upload(end);  // may throw
        end_ = end, behind_ = false;
    }
    template <class Upload> void sync(Upload && upload) { if (behind_) move(end_, upload); }

private:
    int64_t end_ = 0;
    bool behind_ = false;  // an upload failed: the card's number is unknown
};

}  // namespace tqllm
