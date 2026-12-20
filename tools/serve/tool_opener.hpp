#pragma once

#include <algorithm>
#include <iterator>
#include <string_view>

namespace tqserve {

inline constexpr std::string_view kDsmlCalls0 = "< calls>";
inline constexpr std::string_view kDsmlCalls1 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
inline constexpr std::string_view kDsmlInvoke0 = "< invoke ";
inline constexpr std::string_view kDsmlInvoke1 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke ";
inline constexpr std::string_view kAtemCalls = "<atem:function_calls>";
inline constexpr std::string_view kAtemInvoke = "<atem:invoke ";
inline constexpr std::string_view kToolOpenMarkers[] = {
    "<" "function=", "<" "tool_call>",
    kDsmlCalls0, kDsmlCalls1,
    kAtemCalls, kAtemInvoke
};

struct ToolOpener {
    size_t at = std::string_view::npos;
    size_t invocation = std::string_view::npos;
};

class ToolOpenerScan {
public:
    ToolOpener scan(std::string_view t, bool streaming = false) {
        if (next_ > t.size()) *this = {};  // A completed stop can shorten the prefix available to scan.
        if (opener_.at != std::string_view::npos) return opener_;
        while (next_ <= t.size()) {
            if (envelope_ != std::string_view::npos) {
                next_ = std::min(t.size(), t.find_first_not_of(" \t\r\n", next_));
                const auto tail = t.substr(next_);
                if (tail.starts_with(kDsmlInvoke0) || tail.starts_with(kDsmlInvoke1))
                    return opener_ = {envelope_, next_};
                if (kDsmlInvoke0.starts_with(tail) || kDsmlInvoke1.starts_with(tail)) {
                    if (streaming || !tail.empty()) return {envelope_, next_};
                    return {};
                }
                envelope_ = std::string_view::npos;
            }
            const size_t at = t.find('<', next_);
            if (at == std::string_view::npos) {
                next_ = t.size();
                break;
            }
            const auto tail = t.substr(at);
            next_ = at + 1;
            if (tail.starts_with(kDsmlCalls0) || tail.starts_with(kDsmlCalls1)) {
                envelope_ = at;
                next_ = at + (tail.starts_with(kDsmlCalls0) ? kDsmlCalls0.size() : kDsmlCalls1.size());
            } else if (tail.starts_with("<function=") || tail.starts_with("<tool_call>") ||
                       tail.starts_with(kAtemCalls) || tail.starts_with(kAtemInvoke)) {
                return opener_ = {at};
            } else if (streaming && std::any_of(std::begin(kToolOpenMarkers), std::end(kToolOpenMarkers),
                                               [&](std::string_view marker) { return marker.starts_with(tail); })) {
                next_ = at;
                return {at};
            }
        }
        return {};
    }

private:
    ToolOpener opener_;
    size_t next_ = 0, envelope_ = std::string_view::npos;
};

}  // namespace tqserve
