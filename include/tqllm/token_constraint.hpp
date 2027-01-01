#pragma once
// Which tokens may come next in a reply (a grammar, a JSON schema). The engine keeps one per slot, moves it along the
// output and asks it before it picks; it knows nothing about grammars (implementation: src/spec/grammar_constraint.cpp).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace tqllm {
// the reply cannot go on under its constraint (nothing is allowed, or checking it costs too much): this request fails, no other
struct ConstraintError : std::runtime_error { using std::runtime_error::runtime_error; };

// accept() and allowed() may throw ConstraintError.
class TokenConstraint {
public:
    virtual ~TokenConstraint() = default;
    virtual std::unique_ptr<TokenConstraint> clone() const = 0;  // cheap: a verify block holds one state per draft
    // moves past `token`; false when it may not come here (the state is then void)
    virtual bool accept(uint32_t token) = 0;
    // keep[i] = 1 when ids[i] may come next, else 0
    virtual void allowed(const int * ids, size_t n, uint8_t * keep) const = 0;
};
}  // namespace tqllm
