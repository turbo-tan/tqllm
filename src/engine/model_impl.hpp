#pragma once
// tqllm::Model's state: the engine the registry picked for the model (src/engine/registry.hpp).
#include "device_free.hpp"
#include "engine.hpp"
#include <memory>
#include <optional>

namespace tqllm {
struct Model::Impl {
    std::optional<VramBudget> budget;  // before the engine: set for its load, given up after its memory
    std::unique_ptr<Engine> e;
};
}  // namespace tqllm
