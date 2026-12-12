// Copyright (c) 2026 jesus luque.
#include "CommandGpu.h"

#include <mutex>

namespace athenea::cli {
namespace {

struct Held {
    std::mutex lock;
    bool       on = false;
    CommandGpu gpu;
};

Held& held() {
    static Held kept;
    return kept;
}

}   // namespace

void holdCommandGpu(bool on) {
    std::lock_guard<std::mutex> guard(held().lock);
    held().on = on;
    if (!on) held().gpu = {};
}

Result<CommandGpu> commandGpu() {
    std::lock_guard<std::mutex> guard(held().lock);
    if (held().on && held().gpu.device != nullptr) return held().gpu;
    auto device = gpu::Device::create();
    if (!device) return std::move(device).error();
    CommandGpu made{*device, std::make_shared<gpu::ShaderLibrary>(*device)};
    if (held().on) held().gpu = made;
    return made;
}

}   // namespace athenea::cli
