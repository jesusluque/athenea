// Copyright (c) 2026 jesus luque.
//
// The device a command draws on. Run as a program, a command opens its own
// and lets it go when it ends. Run inside a host that keeps the process
// (athenea-mcp, for the OpenFX node's neural scenes), the device and its
// shader library are kept for the next command: a scene's frame then costs
// its drawing, not a device opened and its kernels compiled again.
#pragma once

#include <memory>

#include "athenea/core/Result.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"

namespace athenea::cli {

struct CommandGpu {
    std::shared_ptr<gpu::Device>        device;
    std::shared_ptr<gpu::ShaderLibrary> library;
};

/// Keeps the device between commands (on) or not (off, the default).
void holdCommandGpu(bool on);

/// The device and library for this command: the one kept, or a new one.
[[nodiscard]] Result<CommandGpu> commandGpu();

}   // namespace athenea::cli
