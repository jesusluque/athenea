// Copyright (c) 2026 jesus luque.
//
// A GpuScene as hardware acceleration structures: one bottom level per mesh,
// over the scene's own pools (no copies), rebuilt when the pools are; one top
// level per frame, whose instance descriptors a kernel writes from the
// instance records in the backend's layout -- instanced sets' transforms never
// come to the host.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <slang-rhi.h>

#include "athenea/core/Result.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/world/GpuScene.h"

namespace athenea::gpu {
class ShaderLibrary;
}

namespace athenea::world {

class RayTracingScene {
public:
    /// Unsupported where the device has no acceleration structures.
    [[nodiscard]] static Result<RayTracingScene> create(gpu::ShaderLibrary& library);

    /// The bottom levels are rebuilt when the scene's pools were repacked and
    /// refit in place when a mesh was deformed (GpuScene::meshRevision); the
    /// top level is rebuilt when either was, or when an instance's place in
    /// the world changed (GpuScene::placementRevision). Nothing waits for the
    /// device: what traces against it is submitted after it. `refit` false leaves a deformed
    /// mesh's structure as it was -- for a check that the refit matters.
    [[nodiscard]] Result<void> build(const GpuScene& scene, bool refit = true);

    [[nodiscard]] rhi::IAccelerationStructure* topLevel() const noexcept { return topLevel_.get(); }
    /// How many times the top level has been built: bookkeeping, for a check
    /// that a moving camera alone builds nothing.
    [[nodiscard]] uint64_t topBuilds() const noexcept { return topBuilds_; }

private:
    gpu::Device*                                          device_ = nullptr;
    gpu::ComputeKernel                                    descs_;
    uint64_t                                              generation_ = ~uint64_t{0};
    std::vector<uint64_t> meshRevisions_;   ///< per bottom level: the mesh revision it holds
    std::vector<uint32_t> bottomMesh_;      ///< per bottom level: its mesh
    std::vector<rhi::AccelerationStructureBuildInput> bottomInputs_;   ///< per bottom level, for its refit
    gpu::Buffer updateScratch_;   ///< the largest refit scratch among the bottom levels
    std::vector<rhi::ComPtr<rhi::IAccelerationStructure>> bottom_;
    rhi::ComPtr<rhi::IAccelerationStructure>              topLevel_;
    rhi::ComPtr<rhi::IAccelerationStructure>              previousTop_;   ///< kept one build longer
    gpu::Buffer                                           topScratch_;
    std::array<uint64_t, 5>                               topKey_{};
    uint64_t                                              topBuilds_ = 0;
    gpu::Buffer                                           handles_;
    gpu::Buffer                                           instanceDescs_;
};

}   // namespace athenea::world
