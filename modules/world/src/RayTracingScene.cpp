// Copyright (c) 2026 jesus luque.
#include "athenea/world/RayTracingScene.h"

#include <algorithm>
#include <array>
#include <cstring>   // slang-rhi's acceleration-structure-utils.h calls memcpy without it

#include <slang-rhi/acceleration-structure-utils.h>

#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"

namespace athenea::world {
namespace {

Result<gpu::Buffer> deviceBuffer(gpu::Device& device, uint64_t bytes, uint32_t element, const char* label,
                                 rhi::BufferUsage extra = rhi::BufferUsage::None) {
    gpu::BufferDesc desc;
    desc.bytes = std::max<uint64_t>(bytes, element);
    desc.elementBytes = element;
    desc.label = label;
    desc.extraUsage = extra;
    return gpu::Buffer::create(device, desc);
}

Result<rhi::ComPtr<rhi::IAccelerationStructure>> buildStructure(gpu::Device& device,
                                                                const rhi::AccelerationStructureBuildDesc& build,
                                                                rhi::AccelerationStructureKind kind,
                                                                const char* label, uint64_t* updateScratch = nullptr) {
    rhi::AccelerationStructureSizes sizes;
    if (SLANG_FAILED(device.rhi()->getAccelerationStructureSizes(build, &sizes))) {
        return Error::make(ErrorCode::DeviceFailure, "no sizes for acceleration structure '{}'", label);
    }
    if (updateScratch != nullptr) {
        *updateScratch = std::max(*updateScratch, sizes.updateScratchSize);
    }
    auto scratch = deviceBuffer(device, sizes.scratchSize, 1, "scene.as.scratch");
    if (!scratch) return std::move(scratch).error();
    rhi::AccelerationStructureDesc desc;
    desc.kind = kind;
    desc.size = sizes.accelerationStructureSize;
    desc.label = label;
    rhi::ComPtr<rhi::IAccelerationStructure> structure;
    if (SLANG_FAILED(device.rhi()->createAccelerationStructure(desc, structure.writeRef()))) {
        return Error::make(ErrorCode::OutOfMemory, "cannot allocate acceleration structure '{}'", label);
    }
    gpu::CommandBatch batch(device);
    batch.encoder()->buildAccelerationStructure(build, structure, nullptr, rhi::BufferOffsetPair(scratch->rhi(), 0),
                                                0, nullptr);
    batch.markDirty();
    ATHENEA_TRY(batch.submit(true));   // the scratch buffer goes when this returns
    return structure;
}

}   // namespace

Result<RayTracingScene> RayTracingScene::create(gpu::ShaderLibrary& library) {
    // Inline rays or a pipeline: the structure is the same either way, and a
    // device that traces only in a pipeline (CUDA, through OptiX) builds and
    // walks it as any other does.
    const gpu::Caps& caps = library.device().caps();
    if (!caps.accelerationStructure || !(caps.rayQuery || caps.rayTracing)) {
        return Error(ErrorCode::Unsupported, "no hardware acceleration structures on this device");
    }
    auto descs = gpu::ComputeKernel::create(library, "athenea/world/instance_descs", "instanceDescs");
    if (!descs) return std::move(descs).error();
    RayTracingScene rt;
    rt.device_ = &library.device();
    rt.descs_ = std::move(*descs);
    return rt;
}

Result<void> RayTracingScene::build(const GpuScene& scene, bool refit) {
    gpu::Device& device = *device_;
    if (scene.generation() != generation_) {
        bottom_.clear();
        bottomInputs_.clear();
        meshRevisions_.clear();
        uint64_t updateScratch = 0;
        std::vector<uint32_t> handles;
        // One structure a mesh, or one a bucket for a mesh that deforms; the
        // handle table has an entry a bucket either way, a still mesh's all
        // the same.
        const uint32_t buckets = scene.buckets();
        for (uint32_t m = 0; m < scene.meshCount(); ++m) {
            const geom::GpuMesh& mesh = scene.mesh(m);
            const uint32_t copies = scene.meshDeforms(m) ? buckets : 1;
            for (uint32_t b = 0; b < copies; ++b) {
            rhi::AccelerationStructureBuildInput input = {};
            input.type = rhi::AccelerationStructureBuildInputType::Triangles;
            input.triangles.vertexBuffers[0] = rhi::BufferOffsetPair(
                scene.positions().rhi(), (uint64_t{b} * scene.pointsStride() + scene.firstPoint(m)) * 16);
            input.triangles.vertexBufferCount = 1;
            input.triangles.vertexFormat = rhi::Format::RGB32Float;
            input.triangles.vertexCount = mesh.points;
            input.triangles.vertexStride = 16;
            input.triangles.indexBuffer =
                rhi::BufferOffsetPair(scene.indices().rhi(), uint64_t{scene.firstTriangle(m)} * 12);
            input.triangles.indexFormat = rhi::IndexFormat::Uint32;
            input.triangles.indexCount = mesh.triangles * 3;
            input.triangles.flags = rhi::AccelerationStructureGeometryFlags::Opaque;
            rhi::AccelerationStructureBuildDesc build;
            build.inputs = &input;
            build.inputCount = 1;
            // Updatable: a deformed mesh refits this structure in place.
            build.flags = rhi::AccelerationStructureBuildFlags::PreferFastTrace |
                          rhi::AccelerationStructureBuildFlags::AllowUpdate;
            auto made = buildStructure(device, build, rhi::AccelerationStructureKind::BottomLevel, "scene.blas",
                                       &updateScratch);
            if (!made) return std::move(made).error();
            const uint64_t handle = (*made)->getHandle().value;
            for (uint32_t h = 0; h < (copies == 1 ? buckets : 1u); ++h) {
                handles.push_back(static_cast<uint32_t>(handle));
                handles.push_back(static_cast<uint32_t>(handle >> 32));
            }
            bottom_.push_back(std::move(*made));
            bottomInputs_.push_back(input);
            bottomMesh_.push_back(m);
            meshRevisions_.push_back(scene.meshRevision(m));
            }
        }
        auto scratch = deviceBuffer(device, updateScratch, 1, "scene.as.updateScratch");
        if (!scratch) return std::move(scratch).error();
        updateScratch_ = std::move(*scratch);
        auto madeHandles = gpu::Buffer::fromSpan<uint32_t>(device, handles.empty() ? std::vector<uint32_t>{0, 0} : handles,
                                                           "scene.as.handles");
        if (!madeHandles) return std::move(madeHandles).error();
        handles_ = std::move(*madeHandles);
        generation_ = scene.generation();
    } else if (refit) {
        // The pools stand; a mesh deformed in place refits its structure over
        // the same triangles -- one submit each, since they share the scratch.
        for (uint32_t s = 0; s < bottom_.size(); ++s) {
            const uint32_t m = bottomMesh_[s];
            if (scene.meshRevision(m) == meshRevisions_[s]) {
                continue;
            }
            rhi::AccelerationStructureBuildDesc build;
            build.inputs = &bottomInputs_[s];
            build.inputCount = 1;
            build.mode = rhi::AccelerationStructureBuildMode::Update;
            build.flags = rhi::AccelerationStructureBuildFlags::PreferFastTrace |
                          rhi::AccelerationStructureBuildFlags::AllowUpdate;
            gpu::CommandBatch batch(device);
            batch.encoder()->buildAccelerationStructure(build, bottom_[s], bottom_[s],
                                                        rhi::BufferOffsetPair(updateScratch_.rhi(), 0), 0, nullptr);
            batch.markDirty();
            ATHENEA_TRY(batch.submit());   // the next refit's use of the scratch comes after it on the queue
            meshRevisions_[s] = scene.meshRevision(m);
        }
    }

    // THE TOP LEVEL STANDS while what it is built from does: the bottom
    // levels (the pools and their refits) and where the instances stand in
    // the world. A camera that moves changes the records' view and nothing
    // here. It used to be rebuilt every frame, and waited for twice.
    const uint32_t count = scene.tlasCount();
    const std::array<uint64_t, 5> topKey{scene.generation(), scene.positionsRevision(), scene.placementRevision(),
                                         count, scene.tlasFirst()};
    if (topLevel_ != nullptr && topKey == topKey_) {
        return ok();
    }
    topKey_ = topKey;
    const auto type = rhi::getAccelerationStructureInstanceDescType(device.rhi());
    const size_t stride = rhi::getAccelerationStructureInstanceDescSize(type);
    const uint32_t layout = type == rhi::AccelerationStructureInstanceDescType::Metal   ? 2u
                            : type == rhi::AccelerationStructureInstanceDescType::Optix ? 1u
                                                                                        : 0u;
    if (instanceDescs_.bytes() < std::max<uint64_t>(count, 1) * stride) {
        auto made = deviceBuffer(device, std::max<uint64_t>(count, 1) * stride * 3 / 2, 4, "scene.as.instances",
                                 rhi::BufferUsage::AccelerationStructureBuildInput);
        if (!made) return std::move(made).error();
        instanceDescs_ = std::move(*made);
    }
    if (count > 0) {
        gpu::CommandBatch batch(device);
        descs_.dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["instances"].setBinding(scene.instanceRecords().rhi());
            cursor["handles"].setBinding(handles_.rhi());
            cursor["descs"].setBinding(instanceDescs_.rhi());
            cursor["params"]["count"].setData(count);
            cursor["params"]["base"].setData(scene.tlasFirst());
            cursor["params"]["buckets"].setData(scene.buckets());
            cursor["params"]["layout"].setData(layout);
            cursor["params"]["words"].setData(static_cast<uint32_t>(stride / 4));
            // Counter-clockwise is the front, as USD's right-handed meshes
            // (after the triangulation's left-handed reversal) have it -- the
            // APIs' default winding once a ray looks at a triangle -- judged in
            // object space, so mirrored instances keep their front.
            cursor["params"]["flags"].setData(
                static_cast<uint32_t>(rhi::AccelerationStructureInstanceFlags::ForceOpaque));
            cursor["params"]["doubleSided"].setData(
                static_cast<uint32_t>(rhi::AccelerationStructureInstanceFlags::TriangleFacingCullDisable));
        });
        ATHENEA_TRY(batch.submit());   // the build below comes after it on the queue
    }
    // A scene with no instance -- a frame of volumes alone -- still needs a
    // structure for the kernels to bind. OptiX refuses a non-null instance
    // array with a count of zero, and slang-rhi reads a null buffer's
    // address, so there the structure holds one zeroed instance: a null
    // handle under a visibility mask of 0, which no ray meets. Metal builds
    // the empty structure from the buffer.
    const bool placeholder = count == 0 && type == rhi::AccelerationStructureInstanceDescType::Optix;
    if (placeholder) {
        gpu::CommandBatch batch(device);
        batch.encoder()->clearBuffer(instanceDescs_.rhi(), 0, stride);
        batch.markDirty();
        ATHENEA_TRY(batch.submit(true));
    }
    rhi::AccelerationStructureBuildInput input = {};
    input.type = rhi::AccelerationStructureBuildInputType::Instances;
    input.instances.instanceBuffer = rhi::BufferOffsetPair(instanceDescs_.rhi(), 0);
    input.instances.instanceStride = static_cast<uint32_t>(stride);
    input.instances.instanceCount = placeholder ? 1u : count;
    rhi::AccelerationStructureBuildDesc build;
    build.inputs = &input;
    build.inputCount = 1;
    build.flags = rhi::AccelerationStructureBuildFlags::PreferFastBuild;
    // Built without a wait: its scratch is kept here rather than freed when
    // the build returns, and the frame's rays are submitted after it on the
    // one queue. The structure it replaces is kept one build longer, for a
    // frame the device may still be tracing against it.
    rhi::AccelerationStructureSizes sizes;
    if (SLANG_FAILED(device.rhi()->getAccelerationStructureSizes(build, &sizes))) {
        return Error(ErrorCode::DeviceFailure, "no sizes for acceleration structure 'scene.tlas'");
    }
    if (topScratch_.bytes() < std::max<uint64_t>(sizes.scratchSize, 1)) {
        auto made = deviceBuffer(device, sizes.scratchSize * 3 / 2, 1, "scene.tlas.scratch");
        if (!made) return std::move(made).error();
        topScratch_ = std::move(*made);
    }
    rhi::AccelerationStructureDesc desc;
    desc.kind = rhi::AccelerationStructureKind::TopLevel;
    desc.size = sizes.accelerationStructureSize;
    desc.label = "scene.tlas";
    rhi::ComPtr<rhi::IAccelerationStructure> top;
    if (SLANG_FAILED(device.rhi()->createAccelerationStructure(desc, top.writeRef()))) {
        return Error(ErrorCode::OutOfMemory, "cannot allocate acceleration structure 'scene.tlas'");
    }
    gpu::CommandBatch batch(device);
    batch.encoder()->buildAccelerationStructure(build, top, nullptr, rhi::BufferOffsetPair(topScratch_.rhi(), 0), 0,
                                                nullptr);
    batch.markDirty();
    ATHENEA_TRY(batch.submit());
    previousTop_ = std::move(topLevel_);
    topLevel_ = std::move(top);
    ++topBuilds_;
    return ok();
}

}   // namespace athenea::world
