// Copyright (c) 2026 jesus luque.
#include "athenea/render/TileRasterizer.h"
#include "athenea/render/NeuralWall.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <numeric>

#include "athenea/core/Log.h"
#include "athenea/core/Platform.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "FrameParams.h"

namespace athenea::render {
namespace {

constexpr uint32_t kTile = 16;

Result<gpu::Buffer> buffer(gpu::Device& device, uint64_t count, uint32_t element,
                           const char* label) {
    gpu::BufferDesc desc;
    desc.bytes = std::max<uint64_t>(count, 1) * element;
    desc.elementBytes = element;
    desc.label = label;
    return gpu::Buffer::create(device, desc);
}

/// frame.slang's kInstanceRecord: float4 rows an instance's record holds.
constexpr uint32_t kInstanceRecordRows = 13;

/// A golden step through `count` gaussians, coprime with it: its multiples
/// visit every one, and the first n are spread over the whole cloud (the
/// Unreal plugin's instanced stride).
uint32_t goldenStride(uint32_t count) {
    if (count <= 1) {
        return 1;
    }
    uint32_t stride = std::max<uint32_t>(static_cast<uint32_t>(double(count) * 0.6180339887498949), 1u);
    while (std::gcd(stride, count) != 1u) {
        ++stride;
    }
    return stride;
}

uint32_t grow(uint32_t have, uint32_t need) {
    uint64_t size = std::max<uint32_t>(have, 1024);
    while (size < need) {
        size = size * 3 / 2;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(size, 0xFFFFFFFFull));
}

class Stopwatch {
public:
    Stopwatch(gpu::CommandBatch& batch, bool enabled)
        : batch_(batch), enabled_(enabled), start_(Clock::now()) {}
    /// Milliseconds since the last lap, waiting for the GPU first when enabled.
    Result<double> lap() {
        if (!enabled_) {
            return 0.0;
        }
        ATHENEA_TRY(batch_.submit(true));
        const auto now = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - start_).count();
        start_ = now;
        return ms;
    }

private:
    using Clock = std::chrono::steady_clock;
    gpu::CommandBatch& batch_;
    bool               enabled_;
    Clock::time_point  start_;
};

}   // namespace

bool isInstanced(const SplatInstance& instance) noexcept {
    return instance.instanceRows != nullptr && instance.splats != nullptr && instance.splats->count > 0 &&
           !instance.splats->hasVolume() && !instance.catcher && !instance.lightCatcher &&
           instance.neural == nullptr && instance.wall == nullptr;
}

uint32_t splatSlotsOf(const SplatInstance& instance) noexcept {
    if (instance.splats == nullptr) {
        return 0;
    }
    if (!isInstanced(instance)) {
        return instance.splats->count;
    }
    const uint64_t all = uint64_t{instance.splats->count} * instance.instanceCount;
    return static_cast<uint32_t>(std::min<uint64_t>(all, std::max<uint32_t>(instance.instancing.budget, 1u)));
}

Result<void> TileRasterizer::selectInstances(gpu::CommandBatch& batch, const SplatInstance& instance,
                                             const Projection& projection, uint32_t width, uint32_t height,
                                             InstanceScratch& scratch) {
    const scene::GpuSplats& cloud = *instance.splats;
    const uint32_t count = instance.instanceCount;
    if (scratch.capacity < count || !scratch.records.valid()) {
        const uint32_t room = std::max(count, 64u);
        struct Want {
            gpu::Buffer* into;
            uint64_t     count;
            uint32_t     element;
            const char*  label;
        };
        const Want wants[] = {
            {&scratch.places, uint64_t{room} * 3, 16, "splat.instances.places"},
            {&scratch.wanted, room, 4, "splat.instances.wanted"},
            {&scratch.wantedStart, room, 4, "splat.instances.wantedStart"},
            {&scratch.wantedTotal, 1, 4, "splat.instances.wantedTotal"},
            {&scratch.drawn, room, 4, "splat.instances.drawn"},
            {&scratch.drawnStart, room, 4, "splat.instances.drawnStart"},
            {&scratch.drawnTotal, 1, 4, "splat.instances.drawnTotal"},
            {&scratch.records, 1 + uint64_t{room} * kInstanceRecordRows, 16, "splat.instances.records"},
        };
        for (const Want& w : wants) {
            auto made = buffer(*device_, w.count, w.element, w.label);
            if (!made) return std::move(made).error();
            *w.into = *made;
        }
        scratch.capacity = room;
    }
    // The cloud's bounding sphere in its own space: bookkeeping its loader
    // measured, not data.
    const std::array<float, 3>& lo = cloud.bounds.min;
    const std::array<float, 3>& hi = cloud.bounds.max;
    const std::array<float, 4> centre{0.5F * (lo[0] + hi[0]), 0.5F * (lo[1] + hi[1]), 0.5F * (lo[2] + hi[2]), 0.0F};
    const float radius = 0.5F * std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                          (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const SplatInstancing& look = instance.instancing;
    const std::array<float, 12> prototype = instance.objectToWorld.rows3x4();
    const std::array<float, 12> view = projection.worldToView.rows3x4();
    const auto bind = [&](rhi::ShaderCursor cursor) {
        rhi::ShaderCursor p = cursor["params"];
        p["count"].setData(count);
        p["splats"].setData(cloud.count);
        p["least"].setData(std::min(std::max(look.least, 1u), cloud.count));
        p["budget"].setData(splatSlotsOf(instance));
        p["splatsPerPixel"].setData(look.splatsPerPixel);
        p["maxWiden"].setData(std::max(look.maxWiden, 1.0F));
        p["widenPower"].setData(std::clamp(look.widenPower, 0.0F, 1.0F));
        p["time"].setData(look.time);
        p["dataFloats"].setData(instance.instanceData != nullptr ? std::min(instance.instanceDataFloats, 16u) : 0u);
        p["orthographic"].setData(uint32_t{projection.orthographic ? 1u : 0u});
        p["focalX"].setData(static_cast<float>(projection.focalX));
        p["focalY"].setData(static_cast<float>(projection.focalY));
        p["centreX"].setData(static_cast<float>(projection.centreX));
        p["centreY"].setData(static_cast<float>(projection.centreY));
        p["width"].setData(static_cast<float>(width));
        p["height"].setData(static_cast<float>(height));
        p["nearZ"].setData(static_cast<float>(projection.nearZ));
        p["farZ"].setData(static_cast<float>(projection.farZ));
        p["radius"].setData(radius);
        p["centre"].setData(centre);
        static const char* kPrototype[3] = {"prototype0", "prototype1", "prototype2"};
        static const char* kView[3] = {"view0", "view1", "view2"};
        for (size_t r = 0; r < 3; ++r) {
            const std::array<float, 4> a{prototype[r * 4], prototype[r * 4 + 1], prototype[r * 4 + 2], prototype[r * 4 + 3]};
            const std::array<float, 4> b{view[r * 4], view[r * 4 + 1], view[r * 4 + 2], view[r * 4 + 3]};
            p[kPrototype[r]].setData(a);
            p[kView[r]].setData(b);
        }
        const std::array<float, 4> eye{static_cast<float>(projection.eyeWorld.x), static_cast<float>(projection.eyeWorld.y),
                                       static_cast<float>(projection.eyeWorld.z), 0.0F};
        p["eyeWorld"].setData(eye);
        cursor["instanceRows"].setBinding(instance.instanceRows->rhi());
        cursor["instanceData"].setBinding(instance.instanceData != nullptr ? instance.instanceData->rhi()
                                                                          : emptyInstanceData_.rhi());
        cursor["places"].setBinding(scratch.places.rhi());
        cursor["wanted"].setBinding(scratch.wanted.rhi());
        cursor["wantedStart"].setBinding(scratch.wantedStart.rhi());
        cursor["wantedTotal"].setBinding(scratch.wantedTotal.rhi());
        cursor["drawn"].setBinding(scratch.drawn.rhi());
        cursor["drawnStart"].setBinding(scratch.drawnStart.rhi());
        cursor["drawnTotal"].setBinding(scratch.drawnTotal.rhi());
        cursor["records"].setBinding(scratch.records.rhi());
    };
    instancesWant_.dispatch(batch, {count, 1, 1}, bind);
    ATHENEA_TRY(prefix_.apply(batch, scratch.wanted, scratch.wantedStart, scratch.wantedTotal, count));
    instancesShare_.dispatch(batch, {count, 1, 1}, bind);
    ATHENEA_TRY(prefix_.apply(batch, scratch.drawn, scratch.drawnStart, scratch.drawnTotal, count));
    instancesRecord_.dispatch(batch, {count, 1, 1}, bind);
    return {};
}

Result<TileRasterizer> TileRasterizer::create(gpu::ShaderLibrary& library) {
    TileRasterizer r;
    r.device_ = &library.device();
    r.library_ = &library;
    auto prefix = gpu::PrefixSum::create(library);
    if (!prefix) return std::move(prefix).error();
    r.prefix_ = std::move(*prefix);
    auto sort = gpu::RadixSort::create(library);
    if (!sort) return std::move(sort).error();
    r.sort_ = std::move(*sort);
    const auto make = [&](gpu::ComputeKernel& into, const char* module, const char* entry) -> Result<void> {
        auto kernel = gpu::ComputeKernel::create(library, module, entry);
        if (!kernel) return std::move(kernel).error();
        into = std::move(*kernel);
        return ok();
    };
    ATHENEA_TRY(make(r.project_, "athenea/splat/splat_project", "splatProject"));
    ATHENEA_TRY(make(r.projectPlain_, "athenea/splat/splat_project", "splatProjectPlain"));
    ATHENEA_TRY(make(r.projectFirst_, "athenea/splat/splat_project", "splatProjectFirst"));
    ATHENEA_TRY(make(r.projectCatcher_, "athenea/splat/splat_project", "splatProjectCatcher"));
    ATHENEA_TRY(make(r.projectLightCatcher_, "athenea/splat/splat_project", "splatProjectLightCatcher"));
    ATHENEA_TRY(make(r.projectVolume_, "athenea/splat/splat_volume", "splatProjectVolume"));
    ATHENEA_TRY(make(r.viewless_, "athenea/splat/splat_project", "splatTransferViewless"));
    ATHENEA_TRY(make(r.catcherViewless_, "athenea/splat/splat_project", "splatCatcherViewless"));
    ATHENEA_TRY(make(r.compact_, "athenea/splat/splat_compact", "splatCompact"));
    ATHENEA_TRY(make(r.touchedSum_, "athenea/splat/splat_touched_total", "splatTouchedTotal"));
    ATHENEA_TRY(make(r.pointsProject_, "athenea/splat/points_project", "pointsProject"));
    auto placeholderColour = buffer(*r.device_, 1, 16, "blend.noUnderColour");
    if (!placeholderColour) return std::move(placeholderColour).error();
    auto placeholderDepth = buffer(*r.device_, 1, 4, "blend.noUnderDepth");
    if (!placeholderDepth) return std::move(placeholderDepth).error();
    r.placeholderColour_ = *placeholderColour;
    r.placeholderDepth_ = *placeholderDepth;
    auto placeholderOut = buffer(*r.device_, 1, 16, "blend.noOutput");
    if (!placeholderOut) return std::move(placeholderOut).error();
    r.placeholderOut_ = *placeholderOut;
    auto placeholderCrypto = buffer(*r.device_, 1, 4, "blend.noCrypto");
    if (!placeholderCrypto) return std::move(placeholderCrypto).error();
    r.placeholderCrypto_ = *placeholderCrypto;
    // One record of nothing, for frames that relight nothing: a name the
    // shader declares must be bound whether it is read or not.
    auto emptyLights = buffer(*r.device_, 1, 96, "splat.lights.empty");
    if (!emptyLights) return std::move(emptyLights).error();
    r.emptyLights_ = *emptyLights;
    auto emptyShadow = buffer(*r.device_, 1, 4, "splat.shadow.empty");
    if (!emptyShadow) return std::move(emptyShadow).error();
    r.emptyShadow_ = *emptyShadow;
    auto emptyEnvWords = buffer(*r.device_, 4, 4, "splat.env.empty");
    if (!emptyEnvWords) return std::move(emptyEnvWords).error();
    r.emptyEnvWords_ = *emptyEnvWords;
    auto emptyEnvSh = buffer(*r.device_, 1, 16, "splat.env.sh.empty");
    if (!emptyEnvSh) return std::move(emptyEnvSh).error();
    r.emptyEnvSh_ = *emptyEnvSh;
    const auto emptyTexture = [&](gpu::Texture& texture, rhi::ComPtr<rhi::ITextureView>& view, rhi::Format format,
                                  const char* label) -> Result<void> {
        gpu::TextureDesc desc;
        desc.format = format;
        desc.usage = rhi::TextureUsage::ShaderResource;
        desc.label = label;
        auto made = gpu::Texture::create(*r.device_, desc);
        if (!made) return std::move(made).error();
        texture = std::move(*made);
        auto v = texture.view(0);
        if (!v) return std::move(v).error();
        view = std::move(*v);
        return ok();
    };
    ATHENEA_TRY(emptyTexture(r.emptyMeshRects_, r.emptyMeshRectsView_, rhi::Format::RGBA32Float, "splat.meshRects.empty"));
    ATHENEA_TRY(emptyTexture(r.emptyMeshCells_, r.emptyMeshCellsView_, rhi::Format::RG32Uint, "splat.meshCells.empty"));
    // Never aliased onto another of the cloud's buffers: a stale flag would
    // read a splat's rotation as a displacement, and the picture would be
    // spectacular and hard to read.
    auto emptyMotion = buffer(*r.device_, 2, 4, "splat.motion.empty");
    if (!emptyMotion) return std::move(emptyMotion).error();
    r.emptyMotion_ = *emptyMotion;
    // What splat_project's flatten entries read and write, bound to every
    // projection, which reads none of it.
    auto emptyFlat = buffer(*r.device_, 1, 4, "splat.flatten.empty");
    if (!emptyFlat) return std::move(emptyFlat).error();
    r.emptyFlat_ = *emptyFlat;
    // The records are written: D3D12 will not bind one buffer as both a
    // read view and a write view in a dispatch, so they take their own.
    auto emptyFlatOut = buffer(*r.device_, 1, 4, "splat.flatten.noRecords");
    if (!emptyFlatOut) return std::move(emptyFlatOut).error();
    r.emptyFlatOut_ = *emptyFlatOut;
    // A relit splat's shadow ray is traced inline, which not every device can.
    r.shadowsSupported_ = r.device_->caps().rayQuery && r.device_->caps().accelerationStructure;
    if (r.shadowsSupported_) {
        ATHENEA_TRY(make(r.splatShadow_, "athenea/splat/splat_shadow", "splatShadowFactors"));
    }
    ATHENEA_TRY(make(r.skyTurn_, "athenea/splat/sky_turn", "skyTurn"));
    ATHENEA_TRY(make(r.instancesWant_, "athenea/splat/splat_instances", "instancesWant"));
    ATHENEA_TRY(make(r.instancesShare_, "athenea/splat/splat_instances", "instancesShare"));
    ATHENEA_TRY(make(r.instancesRecord_, "athenea/splat/splat_instances", "instancesRecord"));
    {
        // Bound where a cloud is drawn once, or its instances carry no data:
        // a name a shader declares must be bound whether it is read or not.
        auto none = buffer(*r.device_, 1, 16, "splat.instances.none");
        if (!none) return std::move(none).error();
        r.emptyInstanceRecords_ = *none;
        auto noData = buffer(*r.device_, 1, 4, "splat.instances.noData");
        if (!noData) return std::move(noData).error();
        r.emptyInstanceData_ = *noData;
    }
    ATHENEA_TRY(make(r.gather_, "athenea/splat/splat_gather_counts", "splatGatherCounts"));
    ATHENEA_TRY(make(r.emit_, "athenea/splat/splat_emit", "splatEmit"));
    ATHENEA_TRY(make(r.clear_, "athenea/splat/splat_tiles_clear", "splatTilesClear"));
    ATHENEA_TRY(make(r.ranges_, "athenea/splat/splat_ranges", "splatRanges"));
    ATHENEA_TRY(make(r.blend_, "athenea/splat/splat_blend", "splatBlend"));
    ATHENEA_TRY(make(r.blendComposite_, "athenea/splat/splat_blend", "splatBlendComposite"));
    ATHENEA_TRY(make(r.blendCrypto_, "athenea/splat/splat_blend", "splatBlendCrypto"));
    ATHENEA_TRY(make(r.blendCompositeCrypto_, "athenea/splat/splat_blend", "splatBlendCompositeCrypto"));
    ATHENEA_TRY(make(r.blendTrace_, "athenea/splat/splat_blend", "splatBlendTrace"));
    ATHENEA_TRY(make(r.neuralShade_, "athenea/neural/neural_shade", "neuralShade"));
    ATHENEA_TRY(make(r.neuralMatt_, "athenea/neural/neural_shade", "neuralMatt"));
    ATHENEA_TRY(make(r.neuralMattDone_, "athenea/neural/neural_shade", "neuralMattDone"));
    ATHENEA_TRY(make(r.blendFeatures8_, "athenea/splat/splat_blend", "splatBlendFeatures8"));
    ATHENEA_TRY(make(r.blendFeatures16_, "athenea/splat/splat_blend", "splatBlendFeatures16"));
    ATHENEA_TRY(make(r.blendFeatures32_, "athenea/splat/splat_blend", "splatBlendFeatures32"));
    ATHENEA_TRY(make(r.blendMatte_, "athenea/splat/splat_blend", "splatBlendMatte"));
    ATHENEA_TRY(make(r.blendMatteComposite_, "athenea/splat/splat_blend", "splatBlendMatteComposite"));
    ATHENEA_TRY(make(r.pixelFeatures_, "athenea/neural/neural_pixel", "neuralPixelFeatures"));
    ATHENEA_TRY(make(r.pixelDecode_, "athenea/neural/neural_pixel", "neuralPixelDecode"));
    ATHENEA_TRY(make(r.blendTraceCrypto_, "athenea/splat/splat_blend", "splatBlendTraceCrypto"));
    ATHENEA_TRY(make(r.blendTraceComposite_, "athenea/splat/splat_blend", "splatBlendTraceComposite"));
    ATHENEA_TRY(make(r.blendTraceCompositeCrypto_, "athenea/splat/splat_blend", "splatBlendTraceCompositeCrypto"));
    r.quadsAsked_ = !platform::env("ATHENEA_SPLAT_QUADS").empty();
    return r;
}

void TileRasterizer::releaseScratch() {
    tight_ = true;
    splatCapacity_ = 0;
    pairCapacity_ = 0;
    tileCapacity_ = 0;
    for (gpu::Buffer* held : {&proj_, &cryptoIds_, &tileRects_, &tilesTouched_, &visible_, &depthKeys_,
                              &visibleOffsets_, &visibleTotal_, &touchedOffsets_, &touchedTotal_, &sortedCounts_,
                              &offsets_, &totalPairs_, &ranges_buffer_, &shadowFactors_}) {
        *held = gpu::Buffer();
    }
    rangesEmpty_ = 0;
    depthSort_ = gpu::SortBuffers();
    tileSort_ = gpu::SortBuffers();
}

Result<void> TileRasterizer::reserveSplats(uint32_t count) {
    if (count <= splatCapacity_) {
        return ok();
    }
    const uint32_t n = tight_ ? count : grow(splatCapacity_, count);
    const auto assign = [&](gpu::Buffer& into, uint64_t elements, uint32_t bytes,
                            const char* label) -> Result<void> {
        auto made = buffer(*device_, elements, bytes, label);
        if (!made) return std::move(made).error();
        into = *made;
        return ok();
    };
    ATHENEA_TRY(assign(proj_, n, 64, "splat.proj"));   // ProjRecord: screen, conic, colour, surfel
    // The slopes, then a sharp record's polish from slot n on (polishPlane).
    ATHENEA_TRY(assign(slopes_, uint64_t{n} * 2, 16, "splat.slopes"));
    ATHENEA_TRY(assign(cryptoIds_, n, 4, "splat.cryptoIds"));
    ATHENEA_TRY(assign(tileRects_, uint64_t{n} * 4, 4, "splat.tileRects"));
    ATHENEA_TRY(assign(tilesTouched_, n, 4, "splat.tilesTouched"));
    ATHENEA_TRY(assign(visible_, n, 4, "splat.visible"));
    ATHENEA_TRY(assign(depthKeys_, n, 4, "splat.depthKeysAll"));
    ATHENEA_TRY(assign(visibleOffsets_, n, 4, "splat.visibleOffsets"));
    ATHENEA_TRY(assign(visibleTotal_, 1, 4, "splat.visibleTotal"));
    ATHENEA_TRY(assign(touchedOffsets_, n, 4, "splat.touchedOffsets"));
    ATHENEA_TRY(assign(touchedTotal_, 1, 4, "splat.touchedTotal"));
    ATHENEA_TRY(assign(depthSort_.keysLo, n, 4, "splat.depthKeys"));
    ATHENEA_TRY(assign(depthSort_.values, n, 4, "splat.order"));
    ATHENEA_TRY(assign(depthSort_.scratchKeysLo, n, 4, "splat.depthKeys2"));
    ATHENEA_TRY(assign(depthSort_.scratchValues, n, 4, "splat.order2"));
    ATHENEA_TRY(assign(sortedCounts_, n, 4, "splat.sortedCounts"));
    ATHENEA_TRY(assign(offsets_, n, 4, "splat.offsets"));
    ATHENEA_TRY(assign(totalPairs_, 1, 4, "splat.totalPairs"));
    splatCapacity_ = n;
    return ok();
}

Result<void> TileRasterizer::reservePairs(uint32_t count) {
    if (count <= pairCapacity_) {
        return ok();
    }
    const uint32_t n = tight_ ? count : grow(pairCapacity_, count);
    auto keys = buffer(*device_, n, 4, "pair.tiles");
    if (!keys) return std::move(keys).error();
    auto values = buffer(*device_, n, 4, "pair.splats");
    if (!values) return std::move(values).error();
    auto keys2 = buffer(*device_, n, 4, "pair.tiles2");
    if (!keys2) return std::move(keys2).error();
    auto values2 = buffer(*device_, n, 4, "pair.splats2");
    if (!values2) return std::move(values2).error();
    tileSort_.keysLo = *keys;
    tileSort_.values = *values;
    tileSort_.scratchKeysLo = *keys2;
    tileSort_.scratchValues = *values2;
    pairCapacity_ = n;
    return ok();
}

Result<void> TileRasterizer::reserveTargets(RenderTargets& targets, uint32_t width,
                                            uint32_t height, uint32_t tiles, bool crypto, bool trace) {
    if (tiles > tileCapacity_) {
        auto made = buffer(*device_, uint64_t{tiles} * 2, 4, "tile.ranges");
        if (!made) return std::move(made).error();
        ranges_buffer_ = *made;
        tileCapacity_ = tiles;
        rangesEmpty_ = 0;
    }
    if (targets.width != width || targets.height != height || !targets.colour.valid()) {
        auto colour = buffer(*device_, uint64_t{width} * height, 16, "target.colour");
        if (!colour) return std::move(colour).error();
        auto depth = buffer(*device_, uint64_t{width} * height, 4, "target.depth");
        if (!depth) return std::move(depth).error();
        targets.colour = *colour;
        targets.depth = *depth;
        targets.width = width;
        targets.height = height;
        targets.crypto = {};
        targets.trace = {};
    }
    // Three float4 a pixel, allocated only where a frame asks for a matte:
    // it is a quarter again of the frame's memory, and most frames want none.
    if (crypto && !targets.crypto.valid()) {
        auto made = buffer(*device_, uint64_t{width} * height * 3, 16, "target.crypto");
        if (!made) return std::move(made).error();
        targets.crypto = *made;
    }
    // The trace is eleven words a pixel, nearly three times the colour: kept
    // only by the frame that asks what its pixels are made of.
    if (trace && !targets.trace.valid()) {
        auto made = buffer(*device_, uint64_t{width} * height * kTraceWords, 4, "target.trace");
        if (!made) return std::move(made).error();
        targets.trace = *made;
    }
    return ok();
}

Result<FrameStats> TileRasterizer::render(const Camera& camera,
                                          std::span<const SplatInstance> instances,
                                          const RenderSettings& settings, RenderTargets& targets,
                                          std::span<const PointInstance> points,
                                          const RenderTargets* under, const SplatLights* lights) {
    return render(projectionFor(camera, settings.width, settings.height), instances, settings,
                  targets, points, under, lights);
}

Result<FrameStats> TileRasterizer::render(const Projection& projection,
                                          std::span<const SplatInstance> instances,
                                          const RenderSettings& settings, RenderTargets& targets,
                                          std::span<const PointInstance> points,
                                          const RenderTargets* under, const SplatLights* lights) {
    const auto frameStart = std::chrono::steady_clock::now();
    if (settings.width == 0 || settings.height == 0) {
        return Error(ErrorCode::InvalidArgument, "a frame needs a size");
    }
    // `flatten --facing`: what the facing point sees, drawn first -- six
    // whole frames of their own, finished before this one keeps anything.
    if (settings.flatten != nullptr && settings.flatten->settings.facingCull) {
        ATHENEA_TRY(facingCube(instances, settings));
    }
    FrameCommon common{settings.width, settings.height, (settings.width + kTile - 1) / kTile,
                       (settings.height + kTile - 1) / kTile, &projection, &settings};
    const uint32_t tiles = common.tilesX * common.tilesY;

    uint64_t total = 0;
    for (const SplatInstance& instance : instances) {
        total += splatSlotsOf(instance);
    }
    for (const PointInstance& instance : points) {
        if (instance.points != nullptr) {
            total += instance.points->count;
        }
    }
    if (under != nullptr && (under->width != settings.width || under->height != settings.height)) {
        return Error(ErrorCode::InvalidArgument, "the under-layer is not the frame's size");
    }
    if (total > 0xFFFFFFFFull) {
        return Error(ErrorCode::Unsupported, "more than 2^32 splats in one frame");
    }
    const uint32_t splatCount = static_cast<uint32_t>(total);
    ATHENEA_TRY(reserveSplats(std::max(splatCount, 1u)));
    ATHENEA_TRY(reserveTargets(targets, settings.width, settings.height, tiles, settings.cryptomatte, settings.trace));

    FrameStats stats;
    stats.splats = splatCount;

    // A STILL FRAME (`RenderSettings::still`): the camera, the clouds and where they stand are the last
    // frame's, and only what their gaussians' colours are has changed -- a wall showing another picture,
    // a light turned. Everything before the blend that is not a colour is then the last frame's too: what
    // is in view, its order, the tiles' lists. Checked here as far as a number can: the projection, the
    // size, each cloud and its place. Only clouds drawn by their latents, whose colours a kernel of their
    // own writes whole each frame, with nothing under them.
    // And only a frame that waits for its counts: one left in flight (`waitForCounts` off) has none of
    // its own to keep for the next.
    bool stillAble = settings.still && settings.waitForCounts && points.empty() && under == nullptr &&
                     settings.flatten == nullptr && settings.neuralFeatures == 0 && splatCount > 0 &&
                     (lights == nullptr || lights->visibilityFactors != nullptr);
    uint64_t stillKey = 0xCBF29CE484222325ull;
    {
        const auto mix = [&](uint64_t v) { stillKey = (stillKey ^ v) * 0x100000001B3ull; };
        const auto real = [&](double v) {
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            mix(bits);
        };
        for (const double v : projection.worldToView.m) real(v);
        real(projection.focalX);
        real(projection.focalY);
        real(projection.centreX);
        real(projection.centreY);
        real(projection.nearZ);
        real(projection.farZ);
        mix(projection.orthographic ? 1u : 0u);
        mix((uint64_t{settings.width} << 32) | settings.height);
        for (const SplatInstance& instance : instances) {
            const scene::GpuSplats* cloud = instance.splats;
            if (cloud == nullptr || cloud->count == 0) {
                continue;
            }
            stillAble = stillAble && !isInstanced(instance) && instance.neural != nullptr &&
                        instance.neural->count == cloud->count &&
                        !cloud->hasVolume() && !instance.relight && !instance.catcher;
            mix(reinterpret_cast<uintptr_t>(cloud));
            mix((uint64_t{cloud->revision} << 32) | cloud->count);
            for (const double v : instance.objectToWorld.m) real(v);
        }
    }
    const bool still = stillAble && stillValid_ && stillKey == stillKey_;
    stillValid_ = false;   // until this frame is drawn to its end

    // --- batch 1: project; how many are visible and how many pairs --------
    //
    // Both counts come from prefix sums over what the projection wrote, so one
    // readback answers both, and everything after it is sized exactly.
    gpu::CommandBatch batch(*device_);
    // A relit cloud's shadows, measured before anything is projected: one ray
    // a splat a light (splat_shadow.slang), read by the projection as a
    // factor. Its own kernel, since an inline ray is a feature a device may
    // not have and the projection must stay available everywhere.
    // Factors measured before the frame stand in for the shadow ray: a baked
    // visibility answers the same question without a trace, and answers it
    // on a device that cannot trace inline at all.
    const bool measured = lights != nullptr && lights->any() && lights->visibilityFactors != nullptr &&
                          lights->visibilityLights > 0;
    const bool splatShadows = !measured && lights != nullptr && lights->any() && lights->shadows() && shadowsSupported_ &&
                              std::any_of(instances.begin(), instances.end(), [](const SplatInstance& i) {
                                  return i.relight || (i.neural != nullptr && i.neural->lit && i.neural->shadowed);
                              });
    const uint32_t shadowLights = splatShadows ? std::min(lights->count, uint32_t{8}) : 0u;
    shadowFactorLights_ = shadowLights;
    if (splatShadows) {
        uint64_t wanted = 0;
        for (const SplatInstance& instance : instances) {
            wanted += splatSlotsOf(instance);
        }
        wanted *= shadowLights;
        if (!shadowFactors_.valid() || shadowFactors_.bytes() < wanted * sizeof(float)) {
            auto made = buffer(*device_, std::max<uint64_t>(wanted, 1), 4, "splat.shadowFactors");
            if (!made) return std::move(made).error();
            shadowFactors_ = *made;
        }
        uint32_t at = 0;
        for (const SplatInstance& instance : instances) {
            const scene::GpuSplats* cloud = instance.splats;
            if (cloud == nullptr || cloud->count == 0) {
                continue;
            }
            // An instanced cloud casts no shadow ray of its own (its pairs are
            // not its gaussians): its slots are passed over.
            if (!isInstanced(instance) &&
                (instance.relight || (instance.neural != nullptr && instance.neural->lit && instance.neural->shadowed))) {
                const std::array<float, 12> rows = instance.objectToWorld.rows3x4();
                splatShadow_.dispatch(batch, {cloud->count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                    cursor["positions"].setBinding(cloud->positions.rhi());
                    cursor["shape"].setBinding(cloud->shape.rhi());
                    cursor["lights"].setBinding(lights->records->rhi());
                    cursor["shadowFrames"].setBinding(lights->shadowFrames->rhi());
                    cursor["shadowColours"].setBinding(lights->shadowColours->rhi());
                    cursor["shadowInstanceData"].setBinding(lights->shadowInstanceData->rhi());
                    cursor["shadowInstanceIndices"].setBinding(lights->shadowInstanceIndices->rhi());
                    cursor["factors"].setBinding(shadowFactors_.rhi());
                    cursor["scene"].setBinding(lights->shadowTlas);
                    rhi::ShaderCursor p = cursor["params"];
                    p["count"].setData(cloud->count);
                    p["base"].setData(at);
                    p["lights"].setData(shadowLights);
                    p["offset"].setData(lights->shadowOffset);
                    p["cut"].setData(lights->shadowCut);
                    p["categoriesLo"].setData(static_cast<uint32_t>(instance.categories & 0xFFFFFFFFu));
                    p["categoriesHi"].setData(static_cast<uint32_t>(instance.categories >> 32));
                    static const char* kRow[12] = {"w00", "w01", "w02", "w03", "w10", "w11",
                                                   "w12", "w13", "w20", "w21", "w22", "w23"};
                    for (int k = 0; k < 12; ++k) {
                        p[kRow[k]].setData(rows[static_cast<size_t>(k)]);
                    }
                });
            }
            at += splatSlotsOf(instance);
        }
    }
    // A flatten's kernels, made the first time one is asked for (each holds
    // the whole relit shading, and a frame that never flattens should not
    // wait for them), and what was queued above done before its slices.
    const auto flattenStart = std::chrono::steady_clock::now();
    if (settings.flatten != nullptr) {
        if (settings.flatten->basis == nullptr || settings.flatten->floor == nullptr) {
            return Error(ErrorCode::InvalidArgument, "flatten: the fit's matrix was not prepared (FlattenFit)");
        }
        if (!flattenMade_) {
            auto made = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_project", "splatFlatten");
            if (!made) return std::move(made).error();
            auto catcher = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_project", "splatFlattenCatcher");
            if (!catcher) return std::move(catcher).error();
            flatten_ = std::move(*made);
            flattenCatcher_ = std::move(*catcher);
            flattenMade_ = true;
        }
        ATHENEA_TRY(batch.submit(true));
    }
    // Decoded once a pixel (RenderSettings::neuralFeatures): the words a slot and a pixel carry, and
    // the buffers that hold them.
    const uint32_t featureWords = settings.neuralFeatures == 8 || settings.neuralFeatures == 16 ||
                                          settings.neuralFeatures == 32
                                      ? settings.neuralFeatures / 2
                                      : 0u;
    if (featureWords != 0) {
        const uint64_t slotBytes = uint64_t{splatCapacity_} * featureWords * 4;
        if (!slotFeatures_.valid() || slotFeatures_.bytes() < slotBytes) {
            auto made = buffer(*device_, uint64_t{splatCapacity_} * featureWords, 4, "splat.features");
            if (!made) return std::move(made).error();
            slotFeatures_ = *made;
        }
        const uint64_t pixelBytes = uint64_t{settings.width} * settings.height * featureWords * 4;
        if (!targets.features.valid() || targets.features.bytes() != pixelBytes) {
            auto made = buffer(*device_, uint64_t{settings.width} * settings.height * featureWords, 4, "target.features");
            if (!made) return std::move(made).error();
            targets.features = *made;
        }
        if (!targets.decoded.valid() || targets.decoded.bytes() != uint64_t{settings.width} * settings.height * 16) {
            auto made = buffer(*device_, uint64_t{settings.width} * settings.height, 16, "target.decoded");
            if (!made) return std::move(made).error();
            targets.decoded = *made;
        }
        if (!pixelWeights_.valid()) {
            // (16 + 32) x 32 + 32 x 32 + 3 x 32, zeroed: a network that has learnt nothing.
            const std::vector<float> zeros(48 * 32 + 32 * 32 + 3 * 32, 0.0F);
            gpu::BufferDesc desc;
            desc.bytes = zeros.size() * sizeof(float);
            desc.elementBytes = sizeof(float);
            desc.label = "neural.pixelWeights";
            auto made = gpu::Buffer::create(*device_, desc, zeros.data());
            if (!made) return std::move(made).error();
            pixelWeights_ = *made;
        }
    }
    Stopwatch watch(batch, settings.timeStages);
    ++frameOfCaches_;
    uint32_t base = 0;
    size_t turnedSkies = 0;
    size_t instancedClouds = 0;
    stats.slotBases.reserve(instances.size());
    for (const SplatInstance& instance : instances) {
        stats.slotBases.push_back(base);
        const scene::GpuSplats* cloud = instance.splats;
        if (cloud == nullptr || cloud->count == 0) {
            continue;
        }
        // A MEDIUM (splat_volume.slang): its own projection, the exact
        // optical depth of each pixel's ray through each gaussian; nothing of
        // a surface's shading. A flatten has nothing to fit of it.
        if (cloud->hasVolume()) {
            if (settings.flatten != nullptr) {
                base += cloud->count;
                continue;
            }
            if (projection.orthographic && !volumeOrthoSaid_) {
                volumeOrthoSaid_ = true;
                log::warn("splats: a medium's gaussians are drawn through a pinhole only; an orthographic camera "
                          "leaves {} out",
                          cloud->source);
            }
            const Mat4 objectToView = projection.worldToView * instance.objectToWorld;
            const Vec3 eyeObject = aofx::xform::inverseAffine(instance.objectToWorld).point(projection.eyeWorld);
            const SplatVolume& look = instance.volume;
            // A medium is not skinned: splat_volume reads no restShape, and a
            // name the kernel does not declare is no cursor to bind.
            projectVolume_.dispatch(batch, {cloud->count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["positions"].setBinding(cloud->positions.rhi());
                cursor["shape"].setBinding(cloud->shape.rhi());
                cursor["volume"].setBinding(cloud->volume.rhi());
                cursor["volumeRadiance"].setBinding(look.radiance != nullptr ? look.radiance->rhi()
                                                                             : cloud->volume.rhi());
                cursor["proj"].setBinding(proj_.rhi());
                cursor["slopes"].setBinding(slopes_.rhi());
                cursor["cryptoIds"].setBinding(cryptoIds_.rhi());
                cursor["visible"].setBinding(visible_.rhi());
                cursor["tileRects"].setBinding(tileRects_.rhi());
                cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
                cursor["depthKeys"].setBinding(depthKeys_.rhi());
                setFrame(cursor, common);
                cursor["params"]["cryptoMode"].setData(uint32_t{settings.cryptomatte ? 2u : 0u});
                setObject(cursor, objectToView, eyeObject);
                cursor["params"]["count"].setData(cloud->count);
                cursor["params"]["base"].setData(base);
                rhi::ShaderCursor v = cursor["volumeParams"];
                v["densityScale"].setData(look.densityScale);
                v["hasRadiance"].setData(uint32_t{look.radiance != nullptr ? 1u : 0u});
                v["albedo"].setData(look.albedo.data(), sizeof(float) * 3);
                v["emission"].setData(look.emission.data(), sizeof(float) * 3);
            });
            base += cloud->count;
            continue;
        }
        // ONE CLOUD DRAWN MANY TIMES: what each instance draws, chosen on the
        // device (splat_instances.slang), and then one projection over the
        // pairs. Not while flattening, which fits a cloud, not its copies.
        const bool instanced = isInstanced(instance) && settings.flatten == nullptr;
        const uint32_t slots = splatSlotsOf(instance);
        InstanceScratch* scratch = nullptr;
        if (instanced) {
            if (instanceScratch_.size() <= instancedClouds) {
                instanceScratch_.resize(instancedClouds + 1);
            }
            scratch = &instanceScratch_[instancedClouds++];
            ATHENEA_TRY(selectInstances(batch, instance, projection, settings.width, settings.height, *scratch));
        } else if (isInstanced(instance)) {
            base += slots;
            continue;
        }
        // A TRANSFER THE STAGE TURNED reads the sky in the cloud's own frame
        // (splat/sky_turn.slang): its rotation is its rows' linear part with
        // the columns made unit, and where that is not the identity the
        // frame's domes are turned into it here, once an instance. A zonal
        // transfer's lobes are put in the world by the shader itself.
        const gpu::Buffer* skyFor = nullptr;
        uint32_t skyCloud = 0;
        if (instance.relight && lights != nullptr && lights->any() && lights->environment() &&
            cloud->hasTransfer() && !cloud->isZonal()) {
            const std::array<float, 12> rows = instance.objectToWorld.rows3x4();
            std::array<std::array<float, 3>, 3> axes{};   // the cloud's x, y and z in the world
            for (int c = 0; c < 3; ++c) {
                const float x = rows[static_cast<size_t>(c)];
                const float y = rows[static_cast<size_t>(4 + c)];
                const float z = rows[static_cast<size_t>(8 + c)];
                const float length = std::sqrt(x * x + y * y + z * z);
                axes[static_cast<size_t>(c)] = length > 0.0F ? std::array<float, 3>{x / length, y / length, z / length}
                                                             : std::array<float, 3>{0.0F, 0.0F, 0.0F};
            }
            // Bookkeeping, not data: whether the instance is turned at all.
            const float off = std::abs(axes[0][0] - 1.0F) + std::abs(axes[1][1] - 1.0F) + std::abs(axes[2][2] - 1.0F);
            if (off > 1.0e-6F) {
                const uint32_t domes = static_cast<uint32_t>(lights->envSh->bytes() / (16 * 16));
                if (turnedSkies_.size() <= turnedSkies) {
                    turnedSkies_.resize(turnedSkies + 1);
                }
                gpu::Buffer& turned = turnedSkies_[turnedSkies++];
                if (!turned.valid() || turned.bytes() < uint64_t{domes} * 16 * 2 * 16) {
                    auto made = buffer(*device_, uint64_t{domes} * 16 * 2, 16, "splat.turnedSky");
                    if (!made) return std::move(made).error();
                    turned = *made;
                }
                skyTurn_.dispatch(batch, {domes * 16 * 2, 1, 1}, [&](rhi::ShaderCursor cursor) {
                    cursor["sky"].setBinding(lights->envSh->rhi());
                    cursor["turned"].setBinding(turned.rhi());
                    rhi::ShaderCursor p = cursor["params"];
                    p["domes"].setData(domes);
                    static const char* kRotation[3] = {"rotation0", "rotation1", "rotation2"};
                    for (int r = 0; r < 3; ++r) {
                        const std::array<float, 4> row{axes[0][static_cast<size_t>(r)], axes[1][static_cast<size_t>(r)],
                                                       axes[2][static_cast<size_t>(r)], 0.0F};
                        p[kRotation[r]].setData(row);
                    }
                });
                skyFor = &turned;
                skyCloud = domes * 16;
            }
        }
        const Mat4 objectToView = projection.worldToView * instance.objectToWorld;
        const Vec3 eyeObject =
            aofx::xform::inverseAffine(instance.objectToWorld).point(projection.eyeWorld);
        // Three kernels by what the cloud carries, each with what the others
        // need compiled out (splat_project.slang's projectSplat): a TX
        // transfer (the cells), the first transfer, none.
        const bool txCells = cloud->hasTransfer() && cloud->shadowWords >= 8;
        gpu::ComputeKernel& chosen = txCells ? project_ : cloud->hasTransfer() ? projectFirst_ : projectPlain_;
        // And a shadow catcher's, beside them: black, as opaque as what its
        // object took (splatProjectCatcher).
        // And a light catcher's: the lamps' light on a ground, added.
        gpu::ComputeKernel& project = instance.catcher        ? projectCatcher_
                                      : instance.lightCatcher ? projectLightCatcher_
                                                              : chosen;
        // WHAT THE EYE DOES NOT CHANGE, KEPT (splat_project's
        // splatTransferViewless): a cloud with a transfer, under lights and a
        // sky that say when they changed, keeps its view-independent terms a
        // splat each, and they are worked out again only when something
        // they depend on moved -- the lights, the sky, the cloud, its place.
        TxCache* kept = nullptr;
        bool keep = false;
        // A shadow catcher keeps its share the same way (splatCatcherViewless),
        // under any lights: a distant light alone shadows it.
        if (!instanced && txCells && !instance.lightCatcher && instance.relight && lights != nullptr && lights->revision != 0 &&
            (instance.catcher || lights->environment())) {
            uint64_t key = lights->revision * 0x9E3779B97F4A7C15ULL;
            const auto mix = [&key](uint64_t v) { key = (key ^ v) * 0x100000001B3ULL; };
            mix(cloud->revision);
            mix(cloud->count);
            mix(reinterpret_cast<uintptr_t>(cloud->transfer.rhi()));
            mix(reinterpret_cast<uintptr_t>(cloud->positions.rhi()));
            mix(instance.transferIndirect ? 1u : 0u);
            mix(instance.categories);   // which lights reach it
            mix(instance.catcher ? 1u : 0u);
            // The override rows: a scattering part's weight takes its sun
            // down in the kept terms.
            mix(reinterpret_cast<uintptr_t>(instance.overrides));
            mix(instance.overrideCount);
            for (float v : instance.objectToWorld.rows3x4()) {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                mix(bits);
            }
            TxCache& entry = txCaches_[cloud];
            entry.seen = frameOfCaches_;
            // A cut's terms are kept at its payload's index (GpuSplats::payloadIndex).
            const uint32_t cacheCount = std::max(cloud->count, cloud->payloadCount);
            if (!entry.buffer.valid() || entry.buffer.bytes() < uint64_t{cacheCount} * 16) {
                auto made = buffer(*device_, cacheCount, 16, "splat.txCache");
                if (!made) return std::move(made).error();
                entry.buffer = *made;
                entry.key = 0;
            }
            keep = entry.key != key;
            entry.key = key;
            kept = &entry;
        }
        bool viewless = false;
        const gpu::Buffer* flatOut = nullptr;   // this cloud's records, while it is flattened
        uint32_t flatFirst = 0;
        const auto bindProject = [&](rhi::ShaderCursor cursor) {
            cursor["txCache"].setBinding(kept != nullptr ? kept->buffer.rhi() : slopes_.rhi());
            // A cut's payload, read where the levels of detail keep it.
            cursor["payloadIndex"].setBinding(cloud->payloadIndex.valid() ? cloud->payloadIndex.rhi()
                                                                          : cloud->shape.rhi());
            cursor["params"]["payloadIndexed"].setData(uint32_t{cloud->payloadIndex.valid() ? 1u : 0u});
            cursor["params"]["txCache"].setData(uint32_t{kept != nullptr && !viewless ? 1u : 0u});
            // How the surface turns under each splat, where the cloud keeps
            // it: a TX transfer's reflection then gets its slope (`slopes`).
            const bool curved = cloud->hasCurvature() && txCells;
            cursor["curvature"].setBinding(curved ? cloud->curvature.rhi() : cloud->shape.rhi());
            cursor["slopes"].setBinding(slopes_.rhi());
            cursor["params"]["polishPlane"].setData(splatCapacity_);
            cursor["positions"].setBinding(cloud->positions.rhi());
            cursor["shape"].setBinding(cloud->shape.rhi());
            cursor["restShape"].setBinding(cloud->restShapeOr().rhi());
            cursor["sh"].setBinding(cloud->sh.rhi());
            cursor["proj"].setBinding(proj_.rhi());
            cursor["visible"].setBinding(visible_.rhi());
            cursor["tileRects"].setBinding(tileRects_.rhi());
            cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
            cursor["depthKeys"].setBinding(depthKeys_.rhi());
            // Cryptomatte: this cloud's ids, where it has them. A cloud
            // without ancestry (a capture) writes zero, which the blend
            // leaves out of the matte rather than calling it something.
            const uint32_t cryptoMode =
                !settings.cryptomatte ? 0u : cloud->hasCrypto() ? 1u : 2u;
            cursor["cloudCrypto"].setBinding(cloud->hasCrypto() ? cloud->crypto.rhi()
                                                                : placeholderCrypto_.rhi());
            cursor["cryptoIds"].setBinding(cryptoIds_.rhi());
            setFrame(cursor, common);
            cursor["params"]["cryptoMode"].setData(cryptoMode);
            cursor["params"]["splatView"].setData(settings.splatView);
            // A cloud drawn from its latents has its colours written over
            // after this: its harmonics past the first are not evaluated to
            // be thrown away.
            if (instance.neural != nullptr && instance.neural->count == cloud->count) {
                cursor["params"]["shLimit"].setData(uint32_t{0});
            }
            setObject(cursor, objectToView, eyeObject);
            cursor["params"]["count"].setData(slots);
            cursor["params"]["base"].setData(base);
            cursor["params"]["restPerColour"].setData(cloud->restPerColour);
            cursor["params"]["shWords"].setData(cloud->shWords);
            setEdit(cursor["params"]["edit"], instance.edit);
            // Relighting: only where the prim asked for it and the frame has
            // lights to do it with. The buffer is bound either way, since a
            // name a shader declares must be bound whether it is read or not.
            // Relit where the frame has lights of either kind: UsdLux ones, or
            // only mesh lights (SplatLights::meshLights).
            const bool relight = instance.relight && lights != nullptr && (lights->any() || lights->meshLights());
            const bool records = relight && lights->any();
            cursor["params"]["relight"].setData(uint32_t{relight ? 1u : 0u});
            cursor["params"]["lightCount"].setData(records ? lights->count : 0u);
            cursor["params"]["categoriesLo"].setData(static_cast<uint32_t>(instance.categories & 0xFFFFFFFFu));
            cursor["params"]["categoriesHi"].setData(static_cast<uint32_t>(instance.categories >> 32));
            cursor["lights"].setBinding(records ? lights->records->rhi() : emptyLights_.rhi());
            // The shadow ray a relit splat casts against the cloud's own
            // proxies. Bound either way; taken only where there is a
            // structure to trace and the device can trace it inline.
            const bool shadows = relight && splatShadows && instance.relight;
            const bool fromField = relight && measured && instance.relight;
            cursor["params"]["shadowRays"].setData(uint32_t{(shadows || fromField) ? 1u : 0u});
            cursor["params"]["shadowLights"].setData(fromField ? lights->visibilityLights : shadowLights);
            cursor["shadowFactors"].setBinding(fromField  ? lights->visibilityFactors->rhi()
                                               : shadows ? shadowFactors_.rhi()
                                                         : emptyShadow_.rhi());
            // The sky, where one was prepared for this frame. Bound either
            // way: a name a shader declares must be bound whether it is read
            // or not, and `envLights` of 0 is what says it is not.
            const bool sky = relight && lights != nullptr && lights->environment();
            rhi::ShaderCursor environment = cursor["environment"];
            environment["texels"].setBinding(sky ? lights->envTexels->rhi() : emptyEnvWords_.rhi());
            environment["sh"].setBinding(sky ? (skyFor != nullptr ? skyFor->rhi() : lights->envSh->rhi())
                                             : emptyEnvSh_.rhi());
            cursor["params"]["skyCloud"].setData(sky ? skyCloud : 0u);
            environment["sun"].setBinding(sky ? lights->envSun->rhi() : emptyEnvSh_.rhi());
            environment["ofLight"].setBinding(sky ? lights->envOfLight->rhi() : emptyEnvWords_.rhi());
            // The mesh lights, in the same block: textures, bound either way.
            const bool meshLit = relight && lights->meshLights();
            environment["meshRects"].setBinding(meshLit ? lights->meshRects : emptyMeshRectsView_.get());
            environment["meshCells"].setBinding(meshLit ? lights->meshCells : emptyMeshCellsView_.get());
            environment["ltcTable"].setBinding(meshLit ? lights->ltc : emptyMeshRectsView_.get());
            cursor["params"]["meshCellSide"].setData(meshLit ? lights->meshCellSide : 0u);
            cursor["params"]["meshCutK"].setData(meshLit ? lights->meshCutK : 0u);
            if (meshLit) {
                cursor["params"]["meshGridLoX"].setData(lights->meshGridLo[0]);
                cursor["params"]["meshGridLoY"].setData(lights->meshGridLo[1]);
                cursor["params"]["meshGridLoZ"].setData(lights->meshGridLo[2]);
                cursor["params"]["meshGridHiX"].setData(lights->meshGridHi[0]);
                cursor["params"]["meshGridHiY"].setData(lights->meshGridHi[1]);
                cursor["params"]["meshGridHiZ"].setData(lights->meshGridHi[2]);
            }
            cursor["params"]["envLights"].setData(sky ? lights->envLights : 0u);
            cursor["params"]["envBaseSide"].setData(sky ? lights->envBaseSide : 1u);
            // What of an environment reaches each gaussian, where the cloud
            // carries it. Bound either way, as every name a shader declares.
            const bool carried = cloud->hasTransfer();
            cursor["transfer"].setBinding(carried ? cloud->transfer.rhi() : cloud->shape.rhi());
            cursor["params"]["transferWords"].setData(carried ? cloud->transferWords : 0u);
            cursor["params"]["transferCount"].setData(carried ? cloud->transferCount : 0u);
            const bool open = carried && cloud->hasShadowBits();
            cursor["shadowBits"].setBinding(open ? cloud->shadowBits.rhi() : cloud->shape.rhi());
            // The words a gaussian, which is what says the grid: two of the
            // first transfer's 64 bits, eight or thirty-two of a TX one's.
            cursor["params"]["shadowBits"].setData(open ? cloud->shadowWords : 0u);
            cursor["params"]["transferIndirect"].setData(
                uint32_t{carried && instance.transferIndirect && cloud->hasIndirect() ? 1u : 0u});
            cursor["params"]["ior"].setData(instance.ior);
            // What the splat reflects with, where its cloud carries it (a
            // conversion from a mesh does, a capture does not). Bound either
            // way, and `hasPbr` is what says whether it is read.
            cursor["params"]["hasPbr"].setData(uint32_t{cloud->hasPbr() ? 1u : 0u});
            cursor["params"]["litBody"].setData(uint32_t{instance.litBody ? 1u : 0u});
            setCloudSpace(cursor, *cloud, *common.settings);
            cursor["pbr"].setBinding(cloud->hasPbr() ? cloud->pbr.rhi() : cloud->shape.rhi());
            // The shading normal a conversion kept apart from the frame,
            // where the cloud has one: bound either way, read by `hasNormals`.
            cursor["params"]["hasNormals"].setData(uint32_t{cloud->hasNormals() ? 1u : 0u});
            cursor["normals"].setBinding(cloud->hasNormals() ? cloud->normals.rhi() : cloud->shape.rhi());
            // And the radiance its gaussians give off, where it has any.
            cursor["params"]["hasEmission"].setData(uint32_t{cloud->hasEmission() ? 1u : 0u});
            cursor["emission"].setBinding(cloud->hasEmission() ? cloud->emission.rhi() : cloud->shape.rhi());
            // And what its material layered over the base: specular, coat,
            // sheen, where the conversion met any.
            cursor["params"]["hasLobes"].setData(uint32_t{cloud->hasLobes() ? 1u : 0u});
            // 1: three floats a gaussian; 2: one packed word (a `.athc`'s).
            cursor["params"]["hasCurvature"].setData(
                uint32_t{cloud->hasCurvature() && txCells ? (cloud->curvaturePacked ? 2u : 1u) : 0u});
            cursor["lobes"].setBinding(cloud->hasLobes() ? cloud->lobes.rhi() : cloud->shape.rhi());
            // The lamps' layers and this frame's weight of each, where the
            // cloud carries them and the frame weighs them. Bound either way,
            // as every name a shader declares; `lightLayers` of 0 says not read.
            // The weights go in the constants: a buffer of their own put the
            // TX entry point at `buffer(32)`, past Metal's thirty-one.
            const bool lamps = cloud->hasLightLayers() && instance.lightWeights != nullptr;
            cursor["params"]["lightLayers"].setData(
                lamps ? std::min(cloud->lightLayerCount, scene::GpuSplats::kMaxLightGroups) : 0u);
            cursor["lightLayers"].setBinding(lamps ? cloud->lightLayers.rhi() : cloud->shape.rhi());
            if (lamps) {
                cursor["params"]["lightWeights"].setData(instance.lightWeights,
                                                         sizeof(float) * 4 * scene::GpuSplats::kMaxLightGroups);
            }
            // What a pick said this prim is made of. Bound either way, as
            // every name a shader declares; `overrideCount` of 0 is what says
            // the table is not read.
            // An instanced cloud's records stand in the same buffer (the
            // projection is at Metal's thirty-one), so it reads no override.
            const bool said = instance.overrides != nullptr && instance.overrideCount > 0 &&
                              cloud->hasCrypto() && !instanced;
            cursor["splatOverrides"].setBinding(instanced ? scratch->records.rhi()
                                                : said ? instance.overrides->rhi() : emptyEnvSh_.rhi());
            cursor["params"]["overrideCount"].setData(said ? instance.overrideCount : 0u);
            // Relighting happens in the world: the rows take this cloud there
            // and the eye is already there.
            const std::array<float, 12> toWorld = instance.objectToWorld.rows3x4();
            static const char* kWorldRow[12] = {"w00", "w01", "w02", "w03", "w10", "w11",
                                                "w12", "w13", "w20", "w21", "w22", "w23"};
            for (int k = 0; k < 12; ++k) {
                cursor["params"][kWorldRow[k]].setData(toWorld[static_cast<size_t>(k)]);
            }
            cursor["params"]["eyeWorldX"].setData(static_cast<float>(projection.eyeWorld.x));
            cursor["params"]["eyeWorldY"].setData(static_cast<float>(projection.eyeWorld.y));
            cursor["params"]["eyeWorldZ"].setData(static_cast<float>(projection.eyeWorld.z));
            // What moves during the shutter. Set for every instance, still or
            // not, so that no dispatch inherits the last one's flag.
            setMotion(cursor, instance,
                      static_cast<float>(std::max(common.width, common.height)) * 0.25F);
            cursor["motion"].setBinding(instance.motion != nullptr ? instance.motion->rhi()
                                                                   : emptyMotion_.rhi());
            // A flatten's matrix, floor and records, where this frame flattens
            // (Flatten.h); bound either way, as every name a shader declares.
            const bool flattening = settings.flatten != nullptr && flatOut != nullptr;
            // One parameter block (splat_project.slang says why).
            rhi::ShaderCursor flatten = cursor["flatten"];
            flatten["basisRows"].setBinding(flattening ? settings.flatten->basis->rhi() : emptyFlat_.rhi());
            flatten["floorCandidate"].setBinding(flattening ? settings.flatten->floor->rhi() : emptyFlat_.rhi());
            flatten["records"].setBinding(flattening ? flatOut->rhi() : emptyFlatOut_.rhi());
            const bool facing = flattening && settings.flatten->settings.facingCull && facingDepth_.valid();
            flatten["facingDepth"].setBinding(facing ? facingDepth_.rhi() : emptyFlat_.rhi());
            if (flattening) {
                const FlattenSettings& f = settings.flatten->settings;
                rhi::ShaderCursor p = flatten["params"];
                p["directions"].setData(f.directions);
                p["first"].setData(flatFirst);
                p["display"].setData(uint32_t{f.display ? 1u : 0u});
                p["roughnessFloor"].setData(uint32_t{f.roughnessFloor ? 1u : 0u});
                p["exposure"].setData(f.exposure);
                p["unitScale"].setData(f.unitScale);
                static const char* kFileRow[9] = {"o00", "o01", "o02", "o10", "o11", "o12", "o20", "o21", "o22"};
                for (size_t k = 0; k < 9; ++k) {
                    p[kFileRow[k]].setData(f.toFile[k]);
                }
                p["zone"].setData(uint32_t{f.zone ? 1u : 0u});
                p["facingCull"].setData(uint32_t{f.facingCull ? 1u : 0u});
                p["facingX"].setData(f.facingPoint[0]);
                p["facingY"].setData(f.facingPoint[1]);
                p["facingZ"].setData(f.facingPoint[2]);
                p["facingSize"].setData(f.facingSize);
                p["zoneSamples"].setData(f.zoneSamples);
                p["zoneOutside"].setData(f.zoneOutside);
                p["lambda"].setData(f.lambda);
                p["backWeight"].setData(f.backWeight);
                p["relightable"].setData(uint32_t{f.relightable ? 1u : 0u});
                static const char* kZone[6] = {"zoneMinX", "zoneMinY", "zoneMinZ", "zoneMaxX", "zoneMaxY", "zoneMaxZ"};
                for (size_t k = 0; k < 3; ++k) {
                    p[kZone[k]].setData(f.zoneMin[k]);
                    p[kZone[k + 3]].setData(f.zoneMax[k]);
                }
            }
            // The instances: their records, and what the pairs are drawn from.
            // An instanced cloud's shadow ray is not cast (splat_shadow
            // measures a cloud's own gaussians, one a slot).
            rhi::ShaderCursor ip = cursor["params"];
            ip["instanced"].setData(uint32_t{instanced ? 1u : 0u});
            ip["instanceCount"].setData(instanced ? instance.instanceCount : 0u);
            ip["instanceSplats"].setData(cloud->count);
            ip["instanceStride"].setData(instanced ? goldenStride(cloud->count) : 1u);
            ip["instanceMask"].setData(instanced ? instance.instancing.mask : 0u);
            ip["instanceMaskR"].setData(instance.instancing.maskColour[0]);
            ip["instanceMaskG"].setData(instance.instancing.maskColour[1]);
            ip["instanceMaskB"].setData(instance.instancing.maskColour[2]);
            ip["instanceMaskTolerance"].setData(std::max(instance.instancing.maskTolerance, 1.0e-3F));
            if (instanced) {
                ip["shadowRays"].setData(0u);
                ip["shadowLights"].setData(0u);
                ip["txCache"].setData(0u);
            }
        };
        if (settings.flatten != nullptr) {
            // FLATTEN, NOT DRAW: the cloud's view-independent terms first, as a
            // frame keeps them, then its gaussians a slice a submission, each
            // shaded from every direction by the projection's own shading.
            if (kept != nullptr && keep) {
                viewless = true;
                (instance.catcher ? catcherViewless_ : viewless_).dispatch(batch, {cloud->count, 1, 1}, bindProject);
                viewless = false;
                ATHENEA_TRY(batch.submit(true));
            }
            const bool lit = instance.relight && lights != nullptr && lights->any();
            const bool baked = settings.flatten->settings.everyCloud && !instance.catcher && !txCells;
            if ((lit && (instance.catcher || txCells)) || baked) {
                auto records = buffer(*device_, uint64_t{cloud->count} * kFlatStride, 4, "splat.flatten.records");
                if (!records) return std::move(records).error();
                flatOut = &*records;
                gpu::ComputeKernel& kernel = instance.catcher ? flattenCatcher_ : flatten_;
                const uint32_t slice = std::max<uint32_t>(settings.flatten->settings.slice, 64);
                for (flatFirst = 0; flatFirst < cloud->count; flatFirst += slice) {
                    kernel.dispatch(batch, {std::min(slice, cloud->count - flatFirst), 1, 1}, bindProject);
                    ATHENEA_TRY(batch.submit(true));
                }
                flatOut = nullptr;
                FlatCloud flat;
                flat.instance = static_cast<uint32_t>(&instance - instances.data());
                flat.count = cloud->count;
                flat.catcher = instance.catcher;
                flat.records = std::move(*records);
                settings.flatten->clouds.push_back(std::move(flat));
            }
            base += cloud->count;
            continue;
        }
        if (kept != nullptr && keep && !still) {
            viewless = true;
            (instance.catcher ? catcherViewless_ : viewless_).dispatch(batch, {cloud->count, 1, 1}, bindProject);
            viewless = false;
        }
        if (!still) {
            project.dispatch(batch, {slots, 1, 1}, bindProject);
        }
        if (featureWords != 0 && instance.neural != nullptr && instance.neural->count == cloud->count) {
            // Decoded once a pixel: this cloud's gaussians give the walk their
            // features, and their colour stays the base its first harmonic is.
            const NeuralCloud& neural = *instance.neural;
            pixelFeatures_.dispatch(batch, {cloud->count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["latent"].setBinding(neural.latent.rhi());
                cursor["visible"].setBinding(visible_.rhi());
                cursor["slotFeatures"].setBinding(slotFeatures_.rhi());
                cursor["features"].setBinding(slotFeatures_.rhi());
                cursor["weights"].setBinding(pixelWeights_.rhi());
                cursor["colour"].setBinding(targets.colour.rhi());
                cursor["decoded"].setBinding(targets.decoded.rhi());
                cursor["params"]["count"].setData(cloud->count);
                cursor["params"]["base"].setData(base);
                cursor["params"]["words"].setData(featureWords);
                cursor["params"]["latentStride"].setData(kNeuralStride);
                cursor["params"]["width"].setData(settings.width);
                cursor["params"]["height"].setData(settings.height);
            });
        } else if (instance.neural != nullptr && instance.neural->count == cloud->count) {
            // The colours again, from the cloud's latent and network, over
            // what its harmonics gave the records.
            const NeuralCloud& neural = *instance.neural;
            MattCache* kept = nullptr;
            bool keptAll = false;
            const auto bindNeural = [&](rhi::ShaderCursor cursor) {
                cursor["mattRead"].setBinding(kept != nullptr ? kept->matt.rhi() : placeholderColour_.rhi());
                cursor["mattOut"].setBinding(placeholderColour_.rhi());
                cursor["chunkChanged"].setBinding(neural.chunkChanged.valid() ? neural.chunkChanged.rhi()
                                                                              : cloud->shape.rhi());
                cursor["chunkDone"].setBinding(placeholderDepth_.rhi());
                cursor["params"]["cached"].setData(uint32_t{kept != nullptr ? 1u : 0u});
                cursor["params"]["all"].setData(uint32_t{keptAll ? 1u : 0u});
                cursor["params"]["stamp"].setData(neural.stamp);
                cursor["positions"].setBinding(cloud->positions.rhi());
                cursor["shape"].setBinding(cloud->shape.rhi());
                cursor["visible"].setBinding(visible_.rhi());
                cursor["latent"].setBinding(neural.latent.rhi());
                cursor["weights"].setBinding(neural.weights.rhi());
                cursor["made"].setBinding(placeholderDepth_.rhi());
                cursor["proj"].setBinding(proj_.rhi());
                cursor["params"]["count"].setData(cloud->count);
                cursor["params"]["base"].setData(base);
                cursor["params"]["linearCloud"].setData(uint32_t{0});
                cursor["params"]["seed"].setData(uint32_t{0});
                cursor["params"]["eyeX"].setData(static_cast<float>(eyeObject.x));
                cursor["params"]["eyeY"].setData(static_cast<float>(eyeObject.y));
                cursor["params"]["eyeZ"].setData(static_cast<float>(eyeObject.z));
                cursor["params"]["spread"].setData(0.0F);
                // The frame's light, where the cloud answers one: its
                // direction in the cloud's own space, as the view's is.
                const NeuralLight white;
                const NeuralLight* given = instance.neuralLight != nullptr ? instance.neuralLight : &white;
                const uint32_t lightCount =
                    instance.neuralLight != nullptr ? std::min(instance.neuralLightCount, kNeuralLights) : 1u;
                const Mat4 worldToObject = aofx::xform::inverseAffine(instance.objectToWorld);
                for (uint32_t l = 0; l < lightCount; ++l) {
                    const NeuralLight& light = given[l];
                    Vec3 towards = worldToObject.direction({light.towards[0], light.towards[1], light.towards[2]});
                    const double length =
                        std::sqrt(towards.x * towards.x + towards.y * towards.y + towards.z * towards.z);
                    if (length > 0.0) {
                        towards = towards * (1.0 / length);
                    }
                    const std::array<float, 4> direction{static_cast<float>(towards.x), static_cast<float>(towards.y),
                                                         static_cast<float>(towards.z), 0.0F};
                    const std::array<float, 4> radiance{light.radiance[0], light.radiance[1], light.radiance[2], 0.0F};
                    cursor["params"]["lightTowards"][static_cast<int>(l)].setData(direction);
                    cursor["params"]["lightRadiance"][static_cast<int>(l)].setData(radiance);
                }
                cursor["params"]["lightCount"].setData(lightCount);
                // What reaches each gaussian from the light, where the cloud
                // leaves that to the engine and the frame cast shadows.
                // By a ray this frame cast, or measured before it (a shadow
                // map's, a baked field's: `SplatLights::visibilityFactors`).
                const bool shadowed = neural.lit && neural.shadowed && (splatShadows || measured);
                cursor["shadowFactors"].setBinding(!shadowed ? placeholderDepth_.rhi()
                                                   : measured ? lights->visibilityFactors->rhi()
                                                              : shadowFactors_.rhi());
                cursor["params"]["shadowLights"].setData(!shadowed ? 0u : measured ? lights->visibilityLights
                                                                                  : shadowLights);
                cursor["params"]["lit"].setData(uint32_t{neural.lit ? 1u : 0u});
                cursor["params"]["split"].setData(uint32_t{neural.split ? 1u : 0u});
            };
            // THE MATT PART, KEPT. Under what lights it was said is a number made of them; a cloud whose
            // shadows this frame casts by ray, or whose lights say nothing of when they change, keeps nothing.
            const bool shadowedNow = neural.lit && neural.shadowed && (splatShadows || measured);
            const bool keepable = settings.neuralKeep && neural.split && neural.chunkChanged.valid() &&
                                  (!shadowedNow || (measured && lights->revision != 0));
            if (keepable) {
                uint64_t key = 0x9E3779B97F4A7C15ull ^ (neural.lit ? 1u : 0u) ^ (uint64_t{base} << 8);
                const auto mix = [&](uint64_t v) { key = (key ^ v) * 0x100000001B3ull; };
                if (neural.lit) {
                    const NeuralLight white;
                    const NeuralLight* given = instance.neuralLight != nullptr ? instance.neuralLight : &white;
                    const uint32_t lightCount =
                        instance.neuralLight != nullptr ? std::min(instance.neuralLightCount, kNeuralLights) : 1u;
                    mix(lightCount);
                    for (uint32_t l = 0; l < lightCount; ++l) {
                        for (int c = 0; c < 3; ++c) {
                            uint32_t bits = 0;
                            std::memcpy(&bits, &given[l].towards[static_cast<size_t>(c)], sizeof(bits));
                            mix(bits);
                            std::memcpy(&bits, &given[l].radiance[static_cast<size_t>(c)], sizeof(bits));
                            mix(bits);
                        }
                    }
                    for (int k = 0; k < 16; ++k) {
                        uint64_t bits = 0;
                        const double v = instance.objectToWorld.m[static_cast<size_t>(k)];
                        std::memcpy(&bits, &v, sizeof(bits));
                        mix(bits);
                    }
                    mix(shadowedNow ? lights->revision : 0u);
                }
                MattCache& cache = mattCaches_[&neural];
                const bool fresh = !cache.matt.valid() || cache.matt.bytes() < uint64_t{cloud->count} * 16;
                if (fresh) {
                    auto matt = buffer(*device_, std::max<uint64_t>(cloud->count, 1), 16, "neural.matt");
                    if (!matt) return std::move(matt).error();
                    auto done = buffer(*device_, cloud->count / kNeuralChunk + 2, 4, "neural.mattDone");
                    if (!done) return std::move(done).error();
                    cache.matt = *matt;
                    cache.done = *done;
                }
                if (fresh || cache.key != key || cache.stamp != neural.stamp) {
                    keptAll = fresh || cache.key != key;
                    neuralMatt_.dispatch(batch, {cloud->count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                        bindNeural(cursor);
                        cursor["mattOut"].setBinding(cache.matt.rhi());
                        cursor["chunkDone"].setBinding(cache.done.rhi());
                    });
                    neuralMattDone_.dispatch(batch, {cloud->count / kNeuralChunk + 1, 1, 1}, [&](rhi::ShaderCursor cursor) {
                        bindNeural(cursor);
                        cursor["chunkDone"].setBinding(cache.done.rhi());
                    });
                    cache.key = key;
                    cache.stamp = neural.stamp;
                }
                kept = &cache;
            }
            neuralShade_.dispatch(batch, {cloud->count, 1, 1}, bindNeural);
        }
        if (instance.wall != nullptr && instance.wall->count() == cloud->count && featureWords == 0) {
            instance.wall->shade(batch, base, proj_, visible_);
        }
        base += slots;
    }
    if (settings.flatten != nullptr) {
        settings.flatten->milliseconds = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - flattenStart)
                                             .count();
        return stats;
    }
    // A cloud no frame draws any more gives its terms back.
    std::erase_if(txCaches_, [this](const auto& held) { return held.second.seen != frameOfCaches_; });
    for (const PointInstance& instance : points) {
        const scene::GpuPoints* cloud = instance.points;
        if (cloud == nullptr || cloud->count == 0) {
            continue;
        }
        const Mat4 objectToView = projection.worldToView * instance.objectToWorld;
        pointsProject_.dispatch(batch, {cloud->count, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["positions"].setBinding(cloud->positions.rhi());
            cursor["colours"].setBinding(cloud->colours.rhi());
            cursor["proj"].setBinding(proj_.rhi());
            cursor["visible"].setBinding(visible_.rhi());
            cursor["tileRects"].setBinding(tileRects_.rhi());
            cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
            cursor["depthKeys"].setBinding(depthKeys_.rhi());
            cursor["cryptoIds"].setBinding(cryptoIds_.rhi());
            setFrame(cursor, common);
            cursor["params"]["cryptoMode"].setData(uint32_t{settings.cryptomatte ? 2u : 0u});
            setObject(cursor, objectToView, projection.eyeWorld);
            cursor["params"]["count"].setData(cloud->count);
            cursor["params"]["base"].setData(base);
            setPointParams(cursor["points"], projection, settings.width, settings.height,
                           objectToView, instance.style, cloud->count);
        });
        base += cloud->count;
    }
    auto ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.projectMs = *ms;

    const uint32_t all = std::max(splatCount, 1u);
    // A FRAME OF NO SPLATS -- meshes alone, composited by the blend below --
    // has nothing to count: its sums are skipped, unless a panel counts it.
    if (!still && (splatCount > 0 || settings.countSplats)) {
        ATHENEA_TRY(prefix_.apply(batch, visible_, visibleOffsets_, visibleTotal_, all));
        if (settings.countSplats) {
            // A panel's counters read each splat's offset among the pairs.
            ATHENEA_TRY(prefix_.apply(batch, tilesTouched_, touchedOffsets_, touchedTotal_, all));
        } else {
            // A frame reads the total alone (splat_touched_total).
            const uint32_t zero = 0;
            batch.encoder()->uploadBufferData(touchedTotal_.rhi(), 0, 4, &zero);
            touchedSum_.dispatch(batch, {(all + 63) / 64, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
                cursor["total"].setBinding(touchedTotal_.rhi());
                cursor["params"]["count"].setData(all);
            });
        }
    }
    // The totals are read back below, and a read waits for the device: a
    // frame without splats reads nothing and waits for nothing. A frame left
    // in flight reads nothing at all: what follows is sized on the device.
    const bool inFlight = !settings.waitForCounts;
    uint32_t visibleCount = 0;
    uint32_t pairs = 0;
    if (!inFlight) {
        ATHENEA_TRY(batch.submit());
        if (still) {
            visibleCount = stillVisible_;
            pairs = stillPairs_;
        } else if (splatCount > 0) {
            ATHENEA_TRY(visibleTotal_.read(*device_, 0, sizeof(visibleCount), &visibleCount));
            ATHENEA_TRY(touchedTotal_.read(*device_, 0, sizeof(pairs), &pairs));
        }
    } else {
        // The pairs are sized before they are known: what the last frame
        // grew them to -- and, whenever the frame holds more splats than the
        // buffers were last sized for (the first frame, a live epoch that
        // brings more), as many pairs a splat as the last counts said, half
        // as much again, and never under 8: a frame that outgrows its pairs
        // is drawn short.
        if (pairCapacity_ == 0 || splatCount > pairsSizedFor_) {
            const uint64_t perSplat =
                std::max<uint64_t>(8, lastVisible_ > 0 ? (uint64_t{lastPairs_} * 3 / 2 + lastVisible_ - 1) / lastVisible_
                                                       : 0);
            const uint64_t wanted = std::min<uint64_t>(uint64_t{std::max(splatCount, 1u)} * perSplat, 0x7FFFFFFFull);
            ATHENEA_TRY(reservePairs(static_cast<uint32_t>(wanted)));
            pairsSizedFor_ = std::max(splatCount, pairsSizedFor_);
        }
        drawnCapacity_ = pairCapacity_;
        if (!frameTotals_.valid()) {
            auto made = buffer(*device_, 2, 4, "splat.frameTotals");
            if (!made) return std::move(made).error();
            frameTotals_ = *made;
            auto readback = gpu::AsyncReadback::create(*device_, 8, 3, "splat.frameTotals.readback");
            if (!readback) return std::move(readback).error();
            totalsReadback_ = std::move(*readback);
        }
    }
    ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.countsMs = *ms;
    stats.visible = visibleCount;
    stats.pairs = pairs;
    if (!inFlight) {
        ATHENEA_TRY(reservePairs(std::max(pairs, 1u)));
    }
    // In flight, every pass after the sums runs over the most there can be
    // and stops at the count the device holds: the splats for the depth
    // order, the pairs' buffers for the tile order.
    const bool anything = inFlight ? splatCount > 0 : visibleCount > 0;
    const uint32_t sortedSplats = inFlight ? splatCount : visibleCount;

    // --- batch 2: sort the visible, emit, tile sort, ranges, blend ---------
    if (anything && !still) {
        compact_.dispatch(batch, {splatCount, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["visible"].setBinding(visible_.rhi());
            cursor["visibleOffsets"].setBinding(visibleOffsets_.rhi());
            cursor["depthKeys"].setBinding(depthKeys_.rhi());
            cursor["sortKeys"].setBinding(depthSort_.keysLo.rhi());
            cursor["sortOrder"].setBinding(depthSort_.values.rhi());
            setFrame(cursor, common);
            cursor["params"]["count"].setData(splatCount);
        });
        if (inFlight) {
            ATHENEA_TRY(sort_.sort(batch, depthSort_, visibleTotal_, splatCount, 24));
        } else if (visibleCount > 1) {
            ATHENEA_TRY(sort_.sort(batch, depthSort_, visibleCount, 24));
        }
    }
    ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.depthSortMs = *ms;

    // The quads draw from the sorted splats: no pairs, no tiles. They are
    // the device's rasteriser's, so a device without one (CUDA) draws the
    // frame by the tiles, as it does any frame the quads do not take.
    bool quads = (quadsAsked_ || settings.quads) && device_->caps().rasterization && under == nullptr &&
                 points.empty() && !settings.cryptomatte &&
                 settings.contribution == nullptr && settings.depth == RenderSettings::Depth::Mean &&
                 settings.splatView == 0 &&
                 // Nor a frame in flight, a still one, a traced one, one that sums features or a matte:
                 // those are the tile walk's.
                 !inFlight && !still && !settings.trace && featureWords == 0 && settings.matteLift == nullptr;
    for (const SplatInstance& instance : instances) {
        const scene::GpuSplats* cloud = instance.splats;
        quads = quads && cloud != nullptr && !instance.relight && !instance.catcher && !instance.lightCatcher &&
                !cloud->hasVolume() && !cloud->hasTransfer() && instance.neural == nullptr;
    }
    if (quads) {
        pairs = 0;
    }
    if ((inFlight ? anything : pairs > 0) && !still) {
        gather_.dispatch(batch, {sortedSplats, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["order"].setBinding(depthSort_.values.rhi());
            cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
            cursor["sortedCounts"].setBinding(sortedCounts_.rhi());
            cursor["visibleTotal"].setBinding(visibleTotal_.rhi());
            setFrame(cursor, common);
            cursor["params"]["count"].setData(sortedSplats);
        });
        if (inFlight) {
            ATHENEA_TRY(prefix_.apply(batch, sortedCounts_, offsets_, totalPairs_, visibleTotal_, splatCount));
        } else {
            ATHENEA_TRY(prefix_.apply(batch, sortedCounts_, offsets_, totalPairs_, visibleCount));
        }
        emit_.dispatch(batch, {sortedSplats, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["order"].setBinding(depthSort_.values.rhi());
            cursor["offsets"].setBinding(offsets_.rhi());
            cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
            cursor["tileRects"].setBinding(tileRects_.rhi());
            cursor["proj"].setBinding(proj_.rhi());
            cursor["pairTiles"].setBinding(tileSort_.keysLo.rhi());
            cursor["pairSplats"].setBinding(tileSort_.values.rhi());
            cursor["visibleTotal"].setBinding(visibleTotal_.rhi());
            setFrame(cursor, common);
            cursor["params"]["count"].setData(sortedSplats);
            cursor["params"]["base"].setData(pairCapacity_);
        });
    }
    ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.emitMs = *ms;

    if (inFlight && anything) {
        ATHENEA_TRY(sort_.sort(batch, tileSort_, totalPairs_, pairCapacity_, bitsFor(tiles)));
    } else if (pairs > 1 && !still) {
        ATHENEA_TRY(sort_.sort(batch, tileSort_, pairs, bitsFor(tiles)));
    }
    // The tiles' ranges, cleared where a frame of pairs left them written:
    // after a frame of none they stay empty, and the next such frame of no
    // more tiles leaves them as they are. A frame in flight does not know
    // whether it has pairs, and clears them whenever it has splats.
    const bool mayHavePairs = inFlight ? anything : pairs > 0;
    if (!still && (mayHavePairs || rangesEmpty_ < tiles)) {
        clear_.dispatch(batch, {tiles, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["ranges"].setBinding(ranges_buffer_.rhi());
            setFrame(cursor, common);
        });
        rangesEmpty_ = mayHavePairs ? 0u : tiles;
    }
    if (mayHavePairs && !still) {
        const uint32_t rangeCount = inFlight ? pairCapacity_ : pairs;
        ranges_.dispatch(batch, {rangeCount, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["pairTiles"].setBinding(tileSort_.keysLo.rhi());
            cursor["ranges"].setBinding(ranges_buffer_.rhi());
            cursor["totalPairs"].setBinding(totalPairs_.rhi());
            setFrame(cursor, common);
            cursor["params"]["count"].setData(rangeCount);
        });
    }
    ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.tileSortMs = *ms;

    const bool composite = under != nullptr || !points.empty();
    const bool matte = settings.cryptomatte && targets.crypto.valid();
    const bool underCrypto = matte && under != nullptr && under->cryptoIds.valid();
    const bool traced = settings.trace && targets.trace.valid();
    const bool featured = featureWords != 0 && !traced && !matte && !composite;
    // A matte summed by the walk: the plain walk's twin, or the composite one's.
    const bool lifted = settings.matteLift != nullptr && !traced && !matte && !featured;
    if (lifted) {
        const uint64_t bytes = uint64_t{settings.width} * settings.height * sizeof(float);
        if (!targets.matte.valid() || targets.matte.bytes() != bytes) {
            auto made = buffer(*device_, uint64_t{settings.width} * settings.height, 4, "target.matte");
            if (!made) return std::move(made).error();
            targets.matte = *made;
        }
    }
    gpu::ComputeKernel& blend = lifted ? (composite ? blendMatteComposite_ : blendMatte_)
                                : featured ? (featureWords == 4 ? blendFeatures8_ : featureWords == 8 ? blendFeatures16_
                                                                                                      : blendFeatures32_)
                                : traced  ? (matte ? (composite ? blendTraceCompositeCrypto_ : blendTraceCrypto_)
                                                 : (composite ? blendTraceComposite_ : blendTrace_))
                                : matte ? (composite ? blendCompositeCrypto_ : blendCrypto_)
                                        : (composite ? blendComposite_ : blend_);
    if (quads) {
        if (!quadsMade_) {
            gpu::RasterDesc desc;
            desc.module = "athenea/splat/splat_quads";
            desc.vertexEntry = "splatQuadVertex";
            desc.fragmentEntry = "splatQuadFragment";
            // Under what is there: a pixel takes what its coverage leaves.
            rhi::ColorTargetDesc target;
            target.format = rhi::Format::RGBA16Float;
            target.enableBlend = true;
            target.color = {rhi::BlendFactor::InvDestAlpha, rhi::BlendFactor::One, rhi::BlendOp::Add};
            target.alpha = {rhi::BlendFactor::InvDestAlpha, rhi::BlendFactor::One, rhi::BlendOp::Add};
            rhi::ColorTargetDesc depthTarget = target;
            depthTarget.format = rhi::Format::RGBA16Float;
            desc.targets = {target, depthTarget};
            // Behind what the full pixels' depth says (splat_quads.slang).
            desc.depthFormat = rhi::Format::D32Float;
            desc.depthTest = true;
            desc.depthWrite = false;
            desc.depthFunc = rhi::ComparisonFunc::Less;
            auto made = gpu::RasterKernel::create(*library_, desc);
            if (!made) return std::move(made).error();
            quads_ = std::move(*made);
            gpu::RasterDesc full;
            full.module = "athenea/splat/splat_quads";
            full.vertexEntry = "splatQuadsFullVertex";
            full.fragmentEntry = "splatQuadsFullFragment";
            full.depthFormat = rhi::Format::D32Float;
            full.depthTest = true;
            full.depthWrite = true;
            full.depthFunc = rhi::ComparisonFunc::Always;
            auto madeFull = gpu::RasterKernel::create(*library_, full);
            if (!madeFull) return std::move(madeFull).error();
            quadsFull_ = std::move(*madeFull);
            auto resolve = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_quads", "splatQuadsResolve");
            if (!resolve) return std::move(resolve).error();
            quadsResolve_ = std::move(*resolve);
            quadsMade_ = true;
        }
        if (!quadColour_.valid() || quadColour_.width() != settings.width || quadColour_.height() != settings.height) {
            gpu::TextureDesc colour;
            colour.width = settings.width;
            colour.height = settings.height;
            colour.format = rhi::Format::RGBA16Float;
            colour.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource;
            colour.label = "splat.quads.colour";
            auto madeColour = gpu::Texture::create(*device_, colour);
            if (!madeColour) return std::move(madeColour).error();
            gpu::TextureDesc depth = colour;
            depth.format = rhi::Format::RGBA16Float;
            depth.label = "splat.quads.depth";
            auto madeDepth = gpu::Texture::create(*device_, depth);
            if (!madeDepth) return std::move(madeDepth).error();
            gpu::TextureDesc stop = colour;
            stop.format = rhi::Format::D32Float;
            stop.usage = rhi::TextureUsage::DepthStencil;
            stop.label = "splat.quads.stop";
            auto madeStop = gpu::Texture::create(*device_, stop);
            if (!madeStop) return std::move(madeStop).error();
            quadColour_ = std::move(*madeColour);
            quadDepth_ = std::move(*madeDepth);
            quadStop_ = std::move(*madeStop);
        }
        auto stopView = quadStop_.view(0);
        if (!stopView) return std::move(stopView).error();
        auto colourView = quadColour_.view(0);
        if (!colourView) return std::move(colourView).error();
        auto depthView = quadDepth_.view(0);
        if (!depthView) return std::move(depthView).error();
        gpu::RasterPass pass;
        pass.width = settings.width;
        pass.height = settings.height;
        pass.colours = {(*colourView).get(), (*depthView).get()};
        pass.clearColours = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
        pass.bind = [&](rhi::ShaderCursor cursor) {
            cursor["order"].setBinding(depthSort_.values.rhi());
            cursor["proj"].setBinding(proj_.rhi());
            setFrame(cursor, common);
            // base: whether an instance id already counts from the draw's first (Metal).
            cursor["params"]["base"].setData(uint32_t{device_->caps().drawIdsIncludeStart ? 1u : 0u});
        };
        pass.depth = (*stopView).get();
        pass.depthClear = 1.0F;
        gpu::RasterPass fullPass;
        fullPass.width = settings.width;
        fullPass.height = settings.height;
        fullPass.depth = (*stopView).get();
        fullPass.clearDepth = false;
        fullPass.bind = [&](rhi::ShaderCursor cursor) {
            cursor["quadColour"].setBinding((*colourView).get());
        };
        gpu::RasterDraw fullDraw;
        fullDraw.vertexCount = 3;
        // Batches, each twice the one before; the full pixels' depth between.
        uint32_t first = 0;
        uint32_t size = 65536;
        while (first < visibleCount) {
            gpu::RasterDraw draw;
            draw.vertexCount = 6;
            draw.instanceCount = std::min(size, visibleCount - first);
            draw.firstInstance = first;
            quads_.run(batch, pass, std::span<const gpu::RasterDraw>(&draw, 1));
            first += draw.instanceCount;
            size *= 2;
            pass.clearColours.clear();
            pass.clearDepth = false;
            if (first < visibleCount) {
                quadsFull_.run(batch, fullPass, std::span<const gpu::RasterDraw>(&fullDraw, 1));
            }
        }
        quadsResolve_.dispatch(batch, {settings.width, settings.height, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["quadColour"].setBinding((*colourView).get());
            cursor["quadDepth"].setBinding((*depthView).get());
            cursor["underColour"].setBinding(placeholderColour_.rhi());
            cursor["underDepth"].setBinding(placeholderDepth_.rhi());
            cursor["colour"].setBinding(targets.colour.rhi());
            cursor["depth"].setBinding(targets.depth.rhi());
            setFrame(cursor, common);
            cursor["params"]["hasUnder"].setData(uint32_t{0});
        });
    } else
    blend.dispatch(batch, {settings.width, settings.height, 1}, [&](rhi::ShaderCursor cursor) {
        cursor["ranges"].setBinding(ranges_buffer_.rhi());
        cursor["pairSplats"].setBinding(tileSort_.values.rhi());
        cursor["proj"].setBinding(proj_.rhi());
        cursor["slopes"].setBinding(slopes_.rhi());
        cursor["params"]["polishPlane"].setData(splatCapacity_);
        // The first dome's sky, which a sharp lobe reads per pixel (kSharpMark).
        const bool sky = lights != nullptr && lights->environment();
        cursor["envTexels"].setBinding(sky ? lights->envTexels->rhi() : emptyEnvWords_.rhi());
        cursor["envSun"].setBinding(sky ? lights->envSun->rhi() : emptyEnvSh_.rhi());
        cursor["underColour"].setBinding(under != nullptr ? under->colour.rhi() : placeholderColour_.rhi());
        cursor["underDepth"].setBinding(under != nullptr ? under->depth.rhi() : placeholderDepth_.rhi());
        cursor["colour"].setBinding(targets.colour.rhi());
        cursor["depth"].setBinding(targets.depth.rhi());
        cursor["cryptoIds"].setBinding(cryptoIds_.rhi());
        cursor["underCrypto"].setBinding(underCrypto ? under->cryptoIds.rhi()
                                                     : placeholderCrypto_.rhi());
        cursor["crypto"].setBinding(matte ? targets.crypto.rhi() : placeholderOut_.rhi());
        cursor["trace"].setBinding(traced ? targets.trace.rhi() : placeholderOut_.rhi());
        cursor["slotLift"].setBinding(lifted ? settings.matteLift->rhi() : placeholderCrypto_.rhi());
        cursor["matteOut"].setBinding(lifted ? targets.matte.rhi() : placeholderDepth_.rhi());
        cursor["slotFeatures"].setBinding(featured ? slotFeatures_.rhi() : placeholderCrypto_.rhi());
        cursor["features"].setBinding(featured ? targets.features.rhi() : placeholderOut_.rhi());
        cursor["contribution"].setBinding(settings.contribution != nullptr ? settings.contribution->rhi()
                                                                           : visible_.rhi());
        setFrame(cursor, common);
        cursor["finalColour"].setBinding(settings.finalColour != nullptr ? settings.finalColour->rhi()
                                                                          : placeholderColour_.rhi());
        cursor["liftMask"].setBinding(settings.liftMask != nullptr ? settings.liftMask->rhi()
                                                                  : placeholderDepth_.rhi());
        cursor["params"]["contributionMode"].setData(settings.contribution == nullptr ? 0u
                                                     : settings.contributionMode == 3u
                                                         ? (settings.liftMask != nullptr ? 3u : 0u)
                                                     : settings.contributionMode == 4u
                                                         ? (settings.finalColour != nullptr ? 4u : 0u)
                                                     : settings.contributionMode == 2u && settings.finalColour != nullptr
                                                         ? 2u
                                                         : 1u);
        cursor["params"]["matteHard"].setData(uint32_t{settings.matteHard ? 1u : 0u});
        cursor["params"]["matteThreshold"].setData(settings.matteThreshold);
        cursor["params"]["hasUnder"].setData(uint32_t{under != nullptr ? 1u : 0u});
        cursor["params"]["hasUnderCrypto"].setData(uint32_t{underCrypto ? 1u : 0u});
        cursor["params"]["envBaseSide"].setData(sky ? lights->envBaseSide : 1u);
    });
    if (featured) {
        // The network, once a pixel, on what the walk left it.
        pixelDecode_.dispatch(batch, {settings.width, settings.height, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["latent"].setBinding(pixelWeights_.rhi());
            cursor["visible"].setBinding(visible_.rhi());
            cursor["slotFeatures"].setBinding(slotFeatures_.rhi());
            cursor["features"].setBinding(targets.features.rhi());
            cursor["weights"].setBinding(pixelWeights_.rhi());
            cursor["colour"].setBinding(targets.colour.rhi());
            cursor["decoded"].setBinding(targets.decoded.rhi());
            cursor["params"]["count"].setData(uint32_t{0});
            cursor["params"]["base"].setData(uint32_t{0});
            cursor["params"]["words"].setData(featureWords);
            cursor["params"]["latentStride"].setData(kNeuralStride);
            cursor["params"]["width"].setData(settings.width);
            cursor["params"]["height"].setData(settings.height);
            cursor["params"]["focalX"].setData(static_cast<float>(projection.focalX));
            cursor["params"]["focalY"].setData(static_cast<float>(projection.focalY));
            cursor["params"]["centreX"].setData(static_cast<float>(projection.centreX));
            cursor["params"]["centreY"].setData(static_cast<float>(projection.centreY));
        });
    }
    if (settings.countSplats) {
        // What the panel shows, counted from what the frame already wrote
        // and copied out with the submit the frame makes anyway.
        uint32_t splatSlots = 0;
        for (const SplatInstance& instance : instances) {
            splatSlots += splatSlotsOf(instance);
        }
        ATHENEA_TRY(countFrame(batch, instances, splatSlots, all));
        // Waited for, as only a frame that asks for its counts is: they are
        // that frame's when it returns. A frame in flight waits for nothing:
        // its counts come a frame or two later, as the panel's always may.
        ATHENEA_TRY(counterReadback_.submit(batch, counterWords_, settings.countersTag, !inFlight));
    } else if (!inFlight) {
        ATHENEA_TRY(batch.submit());
    }
    if (inFlight) {
        // The frame's two totals, copied out with its last submit and read
        // when the device has got there: never waited for.
        if (splatCount > 0) {
            batch.encoder()->copyBuffer(frameTotals_.rhi(), 0, visibleTotal_.rhi(), 0, 4);
            batch.encoder()->copyBuffer(frameTotals_.rhi(), 4, totalPairs_.rhi(), 0, 4);
        } else {
            batch.encoder()->clearBuffer(frameTotals_.rhi(), 0, 8);
        }
        batch.markDirty();
        const uint64_t drawn = ++framesInFlight_;
        ATHENEA_TRY(totalsReadback_.submit(batch, frameTotals_, drawn, false));
        std::array<uint32_t, 2> totals{};
        const auto read = totalsReadback_.latest(
            std::span<uint8_t>(reinterpret_cast<uint8_t*>(totals.data()), totals.size() * sizeof(uint32_t)));
        if (read.has_value() && *read > totalsFrame_) {
            totalsFrame_ = *read;
            lastVisible_ = totals[0];
            lastPairs_ = totals[1];
            // MORE PAIRS THAN THE BUFFERS HELD: the emit kept those that
            // fitted, so that frame was drawn short of the rest; the buffers
            // grow for the frames after it. Counted, and said once.
            if (lastPairs_ > pairCapacity_) {
                if (pairOverflows_++ == 0) {
                    log::warn("a splat frame in flight made {} tile pairs where its buffers held {}: drawn "
                                     "short of them once, the buffers grown for the next",
                                     lastPairs_, pairCapacity_);
                }
                ATHENEA_TRY(reservePairs(lastPairs_ + lastPairs_ / 2));
            } else if (lastPairs_ > pairCapacity_ / 4 * 3) {
                // AHEAD OF IT: a frame that came within a quarter of the
                // buffers grows them by half again before one overflows --
                // a camera closing in makes more pairs a frame at a time.
                ATHENEA_TRY(reservePairs(lastPairs_ + lastPairs_ / 2));
            }
        }
        stats.visible = lastVisible_;
        stats.pairs = lastPairs_;
        stats.countsOfFrame = totalsFrame_;
    }
    stats.pairOverflows = pairOverflows_;
    ms = watch.lap();
    if (!ms) return std::move(ms).error();
    stats.blendMs = *ms;
    stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              frameStart)
                        .count();
    stillValid_ = stillAble;
    stillKey_ = stillKey;
    stillVisible_ = visibleCount;
    stillPairs_ = pairs;
    stats.still = still;
    return stats;
}

Result<void> TileRasterizer::facingCube(std::span<const SplatInstance> instances, const RenderSettings& settings) {
    // WHAT THE FACING POINT SEES: every cloud of the frame drawn from it
    // onto the six faces of a cube, the depth where a pixel is first half
    // covered kept -- the back faces included, since standing for a body
    // is what they do at its edge. splat_project.slang's facingFace has the
    // same frames.
    const FlattenSettings& f = settings.flatten->settings;
    const uint32_t size = std::max<uint32_t>(f.facingSize, 16);
    const uint64_t pixels = uint64_t{size} * size;
    if (!facingDepth_.valid() || facingDepth_.bytes() < pixels * 6 * sizeof(float)) {
        auto made = buffer(*device_, pixels * 6, 4, "splat.flatten.facingDepth");
        if (!made) return std::move(made).error();
        facingDepth_ = *made;
    }
    if (!facingGatherMade_) {
        auto gather = gpu::ComputeKernel::create(*library_, "athenea/splat/flatten_facing", "flattenFacingGather");
        if (!gather) return std::move(gather).error();
        facingGather_ = std::move(*gather);
        facingGatherMade_ = true;
    }
    RenderSettings face = settings;
    face.flatten = nullptr;
    face.contribution = nullptr;
    face.finalColour = nullptr;
    face.liftMask = nullptr;
    face.matteLift = nullptr;
    face.still = false;
    face.trace = false;
    face.neuralFeatures = 0;
    face.splatView = 0;
    face.displayBlend = false;
    face.waitForCounts = true;
    face.countSplats = false;
    face.timeStages = false;
    face.cryptomatte = false;
    face.width = size;
    face.height = size;
    face.maxShDegree = 0;
    face.depth = RenderSettings::Depth::Threshold;
    face.depthThreshold = 0.5F;
    const Vec3 point{f.facingPoint[0], f.facingPoint[1], f.facingPoint[2]};
    for (uint32_t k = 0; k < 6; ++k) {
        const uint32_t axis = k / 2;
        const double sign = (k & 1u) == 0 ? 1.0 : -1.0;
        const Vec3 forward{axis == 0 ? sign : 0.0, axis == 1 ? sign : 0.0, axis == 2 ? sign : 0.0};
        const Vec3 up = axis == 1 ? Vec3{0.0, 0.0, 1.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 right{up.y * forward.z - up.z * forward.y, up.z * forward.x - up.x * forward.z,
                         up.x * forward.y - up.y * forward.x};
        Projection projection;
        const std::array<Vec3, 3> rows{right, up, forward};
        for (int r = 0; r < 3; ++r) {
            const Vec3& row = rows[static_cast<size_t>(r)];
            projection.worldToView.at(r, 0) = row.x;
            projection.worldToView.at(r, 1) = row.y;
            projection.worldToView.at(r, 2) = row.z;
            projection.worldToView.at(r, 3) = -(row.x * point.x + row.y * point.y + row.z * point.z);
        }
        projection.focalX = 0.5 * size;   // ninety degrees across
        projection.focalY = 0.5 * size;
        projection.centreX = 0.5 * size;
        projection.centreY = 0.5 * size;
        projection.nearZ = 1.0e-3;
        projection.eyeWorld = point;
        RenderTargets targets;
        ATHENEA_TRY(render(projection, instances, face, targets));
        gpu::CommandBatch batch(*device_);
        facingGather_.dispatch(batch, {static_cast<uint32_t>(pixels), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["faceDepth"].setBinding(targets.depth.rhi());
            cursor["cube"].setBinding(facingDepth_.rhi());
            cursor["params"]["pixels"].setData(static_cast<uint32_t>(pixels));
            cursor["params"]["face"].setData(k);
        });
        ATHENEA_TRY(batch.submit(true));
    }
    return ok();
}

Result<void> TileRasterizer::countFrame(gpu::CommandBatch& batch, std::span<const SplatInstance> instances,
                                        uint32_t splatSlots, uint32_t all) {
    if (!countersMade_) {
        auto clear = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_frame_counters", "splatCountersClear");
        if (!clear) return std::move(clear).error();
        auto count = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_frame_counters", "splatCounters");
        if (!count) return std::move(count).error();
        auto cloud = gpu::ComputeKernel::create(*library_, "athenea/splat/splat_frame_counters", "splatCountersCloud");
        if (!cloud) return std::move(cloud).error();
        auto words = buffer(*device_, SplatCounters::kWords, 4, "splat.counters");
        if (!words) return std::move(words).error();
        auto readback = gpu::AsyncReadback::create(*device_, SplatCounters::kWords * 4, 3, "splat.counters.readback");
        if (!readback) return std::move(readback).error();
        countersClear_ = std::move(*clear);
        counters_ = std::move(*count);
        countersCloud_ = std::move(*cloud);
        counterWords_ = *words;
        counterReadback_ = std::move(*readback);
        countersMade_ = true;
    }
    const uint32_t rows = std::min<uint32_t>(static_cast<uint32_t>(instances.size()), SplatCounters::kMaxClouds);
    const auto bindAll = [&](rhi::ShaderCursor cursor) {
        cursor["visible"].setBinding(visible_.rhi());
        cursor["tilesTouched"].setBinding(tilesTouched_.rhi());
        cursor["depthKeys"].setBinding(depthKeys_.rhi());
        cursor["visibleOffsets"].setBinding(visibleOffsets_.rhi());
        cursor["visibleTotal"].setBinding(visibleTotal_.rhi());
        cursor["touchedOffsets"].setBinding(touchedOffsets_.rhi());
        cursor["touchedTotal"].setBinding(touchedTotal_.rhi());
        cursor["counters"].setBinding(counterWords_.rhi());
    };
    countersClear_.dispatch(batch, {SplatCounters::kWords, 1, 1}, [&](rhi::ShaderCursor cursor) {
        bindAll(cursor);
        cursor["params"]["words"].setData(SplatCounters::kWords);
        cursor["params"]["cloudCount"].setData(rows);
    });
    if (splatSlots > 0) {
        counters_.dispatch(batch, {splatSlots, 1, 1}, [&](rhi::ShaderCursor cursor) {
            bindAll(cursor);
            cursor["params"]["count"].setData(splatSlots);
        });
    }
    uint32_t base = 0;
    for (uint32_t k = 0; k < static_cast<uint32_t>(instances.size()); ++k) {
        const uint32_t count = splatSlotsOf(instances[k]);
        if (k < rows && count > 0) {
            countersCloud_.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
                bindAll(cursor);
                cursor["params"]["base"].setData(base);
                cursor["params"]["cloudCount"].setData(count);
                cursor["params"]["all"].setData(all);
                cursor["params"]["index"].setData(k);
            });
        }
        base += count;
    }
    return ok();
}

std::optional<SplatCounters> TileRasterizer::latestCounters() {
    if (!countersMade_) {
        return std::nullopt;
    }
    std::array<uint32_t, SplatCounters::kWords> words{};
    const auto tag = counterReadback_.latest(
        std::span<uint8_t>(reinterpret_cast<uint8_t*>(words.data()), words.size() * sizeof(uint32_t)));
    if (!tag) {
        return std::nullopt;
    }
    SplatCounters out;
    out.tag = *tag;
    out.slots = words[0];
    out.visible = words[1];
    out.pairs = words[2];
    out.maxTiles = words[3];
    for (uint32_t k = 0; k < SplatCounters::Reasons; ++k) {
        out.culled[k] = words[4 + k];
    }
    const uint32_t rows = std::min(words[12], SplatCounters::kMaxClouds);
    out.clouds.resize(rows);
    for (uint32_t k = 0; k < rows; ++k) {
        out.clouds[k] = {words[16 + 2 * k], words[17 + 2 * k]};
    }
    return out;
}

}   // namespace athenea::render
