// Copyright (c) 2026 jesus luque.
#include "athenea/light/LightTable.h"

#include <algorithm>
#include <array>

#include <functional>

#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/ShaderLibrary.h"

#include <cmath>
#include <cstring>
#include <vector>

#include "athenea/gpu/Device.h"
#include "athenea/material/TextureStore.h"

namespace athenea::light {

Result<LightTable> LightTable::create(gpu::ShaderLibrary& library) {
    gpu::Device& device = library.device();
    LightTable table;
    table.device_ = &device;
    auto prefix = gpu::ComputeKernel::create(library, "athenea/light/light_prefix", "lightPrefix");
    if (!prefix) return std::move(prefix).error();
    auto iesPrepare = gpu::ComputeKernel::create(library, "athenea/light/ies_prepare", "iesPrepare");
    if (!iesPrepare) return std::move(iesPrepare).error();
    auto instances = gpu::ComputeKernel::create(library, "athenea/light/light_instances", "lightInstances");
    if (!instances) return std::move(instances).error();
    const auto make = [&](std::optional<gpu::ComputeKernel>& into, const char* module, const char* entry) -> Result<void> {
        auto kernel = gpu::ComputeKernel::create(library, module, entry);
        if (!kernel) return std::move(kernel).error();
        into.emplace(std::move(*kernel));
        return ok();
    };
    LightTable bvhKernels;
    ATHENEA_TRY(make(bvhKernels.bvhLeaves_, "athenea/light/light_bvh_build", "lightLeaves"));
    ATHENEA_TRY(make(bvhKernels.bvhPack_, "athenea/light/light_bvh_build", "lightPack"));
    ATHENEA_TRY(make(bvhKernels.bvhParents_, "athenea/light/light_bvh_build", "lightParents"));
    ATHENEA_TRY(make(bvhKernels.bvhSettle_, "athenea/light/light_bvh_build", "lightSettle"));
    ATHENEA_TRY(make(bvhKernels.bvhUnbounded_, "athenea/light/light_bvh_build", "lightUnbounded"));
    ATHENEA_TRY(make(bvhKernels.bvhLeafIndices_, "athenea/light/light_bvh_build", "lightLeafIndices"));
    ATHENEA_TRY(make(bvhKernels.hierarchy_, "athenea/rt/bvh_hierarchy", "bvhHierarchy"));
    ATHENEA_TRY(make(bvhKernels.refit_, "athenea/rt/bvh_refit", "bvhRefit"));
    ATHENEA_TRY(make(bvhKernels.countNonzero_, "athenea/reference/count_nonzero", "countNonzero"));
    ATHENEA_TRY(make(bvhKernels.boundsChunks_, "athenea/scene/bounds_chunks", "boundsChunks"));
    ATHENEA_TRY(make(bvhKernels.boundsReduce_, "athenea/scene/bounds_reduce", "boundsReduce"));
    auto sort = gpu::RadixSort::create(library);
    if (!sort) return std::move(sort).error();
    bvhKernels.sort_.emplace(std::move(*sort));
    table.prefix_.emplace(std::move(*prefix));
    table.iesPrepare_.emplace(std::move(*iesPrepare));
    table.instances_.emplace(std::move(*instances));
    ATHENEA_TRY(make(table.instancesMotion_, "athenea/light/light_instances", "lightInstancesMotion"));
    ATHENEA_TRY(make(table.cdfRows_, "athenea/light/dome_cdf", "domeCdfRows"));
    ATHENEA_TRY(make(table.cdfMarginal_, "athenea/light/dome_cdf", "domeCdfMarginal"));
    table.bvhLeaves_ = std::move(bvhKernels.bvhLeaves_);
    table.bvhPack_ = std::move(bvhKernels.bvhPack_);
    table.bvhParents_ = std::move(bvhKernels.bvhParents_);
    table.bvhSettle_ = std::move(bvhKernels.bvhSettle_);
    table.bvhUnbounded_ = std::move(bvhKernels.bvhUnbounded_);
    table.bvhLeafIndices_ = std::move(bvhKernels.bvhLeafIndices_);
    table.hierarchy_ = std::move(bvhKernels.hierarchy_);
    table.refit_ = std::move(bvhKernels.refit_);
    table.countNonzero_ = std::move(bvhKernels.countNonzero_);
    table.boundsChunks_ = std::move(bvhKernels.boundsChunks_);
    table.boundsReduce_ = std::move(bvhKernels.boundsReduce_);
    table.sort_ = std::move(bvhKernels.sort_);
    return table;
}

LightRecord LightTable::recordOf(const Light& light) {
    LightRecord record;
    record.kind = static_cast<uint32_t>(light.kind);
    record.flags = (light.shadow ? kLightShadow : 0u) | (light.normalize ? kLightNormalize : 0u) |
                   (light.enableTemperature ? kLightTemperature : 0u) | (light.iesNormalize ? kLightIesNormalize : 0u);
    record.iesAngleScale = light.iesAngleScale;
    switch (light.kind) {
        case LightKind::Distant:
            record.sizeX = light.angle;
            break;
        case LightKind::Sphere:
        case LightKind::Disk:
            record.sizeX = light.radius;
            break;
        case LightKind::Rect:
            record.sizeX = light.width;
            record.sizeY = light.height;
            break;
        case LightKind::Cylinder:
            record.sizeX = light.radius;
            record.sizeY = light.length;
            break;
        case LightKind::Dome:
            break;
    }
    for (int c = 0; c < 3; ++c) {
        record.colour[c] = light.colour[c] * light.intensity;
    }
    record.exposure = light.exposure;
    record.temperature = light.temperature;
    // A cone of a half angle at or above a right angle shapes nothing.
    const bool shaped = light.coneAngle > 0.0F && light.coneAngle < 3.14159265358979F / 2.0F;
    record.coneCos = shaped ? std::cos(light.coneAngle) : -1.0F;
    record.coneSoftness = light.coneSoftness;
    record.texture = light.textureId;
    record.sampler = light.sampler;
    record.group = light.groupIndex;
    record.lightCategory = light.lightCategory;
    record.shadowCategory = light.shadowCategory;
    for (size_t c = 0; c < 3; ++c) {
        record.shadowColour[c] = light.shadowColour[c];
    }
    record.shadowDistance = light.shadowDistance;
    record.shadowFalloff = light.shadowFalloff;
    record.shadowFalloffGamma = light.shadowFalloffGamma;
    const std::array<float, 12> rows = light.lightToWorld.rows3x4();
    for (size_t k = 0; k < rows.size(); ++k) {
        record.rows[k] = rows[k];
    }
    return record;
}

/// What a light is worth to a frame: its emission times what it emits over.
Result<void> LightTable::set(std::span<const Light> lights, float sceneRadius) {
    std::vector<LightRecord> records;
    records.reserve(lights.size() + 1);
    shadows_ = false;
    domes_ = false;
    // The frame's IES profiles, each once, concatenated into one values
    // buffer: angle lists and candela tables as authored.
    struct Expansion {
        uint32_t           base;
        uint32_t           count;
        const gpu::Buffer* rows;
        const gpu::Buffer* rowsStart;   ///< the chain at the shutter's samples; null: it stands
        const gpu::Buffer* rowsEnd;
    };
    std::vector<Expansion> expansions;
    std::vector<const io::IesProfile*> profiles;
    std::vector<IesRecord> iesRecords;
    std::vector<float> iesValues;
    for (const Light& light : lights) {
        LightRecord record = recordOf(light);
        if (light.ies && !light.ies->vertical.empty() && !light.ies->candela.empty()) {
            size_t row = 0;
            for (; row < profiles.size(); ++row) {
                if (profiles[row] == light.ies.get()) break;
            }
            if (row == profiles.size()) {
                const io::IesProfile& p = *light.ies;
                IesRecord ies;
                ies.verticalOffset = static_cast<uint32_t>(iesValues.size());
                ies.verticalCount = static_cast<uint32_t>(p.vertical.size());
                iesValues.insert(iesValues.end(), p.vertical.begin(), p.vertical.end());
                ies.horizontalOffset = static_cast<uint32_t>(iesValues.size());
                ies.horizontalCount = static_cast<uint32_t>(p.horizontal.size());
                iesValues.insert(iesValues.end(), p.horizontal.begin(), p.horizontal.end());
                ies.candelaOffset = static_cast<uint32_t>(iesValues.size());
                iesValues.insert(iesValues.end(), p.candela.begin(), p.candela.end());
                ies.photometricType = p.photometricType;
                ies.multiplier = p.multiplier;
                profiles.push_back(light.ies.get());
                iesRecords.push_back(ies);
            }
            record.ies = static_cast<uint32_t>(row);
        }
        if (light.instanceRows != nullptr && light.instanceCount > 0) {
            // Once per instance; the placements are the device's to write.
            expansions.push_back({static_cast<uint32_t>(records.size()), light.instanceCount, light.instanceRows,
                                  light.instanceRowsStart, light.instanceRowsEnd});
            records.insert(records.end(), light.instanceCount, record);
        } else {
            records.push_back(record);
        }
        shadows_ = shadows_ || light.shadow;
        domes_ = domes_ || light.kind == LightKind::Dome;
    }
    // The mesh lights' region comes first in the words buffer (reserveMesh):
    // every offset into the buffer written here is past it. It grows and
    // never shrinks, so a frame whose emitters went out keeps its capacity.
    const uint32_t region = meshWanted_ > meshWords_ ? meshWanted_ + meshWanted_ / 4 : meshWords_;
    for (IesRecord& ies : iesRecords) {
        ies.verticalOffset += region;
        ies.horizontalOffset += region;
        ies.candelaOffset += region;
    }
    iesCount_ = static_cast<uint32_t>(iesRecords.size());
    if (iesRecords.empty()) {
        iesRecords.emplace_back();   // a buffer to bind, which nothing reads
    }
    // The tree over the bounded lights, the list of the unbounded: which is
    // which is the record's kind, bookkeeping. The nodes go after the IES
    // values in the same buffer, sixteen floats each.
    std::vector<uint32_t> bounded;
    std::vector<uint32_t> unbounded;
    for (uint32_t k = 0; k < records.size(); ++k) {
        if (lights.empty()) break;
        const uint32_t kind = records[k].kind;
        const bool isUnbounded = kind == static_cast<uint32_t>(LightKind::Distant) ||
                                 kind == static_cast<uint32_t>(LightKind::Dome);
        (isUnbounded ? unbounded : bounded).push_back(k);
    }
    nodeBase_ = region + static_cast<uint32_t>(iesValues.size());
    const uint32_t nodeCount = (bounded.empty() ? 0u : 2u * static_cast<uint32_t>(bounded.size()) - 1u) +
                               static_cast<uint32_t>(unbounded.size());
    iesValues.resize(iesValues.size() + size_t{nodeCount} * 16, 0.0F);
    // Moving lights, after the nodes: for every record its rows at the two
    // shutter samples and their times -- a still record's times equal, which
    // is how the path tracer tells it stands. Only where something moves.
    // An instanced light's copies hold the prototype's rows here, which a
    // kernel places by the chain at each sample, as the frame's records are.
    anyMoves_ = std::any_of(lights.begin(), lights.end(), [](const Light& l) { return l.movesUnderShutter(); });
    motionBase_ = 0;
    struct MotionExpansion {
        uint32_t           at;        ///< the first copy's floats
        uint32_t           count;
        const gpu::Buffer* rowsStart;
        const gpu::Buffer* rowsEnd;
    };
    std::vector<MotionExpansion> motionExpansions;
    if (anyMoves_) {
        motionBase_ = region + static_cast<uint32_t>(iesValues.size());
        for (const Light& light : lights) {
            const bool instanced = light.instanceRows != nullptr && light.instanceCount > 0;
            const uint32_t copies = instanced ? light.instanceCount : 1u;
            const bool moving = light.movesUnderShutter();
            const bool chainMoves = instanced && light.instanceRowsStart != nullptr && light.instanceRowsEnd != nullptr;
            const std::array<float, 12> start = (light.moves ? light.lightToWorldStart : light.lightToWorld).rows3x4();
            const std::array<float, 12> end = (light.moves ? light.lightToWorldEnd : light.lightToWorld).rows3x4();
            // The chain's times where the chain moves, as a mesh's; else the light's.
            const float t0 = !moving ? 0.0F : chainMoves ? light.instanceTimeStart : light.timeStart;
            const float t1 = !moving ? 0.0F : chainMoves ? light.instanceTimeEnd : light.timeEnd;
            if (instanced && moving) {
                motionExpansions.push_back({region + static_cast<uint32_t>(iesValues.size()), copies,
                                            chainMoves ? light.instanceRowsStart : light.instanceRows,
                                            chainMoves ? light.instanceRowsEnd : light.instanceRows});
            }
            for (uint32_t c = 0; c < copies; ++c) {
                iesValues.insert(iesValues.end(), start.begin(), start.end());
                iesValues.insert(iesValues.end(), end.begin(), end.end());
                iesValues.push_back(t0);
                iesValues.push_back(t1);
            }
        }
    }
    // A DOME'S IMAGE AS A DISTRIBUTION, after everything else in the values
    // buffer: room for each image once, whichever domes share it, and the
    // records told where. How big is bookkeeping -- the image's size, the
    // level -- and the sums themselves are the device's (dome_cdf.slang).
    struct CdfBuild {
        uint32_t texture;
        uint32_t base;
        uint32_t level;
        uint32_t width;
        uint32_t height;
    };
    std::vector<CdfBuild> cdfBuilds;
    if (textures_ != nullptr) {
        for (LightRecord& record : records) {
            if (record.kind != static_cast<uint32_t>(LightKind::Dome) || record.texture >= textures_->count()) {
                continue;
            }
            const material::TextureInfo& info = textures_->info(record.texture);
            if (!info.loaded || info.udim || info.width == 0 || info.height == 0) {
                continue;
            }
            const auto same = std::find_if(cdfBuilds.begin(), cdfBuilds.end(),
                                           [&](const CdfBuild& b) { return b.texture == record.texture; });
            if (same != cdfBuilds.end()) {
                record.cdf = same->base;
                continue;
            }
            // Past the mesh lights' region, as every offset into the buffer.
            CdfBuild build{record.texture, region + static_cast<uint32_t>(iesValues.size()), 0, info.width,
                           info.height};
            while (build.width > kDomeCdfWidth) {
                ++build.level;
                build.width = std::max(info.width >> build.level, 1u);
            }
            build.height = std::max(info.height >> build.level, 1u);
            iesValues.resize(iesValues.size() + 5 + build.height + size_t{build.height} * (build.width + 1), 0.0F);
            record.cdf = build.base;
            cdfBuilds.push_back(build);
        }
    }
    if (iesValues.empty()) {
        iesValues.push_back(0.0F);
    }
    if (records.empty()) {
        records.emplace_back();   // a buffer to bind, which nothing reads
    }
    count_ = static_cast<uint32_t>(records.size()) - (lights.empty() ? 1u : 0u);
    // WHETHER ANYTHING CHANGED, for what a frame keeps between frames
    // (`revision`): the records as authored, the values beside them and the
    // reach the shares are measured against, compared as bytes. Lights the
    // device places or moves are new every frame.
    const bool placed = !expansions.empty() || !motionExpansions.empty() || anyMoves_;
    const bool same = !placed && region == meshWords_ && records.size() == lastRecords_.size() &&
                      iesValues.size() == lastValues_.size() && sceneRadius == lastRadius_ &&
                      std::memcmp(records.data(), lastRecords_.data(), records.size() * sizeof(LightRecord)) == 0 &&
                      std::memcmp(iesValues.data(), lastValues_.data(), iesValues.size() * sizeof(float)) == 0;
    if (!same) {
        ++revision_;
        lastRecords_ = records;
        lastValues_ = iesValues;
        lastRadius_ = sceneRadius;
    } else if (records_.valid() && iesValues_.valid()) {
        // The same lights as the last frame's: their table, its shares and
        // its tree are on the device already, and nothing goes up or is
        // built again -- a frame used to rebuild them all, a dozen waits.
        return ok();
    }
    {
        auto madeRecords = gpu::Buffer::fromSpan<IesRecord>(*device_, iesRecords, "lights.ies.records");
        if (!madeRecords) return std::move(madeRecords).error();
        iesRecords_ = std::move(*madeRecords);
        if (region != meshWords_) {
            meshWords_ = region;
            ++meshGeneration_;
            iesValues_ = gpu::Buffer();   // the region is made anew below, empty
        }
        ATHENEA_TRY(uploadWords(iesValues));
    }
    if (iesCount_ > 0) {
        // Each profile's power -- its intensity integrated over the sphere,
        // over the patches it defines -- is a statistic, so a kernel's.
        gpu::CommandBatch batch(*device_);
        iesPrepare_->dispatch(batch, {iesCount_, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["iesRecords"].setBinding(iesRecords_.rhi());
            cursor["iesValues"].setBinding(iesValues_.rhi());
            cursor["iesCount"].setData(iesCount_);
        });
        ATHENEA_TRY(batch.submit(true));
    }
    if (!cdfBuilds.empty()) {
        gpu::CommandBatch batch(*device_);
        for (const CdfBuild& b : cdfBuilds) {
            const auto bindCdf = [&](rhi::ShaderCursor cursor) {
                textures_->bind(cursor["gTextures"]);
                cursor["cdfValues"].setBinding(iesValues_.rhi());
                cursor["cdfBase"].setData(b.base);
                cursor["cdfTexture"].setData(b.texture);
                cursor["cdfLevel"].setData(b.level);
                cursor["cdfWidth"].setData(b.width);
                cursor["cdfHeight"].setData(b.height);
            };
            cdfRows_->dispatch(batch, {b.height, 1, 1}, bindCdf);
            cdfMarginal_->dispatch(batch, {1, 1, 1}, bindCdf);
        }
        ATHENEA_TRY(batch.submit(true));
    }
    if (!motionExpansions.empty()) {
        gpu::CommandBatch batch(*device_);
        for (const MotionExpansion& e : motionExpansions) {
            instancesMotion_->dispatch(batch, {e.count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["motionValues"].setBinding(iesValues_.rhi());
                cursor["chainRowsStart"].setBinding(e.rowsStart->rhi());
                cursor["chainRowsEnd"].setBinding(e.rowsEnd->rhi());
                cursor["motionAt"].setData(e.at);
                cursor["count"].setData(e.count);
            });
        }
        ATHENEA_TRY(batch.submit(true));
    }
    if (records.size() > capacity_ || !records_.valid()) {
        auto made = gpu::Buffer::fromSpan<LightRecord>(*device_, records, "lights.records");
        if (!made) return std::move(made).error();
        records_ = std::move(*made);
        capacity_ = static_cast<uint32_t>(records.size());
    } else if (!records_.write(*device_, 0, records.size() * sizeof(LightRecord), records.data())) {
        return Error(ErrorCode::DeviceFailure, "lights: cannot upload the frame's records");
    }
    // Each light's share of the frame's power, accumulated on the device:
    // the host uploads what was authored and computes nothing on it. Before
    // that, an instanced light's copies are placed.
    if (count_ > 0) {
        gpu::CommandBatch batch(*device_);
        for (const Expansion& e : expansions) {
            instances_->dispatch(batch, {e.count, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["records"].setBinding(records_.rhi());
                cursor["chainRows"].setBinding(e.rows->rhi());
                cursor["base"].setData(e.base);
                cursor["count"].setData(e.count);
            });
        }
        prefix_->dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["records"].setBinding(records_.rhi());
            cursor["count"].setData(count_);
            cursor["sceneRadius"].setData(std::max(sceneRadius, 1.0e-6F));
        });
        ATHENEA_TRY(batch.submit(true));
    }
    return buildBvh(bounded, unbounded);
}

/// The words after the mesh region, uploaded: written in place where the
/// buffer holds them, else into a buffer made for both whose region is
/// copied over on the device -- what the mesh lights wrote there stays.
Result<void> LightTable::uploadWords(const std::vector<float>& head) {
    const uint64_t regionBytes = uint64_t{meshWords_} * sizeof(float);
    const uint64_t bytes = regionBytes + head.size() * sizeof(float);
    if (iesValues_.valid() && iesValues_.bytes() >= bytes) {
        if (!iesValues_.write(*device_, regionBytes, head.size() * sizeof(float), head.data())) {
            return Error(ErrorCode::DeviceFailure, "lights: cannot upload the light words");
        }
        return ok();
    }
    std::vector<float> all(size_t{meshWords_} + head.size(), 0.0F);
    std::copy(head.begin(), head.end(), all.begin() + meshWords_);
    auto made = gpu::Buffer::fromSpan<float>(*device_, all, "lights.ies.values");
    if (!made) return std::move(made).error();
    if (iesValues_.valid() && meshWords_ > 0) {
        gpu::CommandBatch batch(*device_);
        batch.encoder()->copyBuffer(made->rhi(), 0, iesValues_.rhi(), 0, regionBytes);
        batch.markDirty();
        ATHENEA_TRY(batch.submit(true));
    }
    iesValues_ = std::move(*made);
    return ok();
}

Result<void> LightTable::buildBvh(const std::vector<uint32_t>& bounded, const std::vector<uint32_t>& unbounded) {
    gpu::Device& device = *device_;
    const uint32_t n = static_cast<uint32_t>(bounded.size());
    treeNodes_ = n > 0 ? 2 * n - 1 : 0;
    unbounded_ = static_cast<uint32_t>(unbounded.size());
    const auto buffer = [&](uint64_t count, uint32_t element, const char* label) -> Result<gpu::Buffer> {
        gpu::BufferDesc desc;
        desc.bytes = std::max<uint64_t>(count, 1) * element;
        desc.elementBytes = element;
        desc.label = label;
        return gpu::Buffer::create(device, desc);
    };
    if (treeNodes_ + unbounded_ == 0) {
        return ok();
    }
    const auto bvhParams = [&](rhi::ShaderCursor p, uint32_t count, const float* lo, const float* hi) {
        p["count"].setData(count);
        p["nodeBase"].setData(uint32_t{0});
        p["leafBase"].setData(uint32_t{0});
        p["boundsLoX"].setData(lo[0]);
        p["boundsLoY"].setData(lo[1]);
        p["boundsLoZ"].setData(lo[2]);
        p["boundsHiX"].setData(hi[0]);
        p["boundsHiY"].setData(hi[1]);
        p["boundsHiZ"].setData(hi[2]);
    };
    const float zero[3] = {0.0F, 0.0F, 0.0F};
    if (n > 0) {
        auto leafLights = gpu::Buffer::fromSpan<uint32_t>(device, bounded, "lights.bvh.leaves");
        if (!leafLights) return std::move(leafLights).error();
        auto leafBoxes = buffer(uint64_t{n} * 2, 16, "lights.bvh.leafBoxes");
        if (!leafBoxes) return std::move(leafBoxes).error();
        gpu::SortBuffers sorting;
        for (auto [into, label] : {std::pair{&sorting.keysLo, "lights.bvh.keys"}, std::pair{&sorting.values, "lights.bvh.order"},
                                   std::pair{&sorting.scratchKeysLo, "lights.bvh.keys2"},
                                   std::pair{&sorting.scratchValues, "lights.bvh.order2"}}) {
            auto made = buffer(n, 4, label);
            if (!made) return std::move(made).error();
            *into = std::move(*made);
        }
        // The lights' boxes, then their bounds (a kernel's), for the Morton codes.
        {
            gpu::CommandBatch batch(device);
            bvhLeaves_->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["lights"].setBinding(records_.rhi());
                cursor["leafLights"].setBinding(leafLights->rhi());
                cursor["leafBoxes"].setBinding(leafBoxes->rhi());
                cursor["mortonKeys"].setBinding(sorting.keysLo.rhi());
                cursor["mortonValues"].setBinding(sorting.values.rhi());
                bvhParams(cursor["params"], n, zero, zero);
            });
            ATHENEA_TRY(batch.submit(true));
        }
        float box[8] = {};
        {
            constexpr uint32_t kChunk = 4096;
            const uint32_t points = n * 2;
            const uint32_t chunks = (points + kChunk - 1) / kChunk;
            auto extents = buffer(uint64_t{chunks} * 2, 16, "lights.bvh.extents");
            if (!extents) return std::move(extents).error();
            auto result = buffer(2, 16, "lights.bvh.bounds");
            if (!result) return std::move(result).error();
            gpu::CommandBatch batch(device);
            const auto params = [&](rhi::ShaderCursor cursor) {
                cursor["params"]["count"].setData(points);
                cursor["params"]["chunkSize"].setData(kChunk);
                cursor["params"]["chunkCount"].setData(chunks);
            };
            boundsChunks_->dispatch(batch, {chunks, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["positions"].setBinding(leafBoxes->rhi());
                cursor["extents"].setBinding(extents->rhi());
                params(cursor);
            });
            boundsReduce_->dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["extents"].setBinding(extents->rhi());
                cursor["result"].setBinding(result->rhi());
                params(cursor);
            });
            ATHENEA_TRY(batch.submit(true));
            ATHENEA_TRY(result->read(device, 0, sizeof(box), box));
        }
        // The codes again within the bounds, sorted, and the hierarchy over them.
        auto boxes = buffer(uint64_t{std::max(n, 2u) - 1} * 2, 16, "lights.bvh.boxes");
        if (!boxes) return std::move(boxes).error();
        auto children = buffer(uint64_t{std::max(n, 2u) - 1} * 2, 4, "lights.bvh.children");
        if (!children) return std::move(children).error();
        auto leaves = buffer(n, 4, "lights.bvh.leafOrder");
        if (!leaves) return std::move(leaves).error();
        auto changed = buffer(std::max(n, 2u) - 1, 4, "lights.bvh.changed");
        if (!changed) return std::move(changed).error();
        auto changedCount = buffer(1, 4, "lights.bvh.changedCount");
        if (!changedCount) return std::move(changedCount).error();
        {
            gpu::CommandBatch batch(device);
            bvhLeaves_->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["lights"].setBinding(records_.rhi());
                cursor["leafLights"].setBinding(leafLights->rhi());
                cursor["leafBoxes"].setBinding(leafBoxes->rhi());
                cursor["mortonKeys"].setBinding(sorting.keysLo.rhi());
                cursor["mortonValues"].setBinding(sorting.values.rhi());
                bvhParams(cursor["params"], n, box, box + 4);
            });
            ATHENEA_TRY(sort_->sort(batch, sorting, n, 30));
            hierarchy_->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["sortedKeys"].setBinding(sorting.keysLo.rhi());
                cursor["sortedValues"].setBinding(sorting.values.rhi());
                cursor["children"].setBinding(children->rhi());
                cursor["leaves"].setBinding(leaves->rhi());
                bvhParams(cursor["params"], n, box, box + 4);
            });
            ATHENEA_TRY(batch.submit(true));
        }
        // Boxes settled up the tree, then the nodes, then power and cones.
        const auto settle = [&](const std::optional<gpu::ComputeKernel>& kernel,
                                const std::function<void(rhi::ShaderCursor)>& bind) -> Result<void> {
            if (n < 2) return ok();
            for (uint32_t passes = 0; passes < 256; passes += 8) {
                gpu::CommandBatch batch(device);
                for (uint32_t k = 0; k < 8; ++k) {
                    kernel->dispatch(batch, {n - 1, 1, 1}, bind);
                }
                countNonzero_->dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
                    cursor["values"].setBinding(changed->rhi());
                    cursor["total"].setBinding(changedCount->rhi());
                    cursor["params"]["count"].setData(n - 1);
                });
                ATHENEA_TRY(batch.submit(true));
                uint32_t still = 0;
                ATHENEA_TRY(changedCount->read(device, 0, sizeof(still), &still));
                if (still == 0) return ok();
            }
            return Error(ErrorCode::InternalError, "light BVH did not settle");
        };
        ATHENEA_TRY(settle(refit_, [&](rhi::ShaderCursor cursor) {
            cursor["leafBoxes"].setBinding(leafBoxes->rhi());
            cursor["children"].setBinding(children->rhi());
            cursor["leaves"].setBinding(leaves->rhi());
            cursor["boxes"].setBinding(boxes->rhi());
            cursor["changed"].setBinding(changed->rhi());
            bvhParams(cursor["params"], n, box, box + 4);
        }));
        {
            gpu::CommandBatch batch(device);
            const auto bindPack = [&](rhi::ShaderCursor cursor) {
                cursor["lights"].setBinding(records_.rhi());
                cursor["records"].setBinding(records_.rhi());
                cursor["leafLights"].setBinding(leafLights->rhi());
                cursor["boxes"].setBinding(boxes->rhi());
                cursor["children"].setBinding(children->rhi());
                cursor["leaves"].setBinding(leaves->rhi());
                cursor["nodeValues"].setBinding(iesValues_.rhi());
                cursor["nodeBase"].setData(nodeBase_);
                cursor["changed"].setBinding(changed->rhi());
                bvhParams(cursor["params"], n, box, box + 4);
            };
            bvhPack_->dispatch(batch, {treeNodes_, 1, 1}, bindPack);
            bvhParents_->dispatch(batch, {std::max(n, 2u) - 1, 1, 1}, bindPack);
            bvhLeafIndices_->dispatch(batch, {n, 1, 1}, bindPack);
            ATHENEA_TRY(batch.submit(true));
        }
        ATHENEA_TRY(settle(bvhSettle_, [&](rhi::ShaderCursor cursor) {
            cursor["nodeValues"].setBinding(iesValues_.rhi());
            cursor["nodeBase"].setData(nodeBase_);
            cursor["changed"].setBinding(changed->rhi());
            bvhParams(cursor["params"], n, box, box + 4);
        }));
    }
    if (unbounded_ > 0) {
        auto list = gpu::Buffer::fromSpan<uint32_t>(device, unbounded, "lights.bvh.unbounded");
        if (!list) return std::move(list).error();
        gpu::CommandBatch batch(device);
        bvhUnbounded_->dispatch(batch, {unbounded_, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["records"].setBinding(records_.rhi());
            cursor["unboundedLights"].setBinding(list->rhi());
            cursor["nodeValues"].setBinding(iesValues_.rhi());
            cursor["nodeBase"].setData(nodeBase_);
            cursor["treeNodeCount"].setData(treeNodes_);
            bvhParams(cursor["params"], unbounded_, zero, zero);
        });
        ATHENEA_TRY(batch.submit(true));
    }
    return ok();
}

void LightTable::bind(rhi::ShaderCursor cursor) const {
    cursor["lights"].setBinding(records_.rhi());
    cursor["lightCount"].setData(count_);
    // The tree's uniforms only where a kernel declares them: a kernel that
    // samples lights by power alone has none.
    if (const rhi::ShaderCursor base = cursor["lightNodeBase"]; base.isValid()) {
        base.setData(nodeBase_);
        cursor["lightTreeNodes"].setData(treeNodes_);
        cursor["lightUnboundedCount"].setData(unbounded_);
    }
    // Moving lights' samples, where a kernel follows them.
    if (const rhi::ShaderCursor motion = cursor["lightMotionBase"]; motion.isValid()) {
        motion.setData(anyMoves_ ? motionBase_ : uint32_t{0});
    }
    // The mesh lights' region, where a kernel reads it: 0 says there is none
    // and nothing in front of the IES values is the mesh lights'.
    if (const rhi::ShaderCursor mesh = cursor["meshLightWords"]; mesh.isValid()) {
        mesh.setData(meshWords_);
    }
    cursor["iesRecords"].setBinding(iesRecords_.rhi());
    cursor["iesValues"].setBinding(iesValues_.rhi());
}

}   // namespace athenea::light
