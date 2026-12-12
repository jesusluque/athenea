// Copyright (c) 2026 jesus luque.
#include "athenea/geom/Mesh.h"

#include <algorithm>
#include <bit>

#include "athenea/core/Log.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"

namespace athenea::geom {
namespace {

Result<gpu::Buffer> deviceBuffer(gpu::Device& device, uint64_t count, uint32_t element, const char* label) {
    gpu::BufferDesc desc;
    desc.bytes = std::max<uint64_t>(count, 1) * element;
    desc.elementBytes = element;
    desc.label = label;
    return gpu::Buffer::create(device, desc);
}

/// An int array's bytes into a device buffer (one word per int).
Result<gpu::Buffer> intBuffer(gpu::Device& device, std::span<const int32_t> values, const char* label) {
    auto made = deviceBuffer(device, values.size(), 4, label);
    if (!made) return std::move(made).error();
    if (!values.empty()) {
        ATHENEA_TRY(made->write(device, 0, values.size_bytes(), values.data()));
    }
    return made;
}

}   // namespace

Result<MeshBuilder> MeshBuilder::create(gpu::ShaderLibrary& library) {
    MeshBuilder b;
    b.device_ = &library.device();
    auto prefix = gpu::PrefixSum::create(library);
    if (!prefix) return std::move(prefix).error();
    b.prefix_ = std::move(*prefix);
    auto sort = gpu::RadixSort::create(library);
    if (!sort) return std::move(sort).error();
    b.sort_ = std::move(*sort);
    const auto make = [&](gpu::ComputeKernel& into, const char* module, const char* entry) -> Result<void> {
        auto kernel = gpu::ComputeKernel::create(library, module, entry);
        if (!kernel) return std::move(kernel).error();
        into = std::move(*kernel);
        return ok();
    };
    ATHENEA_TRY(make(b.points_, "athenea/geom/mesh_topology", "meshPoints"));
    ATHENEA_TRY(make(b.holes_, "athenea/geom/mesh_topology", "meshHoles"));
    ATHENEA_TRY(make(b.faceCounts_, "athenea/geom/mesh_topology", "meshFaceCounts"));
    ATHENEA_TRY(make(b.triangulate_, "athenea/geom/mesh_topology", "meshTriangulate"));
    ATHENEA_TRY(make(b.cornerKeys_, "athenea/geom/mesh_normals", "cornerKeys"));
    ATHENEA_TRY(make(b.clearRuns_, "athenea/geom/mesh_normals", "clearRuns"));
    ATHENEA_TRY(make(b.pointRuns_, "athenea/geom/mesh_normals", "pointRuns"));
    ATHENEA_TRY(make(b.pointNormals_, "athenea/geom/mesh_normals", "pointNormals"));
    ATHENEA_TRY(make(b.boundsChunks_, "athenea/scene/bounds_chunks", "boundsChunks"));
    ATHENEA_TRY(make(b.boundsReduce_, "athenea/scene/bounds_reduce", "boundsReduce"));
    ATHENEA_TRY(make(b.expand_, "athenea/geom/primvar_expand", "primvarExpand"));
    ATHENEA_TRY(make(b.subsetClear_, "athenea/geom/mesh_subsets", "subsetClear"));
    ATHENEA_TRY(make(b.subsetScatter_, "athenea/geom/mesh_subsets", "subsetScatter"));
    ATHENEA_TRY(make(b.subsetTriangles_, "athenea/geom/mesh_subsets", "subsetTriangles"));
    return b;
}

Result<GpuMesh> MeshBuilder::build(const MeshInput& in) {
    gpu::Device& device = *device_;
    GpuMesh mesh;
    mesh.topology = in.topology;
    mesh.source = in.source;
    mesh.points = in.devicePositions != nullptr ? in.devicePoints : static_cast<uint32_t>(in.points.values() / 3);
    mesh.faces = static_cast<uint32_t>(in.faceVertexCounts.size());
    const uint32_t indexCount = static_cast<uint32_t>(in.faceVertexIndices.size());
    const uint32_t holeCount = static_cast<uint32_t>(in.holeIndices.size());
    if (mesh.points == 0) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': a mesh without points", in.source);
    }
    // ONE BATCH A MESH. Every step records into it, and it is submitted where
    // something is read back -- the totals, the bounds -- and at the end. A
    // batch a step was nine command buffers a mesh, and a stage of 11,520
    // small meshes (a twin's display, a prim a pixel) spent 31 s of its first
    // frame making and committing them.
    gpu::CommandBatch recorded(device);

    // Points.
    if (in.devicePositions != nullptr) {
        auto positions = deviceBuffer(device, mesh.points, 16, "mesh.positions");
        if (!positions) return std::move(positions).error();
        mesh.positions = std::move(*positions);
        gpu::CommandBatch& batch = recorded;
        batch.encoder()->copyBuffer(mesh.positions.rhi(), 0, in.devicePositions->rhi(), 0, uint64_t{mesh.points} * 16);
        batch.markDirty();
    } else {
        const uint64_t words = std::max<uint64_t>((in.points.bytes.size() + 3) / 4, 1);
        auto source = deviceBuffer(device, words, 4, "mesh.points.words");
        if (!source) return std::move(source).error();
        ATHENEA_TRY(source->write(device, 0, in.points.bytes.size(), in.points.bytes.data()));
        auto positions = deviceBuffer(device, mesh.points, 16, "mesh.positions");
        if (!positions) return std::move(positions).error();
        mesh.positions = std::move(*positions);
        gpu::CommandBatch& batch = recorded;
        points_.dispatch(batch, {mesh.points, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["words"].setBinding(source->rhi());
            cursor["positions"].setBinding(mesh.positions.rhi());
            cursor["params"]["count"].setData(mesh.points);
            cursor["params"]["half"].setData(uint32_t{in.points.half ? 1u : 0u});
        });
    }

    // Topology: holes, counts, starts, triangles.
    auto counts = intBuffer(device, in.faceVertexCounts, "mesh.faceVertexCounts");
    if (!counts) return std::move(counts).error();
    auto indices = intBuffer(device, in.faceVertexIndices, "mesh.faceVertexIndices");
    if (!indices) return std::move(indices).error();
    auto holes = intBuffer(device, in.holeIndices, "mesh.holeIndices");
    if (!holes) return std::move(holes).error();
    auto invisible = intBuffer(device, in.invisibleFaces, "mesh.invisibleFaces");
    if (!invisible) return std::move(invisible).error();
    auto invisibleFlags = deviceBuffer(device, mesh.faces, 4, "mesh.invisibleFlags");
    if (!invisibleFlags) return std::move(invisibleFlags).error();
    mesh.hidden = !in.invisibleFaces.empty();
    auto holeFlags = deviceBuffer(device, mesh.faces, 4, "mesh.holeFlags");
    if (!holeFlags) return std::move(holeFlags).error();
    auto cornerCounts = deviceBuffer(device, mesh.faces, 4, "mesh.cornerCounts");
    if (!cornerCounts) return std::move(cornerCounts).error();
    auto triangleCounts = deviceBuffer(device, mesh.faces, 4, "mesh.triangleCounts");
    if (!triangleCounts) return std::move(triangleCounts).error();
    auto faceStarts = deviceBuffer(device, mesh.faces, 4, "mesh.faceStarts");
    if (!faceStarts) return std::move(faceStarts).error();
    auto triangleStarts = deviceBuffer(device, mesh.faces, 4, "mesh.triangleStarts");
    if (!triangleStarts) return std::move(triangleStarts).error();
    auto totals = deviceBuffer(device, 2, 4, "mesh.totals");
    if (!totals) return std::move(totals).error();
    auto cornerTotal = deviceBuffer(device, 1, 4, "mesh.cornerTotal");
    if (!cornerTotal) return std::move(cornerTotal).error();
    auto triangleTotal = deviceBuffer(device, 1, 4, "mesh.triangleTotal");
    if (!triangleTotal) return std::move(triangleTotal).error();
    const auto topologyParams = [&](rhi::ShaderCursor p) {
        p["faces"].setData(mesh.faces);
        p["indices"].setData(indexCount);
        p["points"].setData(mesh.points);
        p["holes"].setData(holeCount);
        p["flip"].setData(uint32_t{in.leftHanded ? 1u : 0u});
    };
    if (mesh.faces > 0) {
        gpu::CommandBatch& batch = recorded;
        // Nothing writes a zero here: meshHoles marks hole faces with a 1 and
        // leaves every other face alone, so without this the flags start as
        // whatever the device last left in that memory. Metal handed back
        // zeros and CUDA did not, and a stale word reads as "this face is a
        // hole", which silently drops the face's triangles.
        batch.encoder()->clearBuffer(holeFlags->rhi(), 0, uint64_t{mesh.faces} * 4);
        batch.markDirty();
        if (holeCount > 0) {
            holes_.dispatch(batch, {holeCount, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["holeIndices"].setBinding(holes->rhi());
                cursor["holeFlags"].setBinding(holeFlags->rhi());
                topologyParams(cursor["params"]);
            });
        }
        // The invisible faces' flags, the same way: cleared, then marked.
        subsetClear_.dispatch(batch, {mesh.faces, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["cleared"].setBinding(invisibleFlags->rhi());
            cursor["params"]["count"].setData(mesh.faces);
            cursor["params"]["value"].setData(uint32_t{0});
        });
        if (!in.invisibleFaces.empty()) {
            holes_.dispatch(batch, {static_cast<uint32_t>(in.invisibleFaces.size()), 1, 1},
                            [&](rhi::ShaderCursor cursor) {
                                cursor["holeIndices"].setBinding(invisible->rhi());
                                cursor["holeFlags"].setBinding(invisibleFlags->rhi());
                                rhi::ShaderCursor p = cursor["params"];
                                p["faces"].setData(mesh.faces);
                                p["holes"].setData(static_cast<uint32_t>(in.invisibleFaces.size()));
                            });
        }
        faceCounts_.dispatch(batch, {mesh.faces, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["faceVertexCounts"].setBinding(counts->rhi());
            cursor["holeFlags"].setBinding(holeFlags->rhi());
            cursor["cornerCounts"].setBinding(cornerCounts->rhi());
            cursor["triangleCounts"].setBinding(triangleCounts->rhi());
            topologyParams(cursor["params"]);
        });
        ATHENEA_TRY(prefix_.apply(batch, *cornerCounts, *faceStarts, *cornerTotal, mesh.faces));
        ATHENEA_TRY(prefix_.apply(batch, *triangleCounts, *triangleStarts, *triangleTotal, mesh.faces));
        batch.encoder()->copyBuffer(totals->rhi(), 0, cornerTotal->rhi(), 0, 4);
        batch.encoder()->copyBuffer(totals->rhi(), 4, triangleTotal->rhi(), 0, 4);
        batch.markDirty();
        ATHENEA_TRY(batch.submit(true));
        uint32_t read[2] = {0, 0};
        ATHENEA_TRY(totals->read(device, 0, sizeof(read), read));
        mesh.corners = std::min(read[0], indexCount);
        mesh.triangles = read[1];
    }
    auto triangles = deviceBuffer(device, uint64_t{mesh.triangles} * 3, 4, "mesh.indices");
    if (!triangles) return std::move(triangles).error();
    auto triangleCorners = deviceBuffer(device, uint64_t{mesh.triangles} * 3, 4, "mesh.triangleCorners");
    if (!triangleCorners) return std::move(triangleCorners).error();
    auto triangleFaces = deviceBuffer(device, mesh.triangles, 4, "mesh.triangleFaces");
    if (!triangleFaces) return std::move(triangleFaces).error();
    mesh.indices = std::move(*triangles);
    mesh.triangleCorners = std::move(*triangleCorners);
    mesh.triangleFaces = std::move(*triangleFaces);
    if (mesh.triangles > 0) {
        gpu::CommandBatch& batch = recorded;
        triangulate_.dispatch(batch, {mesh.faces, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["faceVertexIndices"].setBinding(indices->rhi());
            cursor["faceStarts"].setBinding(faceStarts->rhi());
            cursor["triangleCounts"].setBinding(triangleCounts->rhi());
            cursor["triangleStarts"].setBinding(triangleStarts->rhi());
            cursor["triangles"].setBinding(mesh.indices.rhi());
            cursor["triangleCorners"].setBinding(mesh.triangleCorners.rhi());
            cursor["triangleFaces"].setBinding(mesh.triangleFaces.rhi());
            topologyParams(cursor["params"]);
        });
    }

    // GeomSubsets: faces to subsets, then triangles to their faces' subsets
    // -- and, in the top bit, whether the face is invisible.
    if ((!in.subsets.empty() || mesh.hidden) && mesh.triangles > 0) {
        std::vector<uint32_t> pairs;
        for (size_t k = 0; k < in.subsets.size(); ++k) {
            for (const int32_t face : in.subsets[k]) {
                pairs.push_back(static_cast<uint32_t>(face));
                pairs.push_back(static_cast<uint32_t>(k + 1));
            }
        }
        const uint32_t entries = static_cast<uint32_t>(pairs.size() / 2);
        if (pairs.empty()) {
            pairs = {0xFFFFFFFFu, 0u};
        }
        auto subsetFaces = gpu::Buffer::fromSpan<uint32_t>(device, pairs, "mesh.subsetFaces");
        if (!subsetFaces) return std::move(subsetFaces).error();
        auto faceSubsets = deviceBuffer(device, mesh.faces, 4, "mesh.faceSubsets");
        if (!faceSubsets) return std::move(faceSubsets).error();
        auto triangleSubsets = deviceBuffer(device, mesh.triangles, 4, "mesh.triangleSubsets");
        if (!triangleSubsets) return std::move(triangleSubsets).error();
        gpu::CommandBatch& batch = recorded;
        subsetClear_.dispatch(batch, {mesh.faces, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["cleared"].setBinding(faceSubsets->rhi());
            cursor["params"]["count"].setData(mesh.faces);
            cursor["params"]["value"].setData(uint32_t{0});
        });
        if (entries > 0) {
            subsetScatter_.dispatch(batch, {entries, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["subsetFaces"].setBinding(subsetFaces->rhi());
                cursor["faceSubsets"].setBinding(faceSubsets->rhi());
                cursor["params"]["count"].setData(entries);
                cursor["params"]["faces"].setData(mesh.faces);
            });
        }
        subsetTriangles_.dispatch(batch, {mesh.triangles, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["invisibleFlags"].setBinding(invisibleFlags->rhi());
            cursor["faceSubsets"].setBinding(faceSubsets->rhi());
            cursor["triangleFaces"].setBinding(mesh.triangleFaces.rhi());
            cursor["triangleSubsets"].setBinding(triangleSubsets->rhi());
            cursor["params"]["count"].setData(mesh.triangles);
        });
        mesh.subsets = static_cast<uint32_t>(in.subsets.size());
        mesh.triangleSubsets = std::move(*triangleSubsets);
    }

    // Primvars, their indices resolved on the device.
    bool authoredNormals = false;
    for (const PrimvarInput& p : in.primvars) {
        const uint32_t components = std::clamp<uint32_t>(p.components, 1, 4);
        if (p.deviceValues != nullptr && p.deviceCount > 0) {
            // A kernel's own: copied, not expanded.
            GpuPrimvar primvar;
            primvar.name = p.name;
            primvar.interpolation = p.interpolation;
            primvar.components = components;
            primvar.count = p.deviceCount;
            auto values = deviceBuffer(device, p.deviceCount, 16, "mesh.primvar");
            if (!values) return std::move(values).error();
            primvar.values = std::move(*values);
            gpu::CommandBatch& batch = recorded;
            batch.encoder()->copyBuffer(primvar.values.rhi(), 0, p.deviceValues->rhi(), 0, uint64_t{p.deviceCount} * 16);
            batch.markDirty();
            authoredNormals = authoredNormals || p.name == "normals";
            mesh.primvars.push_back(std::move(primvar));
            continue;
        }
        const uint64_t elements = p.values.values() / components;
        const uint32_t count = static_cast<uint32_t>(p.indices.empty() ? elements : p.indices.size());
        if (count == 0 || p.values.empty()) {
            continue;
        }
        GpuPrimvar primvar;
        primvar.name = p.name;
        primvar.interpolation = p.interpolation;
        primvar.components = components;
        primvar.count = count;
        const uint64_t words = std::max<uint64_t>((p.values.bytes.size() + 3) / 4, 1);
        auto source = deviceBuffer(device, words, 4, "mesh.primvar.words");
        if (!source) return std::move(source).error();
        ATHENEA_TRY(source->write(device, 0, p.values.bytes.size(), p.values.bytes.data()));
        auto primvarIndices = intBuffer(device, p.indices, "mesh.primvar.indices");
        if (!primvarIndices) return std::move(primvarIndices).error();
        auto values = deviceBuffer(device, count, 16, "mesh.primvar");
        if (!values) return std::move(values).error();
        primvar.values = std::move(*values);
        gpu::CommandBatch& batch = recorded;
        expand_.dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["words"].setBinding(source->rhi());
            cursor["indices"].setBinding(primvarIndices->rhi());
            cursor["expanded"].setBinding(primvar.values.rhi());
            rhi::ShaderCursor q = cursor["params"];
            q["count"].setData(count);
            q["components"].setData(components);
            q["kind"].setData(p.values.kind());
            q["indexed"].setData(uint32_t{p.indices.empty() ? 0u : 1u});
            q["values"].setData(static_cast<uint32_t>(elements));
        });
        authoredNormals = authoredNormals || p.name == "normals";
        mesh.primvars.push_back(std::move(primvar));
    }

    // Smooth normals: corners keyed by point, sorted, summed per point.
    if (in.smoothNormals && !authoredNormals && mesh.corners > 0) {
        gpu::SortBuffers sorting;
        const auto assign = [&](gpu::Buffer& into, const char* label) -> Result<void> {
            auto made = deviceBuffer(device, mesh.corners, 4, label);
            if (!made) return std::move(made).error();
            into = std::move(*made);
            return ok();
        };
        ATHENEA_TRY(assign(sorting.keysLo, "mesh.normal.keys"));
        ATHENEA_TRY(assign(sorting.values, "mesh.normal.corners"));
        ATHENEA_TRY(assign(sorting.scratchKeysLo, "mesh.normal.keys2"));
        ATHENEA_TRY(assign(sorting.scratchValues, "mesh.normal.corners2"));
        auto cornerFaces = deviceBuffer(device, mesh.corners, 4, "mesh.normal.cornerFaces");
        if (!cornerFaces) return std::move(cornerFaces).error();
        auto runStarts = deviceBuffer(device, mesh.points, 4, "mesh.normal.runStarts");
        if (!runStarts) return std::move(runStarts).error();
        auto normals = deviceBuffer(device, mesh.points, 16, "mesh.normals");
        if (!normals) return std::move(normals).error();
        const uint32_t keyBits = std::max<uint32_t>(std::bit_width(mesh.points), 1);
        const auto normalParams = [&](rhi::ShaderCursor p) {
            p["faces"].setData(mesh.faces);
            p["indices"].setData(indexCount);
            p["points"].setData(mesh.points);
            p["corners"].setData(mesh.corners);
            p["flip"].setData(uint32_t{in.leftHanded ? 1u : 0u});
        };
        gpu::CommandBatch& batch = recorded;
        cornerKeys_.dispatch(batch, {mesh.corners, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["faceStarts"].setBinding(faceStarts->rhi());
            cursor["faceVertexIndices"].setBinding(indices->rhi());
            cursor["keys"].setBinding(sorting.keysLo.rhi());
            cursor["values"].setBinding(sorting.values.rhi());
            cursor["cornerFaces"].setBinding(cornerFaces->rhi());
            normalParams(cursor["params"]);
        });
        ATHENEA_TRY(sort_.sort(batch, sorting, mesh.corners, keyBits));
        clearRuns_.dispatch(batch, {mesh.points, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["runStarts"].setBinding(runStarts->rhi());
            normalParams(cursor["params"]);
        });
        pointRuns_.dispatch(batch, {mesh.corners, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["keys"].setBinding(sorting.keysLo.rhi());
            cursor["runStarts"].setBinding(runStarts->rhi());
            normalParams(cursor["params"]);
        });
        pointNormals_.dispatch(batch, {mesh.points, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["faceVertexCounts"].setBinding(counts->rhi());
            cursor["faceVertexIndices"].setBinding(indices->rhi());
            cursor["faceStarts"].setBinding(faceStarts->rhi());
            cursor["positions"].setBinding(mesh.positions.rhi());
            cursor["keys"].setBinding(sorting.keysLo.rhi());
            cursor["values"].setBinding(sorting.values.rhi());
            cursor["cornerFaces"].setBinding(cornerFaces->rhi());
            cursor["runStarts"].setBinding(runStarts->rhi());
            cursor["normals"].setBinding(normals->rhi());
            normalParams(cursor["params"]);
        });
        GpuPrimvar primvar;
        primvar.name = "normals";
        primvar.interpolation = Interpolation::Vertex;
        primvar.components = 3;
        primvar.count = mesh.points;
        primvar.values = std::move(*normals);
        mesh.primvars.push_back(std::move(primvar));
    }

    // Bounds, on the device.
    {
        constexpr uint32_t kChunk = 4096;
        const uint32_t chunks = (mesh.points + kChunk - 1) / kChunk;
        auto extents = deviceBuffer(device, uint64_t{chunks} * 2, 16, "mesh.bounds.extents");
        if (!extents) return std::move(extents).error();
        auto result = deviceBuffer(device, 2, 16, "mesh.bounds");
        if (!result) return std::move(result).error();
        const auto params = [&](rhi::ShaderCursor cursor) {
            cursor["params"]["count"].setData(mesh.points);
            cursor["params"]["chunkSize"].setData(kChunk);
            cursor["params"]["chunkCount"].setData(chunks);
        };
        gpu::CommandBatch& batch = recorded;
        boundsChunks_.dispatch(batch, {chunks, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["positions"].setBinding(mesh.positions.rhi());
            cursor["extents"].setBinding(extents->rhi());
            params(cursor);
        });
        boundsReduce_.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["extents"].setBinding(extents->rhi());
            cursor["result"].setBinding(result->rhi());
            params(cursor);
        });
        ATHENEA_TRY(batch.submit(true));
        float extent[8];
        ATHENEA_TRY(result->read(device, 0, sizeof(extent), extent));
        mesh.bounds.min = {extent[0], extent[1], extent[2]};
        mesh.bounds.max = {extent[4], extent[5], extent[6]};
    }
    ATHENEA_TRY(recorded.submit());
    log::debug("{}: {} points, {} faces, {} triangles", mesh.source, mesh.points, mesh.faces, mesh.triangles);
    return mesh;
}

}   // namespace athenea::geom
