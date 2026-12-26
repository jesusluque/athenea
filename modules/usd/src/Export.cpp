// Copyright (c) 2026 jesus luque.
#include <optional>
#include "athenea/core/PhaseTime.h"
#include "athenea/usd/Export.h"
#include "athenea/usd/PrimData.h"

#include "athenea/scene/DecodeParams.h"
#include "athenea/scene/GpuClouds.h"

#include <algorithm>
#include <limits>
#include <array>
#include <functional>
#include <cstring>
#include <set>
#include <type_traits>
#include <cmath>

#include <pxr/base/gf/vec3d.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/colorSpaceAPI.h>
#include <pxr/base/gf/colorSpace.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdVol/particleField3DGaussianSplat.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/layerUtils.h>
#include <pxr/usd/usdUtils/dependencies.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/dictionary.h>

#include "athenea/gpu/algo/PrefixSum.h"
#include "athenea/core/Hash.h"
#include "athenea/core/Log.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "athenea/usd/PrimData.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace athenea::usd {
namespace {

Result<gpu::Buffer> buffer(gpu::Device& device, uint64_t count, uint32_t element, const char* label,
                           const void* data = nullptr) {
    gpu::BufferDesc desc;
    desc.bytes = std::max<uint64_t>(count, 1) * element;
    desc.elementBytes = element;
    desc.label = label;
    return gpu::Buffer::create(device, desc, data);
}

}   // namespace

namespace {

/// `count` records, a slice of them at a time: `slice(first, n)` hands back a
/// buffer holding records `first` to `first + n`, from wherever they are.
using RecordSlice = std::function<Result<gpu::Buffer>(uint32_t first, uint32_t n)>;

Result<void> writeStage(gpu::ShaderLibrary& library, const io::SplatEncoding& e, uint32_t count, bool linear,
                        const RecordSlice& slice, const std::filesystem::path& path,
                        const ExportOptions& options) {
    if (count == 0) {
        return Error(ErrorCode::InvalidArgument, "nothing to export");
    }
    static constexpr uint32_t kPerDegree[] = {0, 3, 8, 15};
    const uint32_t keep = std::min(e.restPerColour, kPerDegree[std::min(options.maxDegree, 3u)]);
    gpu::Device& device = library.device();
    auto kernel = gpu::ComputeKernel::create(library, "athenea/scene/splat_export", "splatExport");
    if (!kernel) {
        return std::move(kernel).error();
    }

    VtVec3fArray positions;
    VtQuatfArray orientations;
    VtVec3fArray scales;
    VtFloatArray opacities;
    VtVec3fArray coefficients;
    VtFloatArray metallics;
    VtFloatArray roughnesses;
    VtFloatArray transmissions;
    // The shading normal, as the kernel leaves it: unit length, and turned
    // as the positions are where the file is right-up-back.
    VtVec3fArray normals;
    const bool withNormals = e.normal != io::SplatEncoding::kNoField;
    // The radiance each gives off, as the kernel leaves it: linear, nothing
    // below zero.
    VtVec3fArray emissions;
    const bool withEmission = e.emission != io::SplatEncoding::kNoField;
    // What the material layered over the base, as the kernel leaves it:
    // each value inside the range the cloud reads it in.
    VtFloatArray specularWeights, specularIors, coatWeights, coatRoughnesses, coatIors, sheenRoughnesses,
        coatDarkenings;
    VtVec3fArray specularColours, sheenColours;
    const bool withLobes = e.lobes != io::SplatEncoding::kNoField;
    const bool pbr = e.metallic != io::SplatEncoding::kNoField ||
                     e.roughness != io::SplatEncoding::kNoField ||
                     e.transmission != io::SplatEncoding::kNoField;
    positions.reserve(count);
    const uint32_t perRecord = 1 + keep;
    GfVec3d lo(1e30), hi(-1e30);
    uint32_t empty = 0;   ///< slots kept that hold no splat

    // Slices, as the loader does, so a very large cloud still fits a buffer.
    const uint64_t recordBytes = uint64_t{e.floatsPerRecord} * 4;
    const uint32_t perSlice = static_cast<uint32_t>(std::max<uint64_t>(1, (uint64_t{256} << 20) / recordBytes));
    for (uint32_t first = 0; first < count; first += perSlice) {
        const uint32_t n = std::min(perSlice, count - first);
        auto rawBuffer = slice(first, n);
        if (!rawBuffer) return std::move(rawBuffer).error();
        auto posOpacity = buffer(device, n, 16, "export.posOpacity");
        auto rotation = buffer(device, n, 16, "export.rotation");
        auto scaleValid = buffer(device, n, 16, "export.scaleValid");
        auto coeff = buffer(device, uint64_t{n} * perRecord, 16, "export.coefficients");
        auto normal = buffer(device, withNormals ? n : 1, 16, "export.normal");
        auto material = buffer(device, pbr ? n : 1, 16, "export.pbr");
        auto emitted = buffer(device, withEmission ? n : 1, 16, "export.emission");
        auto layered = buffer(device, withLobes ? uint64_t{n} * 4 : 1, 16, "export.lobes");
        if (!posOpacity || !rotation || !scaleValid || !coeff || !normal || !material || !emitted || !layered) {
            return Error(ErrorCode::OutOfMemory, "cannot allocate export buffers");
        }
        gpu::CommandBatch batch(device);
        kernel->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["raw"].setBinding(rawBuffer->rhi());
            cursor["posOpacity"].setBinding(posOpacity->rhi());
            cursor["rotation"].setBinding(rotation->rhi());
            cursor["scaleValid"].setBinding(scaleValid->rhi());
            cursor["coefficients"].setBinding(coeff->rhi());
            cursor["normalOut"].setBinding(normal->rhi());
            cursor["pbrOut"].setBinding(material->rhi());
            cursor["emissionOut"].setBinding(emitted->rhi());
            cursor["lobesOut"].setBinding(layered->rhi());
            scene::setDecodeParams(cursor, e, n, 0, keep, 1);
        });
        ATHENEA_TRY(batch.submit(true));
        std::optional<PhaseTime> reading(std::in_place, "export.read");
        auto po = posOpacity->readAll<float>(device);
        auto ro = rotation->readAll<float>(device);
        auto sv = scaleValid->readAll<float>(device);
        auto co = coeff->readAll<float>(device);
        auto no = normal->readAll<float>(device);
        auto pb = material->readAll<float>(device);
        auto eo = emitted->readAll<float>(device);
        auto lo3 = layered->readAll<float>(device);
        if (!po || !ro || !sv || !co || !no || !pb || !eo || !lo3) {
            return Error(ErrorCode::DeviceFailure, "cannot read export values back");
        }
        reading.reset();
        const PhaseTime filling("export.arrays");
        for (uint32_t i = 0; i < n; ++i) {
            // Every slot is written, whether or not there is a splat in it
            // (splat_export.slang says why). What an empty one does not do is
            // stretch the cloud's extent to wherever it stands.
            const bool there = (*sv)[size_t{i} * 4 + 3] >= 0.5F;
            empty += there ? 0u : 1u;
            const float* pp = po->data() + size_t{i} * 4;
            const float* rr = ro->data() + size_t{i} * 4;
            const float* ss = sv->data() + size_t{i} * 4;
            positions.push_back(GfVec3f(pp[0], pp[1], pp[2]));
            opacities.push_back(pp[3]);
            orientations.push_back(GfQuatf(rr[3], rr[0], rr[1], rr[2]));
            scales.push_back(GfVec3f(ss[0], ss[1], ss[2]));
            for (uint32_t k = 0; k < perRecord; ++k) {
                const float* cc = co->data() + (size_t{i} * perRecord + k) * 4;
                coefficients.push_back(GfVec3f(cc[0], cc[1], cc[2]));
            }
            if (pbr) {
                // Straight out of the record, as the kernel copied them: all
                // three are already 0 to 1, and a value is not a thing this
                // file decodes.
                const float* mm = pb->data() + size_t{i} * 4;
                metallics.push_back(mm[0]);
                roughnesses.push_back(mm[1]);
                transmissions.push_back(mm[2]);
            }
            if (withNormals) {
                const float* nn = no->data() + size_t{i} * 4;
                normals.push_back(GfVec3f(nn[0], nn[1], nn[2]));
            }
            if (withEmission) {
                const float* ee = eo->data() + size_t{i} * 4;
                emissions.push_back(GfVec3f(ee[0], ee[1], ee[2]));
            }
            if (withLobes) {
                const float* ll = lo3->data() + size_t{i} * 16;
                specularWeights.push_back(ll[0]);
                specularColours.push_back(GfVec3f(ll[1], ll[2], ll[3]));
                specularIors.push_back(ll[4]);
                coatWeights.push_back(ll[5]);
                coatRoughnesses.push_back(ll[6]);
                coatIors.push_back(ll[7]);
                sheenColours.push_back(GfVec3f(ll[8], ll[9], ll[10]));
                sheenRoughnesses.push_back(ll[11]);
                coatDarkenings.push_back(ll[12]);
            }
            if (there) {
                for (int axis = 0; axis < 3; ++axis) {
                    lo[axis] = std::min(lo[axis], static_cast<double>(pp[axis]));
                    hi[axis] = std::max(hi[axis], static_cast<double>(pp[axis]));
                }
            }
        }
    }
    if (positions.empty()) {
        return Error(ErrorCode::InvalidArgument, "no splat survived export");
    }
    if (empty == count) {
        return Error(ErrorCode::InvalidArgument, "no splat survived export");
    }
    if (empty > 0) {
        log::info("export: {} of {} slots hold no splat and are written empty", empty, count);
    }

    std::optional<PhaseTime> authoring(std::in_place, "export.author");
    UsdStageRefPtr stage = UsdStage::CreateNew(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot create '{}'", path.string());
    }
    UsdGeomSetStageUpAxis(stage, options.upAxis == 'z' ? UsdGeomTokens->z : UsdGeomTokens->y);
    UsdGeomSetStageMetersPerUnit(stage, options.metersPerUnit);
    UsdGeomXform world = UsdGeomXform::Define(stage, SdfPath("/World"));
    stage->SetDefaultPrim(world.GetPrim());
    auto splats = UsdVolParticleField3DGaussianSplat::Define(stage, SdfPath("/World/Splats"));
    splats.CreatePositionsAttr(VtValue(positions));
    splats.CreateOrientationsAttr(VtValue(orientations));
    splats.CreateScalesAttr(VtValue(scales));
    splats.CreateOpacitiesAttr(VtValue(opacities));
    splats.CreateRadianceSphericalHarmonicsDegreeAttr(VtValue(keep == 15 ? 3 : keep == 8 ? 2 : keep == 3 ? 1 : 0));
    splats.CreateRadianceSphericalHarmonicsCoefficientsAttr(VtValue(coefficients));
    VtVec3fArray extent{GfVec3f(lo), GfVec3f(hi)};
    splats.CreateExtentAttr(VtValue(extent));
    if (options.rotateXDegrees != 0.0) {
        UsdGeomXformCommonAPI(splats.GetPrim()).SetRotate(
            GfVec3f(static_cast<float>(options.rotateXDegrees), 0.0F, 0.0F));
    }
    if (options.uniformScale != 1.0) {
        const auto k = static_cast<float>(options.uniformScale);
        UsdGeomXformCommonAPI(splats.GetPrim()).SetScale(GfVec3f(k, k, k));
    }
    if (!options.customData.empty()) {
        VtDictionary made;
        for (const auto& [key, value] : options.customData) {
            made[key] = VtValue(value);
        }
        splats.GetPrim().SetCustomDataByKey(TfToken("athenea"), VtValue(made));
    }

    if (pbr) {
        // What a relit gaussian reflects with, beside the colours it reflects.
        // Primvars rather than attributes of the schema: the schema is USD's
        // and says nothing about a surface, while AtheneaSplatLightingAPI is ours.
        static const TfToken kMetallic("primvars:athenea:splat:metallic");
        static const TfToken kRoughness("primvars:athenea:splat:roughness");
        static const TfToken kTransmission("primvars:athenea:splat:transmission");
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        primvars.CreatePrimvar(kMetallic, SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex)
            .Set(VtValue(metallics));
        primvars.CreatePrimvar(kRoughness, SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex)
            .Set(VtValue(roughnesses));
        primvars.CreatePrimvar(kTransmission, SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex)
            .Set(VtValue(transmissions));
    }

    // WHICH WAY THE SURFACE UNDER EACH GAUSSIAN FACED, apart from its frame
    // (AtheneaSplatLightingAPI): normal3f, so a host reads it as a normal and
    // a transform turns it as one. In the field's own space, as positions are.
    if (withNormals) {
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:normal"), SdfValueTypeNames->Normal3fArray,
                           UsdGeomTokens->vertex)
            .Set(VtValue(normals));
    }

    // THE LIGHT EACH GAUSSIAN GIVES OFF BY ITSELF (AtheneaSplatLightingAPI):
    // color3f, linear radiance, what the material's emission was where it
    // stood. Written only where the conversion met something that emits.
    if (withEmission) {
        UsdGeomPrimvar emitted = UsdGeomPrimvarsAPI(splats.GetPrim())
                                     .CreatePrimvar(TfToken("primvars:athenea:splat:emission"),
                                                    SdfValueTypeNames->Color3fArray, UsdGeomTokens->vertex);
        emitted.Set(VtValue(emissions));
        // Light whatever the harmonics are in: said on the attribute, which
        // stands over the prim's colorSpace:name below.
        emitted.GetAttr().SetColorSpace(GfColorSpaceNames->LinearRec709);
    }

    // WHAT ITS MATERIAL LAYERED OVER THE BASE (AtheneaSplatLightingAPI): the
    // specular's weight, colour and index, the coat, the sheen -- one array
    // each, in OpenPBR's units. Written only where the conversion met a
    // material that names any of it.
    if (withLobes) {
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        const auto floats = [&](const char* name, const VtFloatArray& values) {
            primvars.CreatePrimvar(TfToken(name), SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex)
                .Set(VtValue(values));
        };
        const auto colours = [&](const char* name, const VtVec3fArray& values) {
            primvars.CreatePrimvar(TfToken(name), SdfValueTypeNames->Color3fArray, UsdGeomTokens->vertex)
                .Set(VtValue(values));
        };
        floats("primvars:athenea:splat:specularWeight", specularWeights);
        colours("primvars:athenea:splat:specularColor", specularColours);
        floats("primvars:athenea:splat:specularIor", specularIors);
        floats("primvars:athenea:splat:coatWeight", coatWeights);
        floats("primvars:athenea:splat:coatRoughness", coatRoughnesses);
        floats("primvars:athenea:splat:coatIor", coatIors);
        colours("primvars:athenea:splat:sheenColor", sheenColours);
        floats("primvars:athenea:splat:sheenRoughness", sheenRoughnesses);
        floats("primvars:athenea:splat:coatDarkening", coatDarkenings);
    }

    // WHICH PRIM EACH GAUSSIAN CAME FROM (AtheneaSplatCryptomatteAPI). One id a
    // record, empty slots included, so the primvar and the cloud's own arrays
    // stay index for index alike; the manifest says what the ids are called.
    if (options.cryptoObject.size() >= count && count > 0) {
        VtIntArray ids(count);
        for (uint32_t i = 0; i < count; ++i) {
            ids[i] = static_cast<int>(options.cryptoObject[i]);
        }
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:cryptoObject"), SdfValueTypeNames->IntArray,
                               UsdGeomTokens->vertex)
            .Set(VtValue(ids));
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:cryptoManifest"), SdfValueTypeNames->String,
                               UsdGeomTokens->constant)
            .Set(VtValue(core::cryptomatteManifest(options.cryptoManifest)));
        splats.GetPrim().ApplyAPI(TfToken("AtheneaSplatCryptomatteAPI"));
        if (!options.subsurface.empty()) {
            VtIntArray which(options.subsurface.size());
            VtFloatArray weight(options.subsurface.size());
            for (size_t k = 0; k < options.subsurface.size(); ++k) {
                which[k] = static_cast<int>(options.subsurface[k].first);
                weight[k] = options.subsurface[k].second;
            }
            primvars.CreatePrimvar(TfToken("primvars:athenea:splat:subsurfaceIds"), SdfValueTypeNames->IntArray,
                                   UsdGeomTokens->constant)
                .Set(VtValue(which));
            primvars.CreatePrimvar(TfToken("primvars:athenea:splat:subsurfaceWeights"),
                                   SdfValueTypeNames->FloatArray, UsdGeomTokens->constant)
                .Set(VtValue(weight));
        }
    }

    // WHERE ON ITS SOURCE EACH GAUSSIAN STANDS, and that the cloud's order is
    // that of those coordinates (docs/decisions.md, "A gaussian's place on its
    // source"): the mesh's rank among `sourceMeshes`, the triangle, the cell
    // of its walk, the st where the mesh has one, and a 64-bit id as a check.
    if (options.sources != nullptr && count > 0 && options.sources->mesh.size() >= count &&
        options.sources->triangle.size() >= count && options.sources->cell.size() >= size_t{count} * 2 &&
        options.sources->uv.size() >= size_t{count} * 2 && options.sources->id.size() >= size_t{count} * 2) {
        const SplatSources& from = *options.sources;
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        VtIntArray mesh(from.mesh.begin(), from.mesh.begin() + count);
        VtIntArray triangle(from.triangle.begin(), from.triangle.begin() + count);
        VtVec2iArray cell(count);
        VtVec2fArray uv(count);
        VtVec2iArray id(count);
        bool anyUv = false;
        for (uint32_t i = 0; i < count; ++i) {
            cell[i] = GfVec2i(from.cell[size_t{i} * 2], from.cell[size_t{i} * 2 + 1]);
            uv[i] = GfVec2f(from.uv[size_t{i} * 2], from.uv[size_t{i} * 2 + 1]);
            anyUv = anyUv || std::isfinite(from.uv[size_t{i} * 2]);
            id[i] = GfVec2i(static_cast<int>(from.id[size_t{i} * 2]), static_cast<int>(from.id[size_t{i} * 2 + 1]));
        }
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceMesh"), SdfValueTypeNames->IntArray,
                               UsdGeomTokens->vertex)
            .Set(VtValue(mesh));
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceTriangle"), SdfValueTypeNames->IntArray,
                               UsdGeomTokens->vertex)
            .Set(VtValue(triangle));
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceCell"), SdfValueTypeNames->Int2Array,
                               UsdGeomTokens->vertex)
            .Set(VtValue(cell));
        if (anyUv) {
            primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceUv"), SdfValueTypeNames->TexCoord2fArray,
                                   UsdGeomTokens->vertex)
                .Set(VtValue(uv));
        }
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceId"), SdfValueTypeNames->Int2Array,
                               UsdGeomTokens->vertex)
            .Set(VtValue(id));
        VtStringArray meshes(from.meshes.begin(), from.meshes.end());
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceMeshes"), SdfValueTypeNames->StringArray,
                               UsdGeomTokens->constant)
            .Set(VtValue(meshes));
        primvars.CreatePrimvar(TfToken("primvars:athenea:splat:sourceOrder"), SdfValueTypeNames->Token,
                               UsdGeomTokens->constant)
            .Set(VtValue(TfToken("meshRank-stHilbert")));
    }

    // WHICH GAUSSIANS ARE THIN WALLS: a glass sheet whose transmission is its
    // own transparency. Written only where there is one.
    if (options.thinWalled.size() >= count && count > 0 &&
        std::any_of(options.thinWalled.begin(), options.thinWalled.begin() + count,
                    [](int32_t v) { return v != 0; })) {
        VtIntArray thin(options.thinWalled.begin(), options.thinWalled.begin() + count);
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:thinWalled"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->vertex)
            .Set(VtValue(thin));
    }

    // WHICH GAUSSIANS' MESHES ARE CLOSED. Written only where there is one.
    if (options.closed.size() >= count && count > 0 &&
        std::any_of(options.closed.begin(), options.closed.begin() + count, [](int32_t v) { return v != 0; })) {
        VtIntArray closed(options.closed.begin(), options.closed.begin() + count);
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:closed"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->vertex)
            .Set(VtValue(closed));
    }

    // WHICH GAUSSIANS' METAL IS A SCHLICK (OpenPBR, glTF) rather than a
    // conductor of an artistic index. Written only where there is one.
    if (options.schlickMetal.size() >= count && count > 0 &&
        std::any_of(options.schlickMetal.begin(), options.schlickMetal.begin() + count,
                    [](int32_t v) { return v != 0; })) {
        VtIntArray schlick(options.schlickMetal.begin(), options.schlickMetal.begin() + count);
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:schlickMetal"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->vertex)
            .Set(VtValue(schlick));
    }

    // LIGHT LAYERS, a group a layer: the floats as the bake left them, three
    // a record (a reader takes float or half).
    for (const auto& [name, values] : options.lightLayers) {
        if (values.size() < size_t{count} * 3 || count == 0 || name.empty()) {
            continue;
        }
        VtVec3fArray layer(count);
        std::memcpy(layer.data(), values.data(), size_t{count} * 3 * sizeof(float));
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:lightLayer:" + name), SdfValueTypeNames->Float3Array,
                           UsdGeomTokens->vertex)
            .Set(VtValue(layer));
    }

    // VOLUMETRIC GAUSSIANS: the extinction's peak, the albedo and the
    // temperature, halves the device packed one to a word.
    if (options.volumeHalves.size() >= size_t{count} * 5 && count > 0) {
        const auto halfAt = [&](size_t i) {
            GfHalf h;
            h.setBits(static_cast<uint16_t>(options.volumeHalves[i] & 0xFFFFU));
            return h;
        };
        VtHalfArray sigma(count), temperature(count);
        VtVec3hArray albedo(count);
        for (size_t g = 0; g < count; ++g) {
            sigma[g] = halfAt(g * 5 + 0);
            albedo[g] = GfVec3h(halfAt(g * 5 + 1), halfAt(g * 5 + 2), halfAt(g * 5 + 3));
            temperature[g] = halfAt(g * 5 + 4);
        }
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        primvars.CreatePrimvar(TfToken("primvars:athenea:volume:sigma"), SdfValueTypeNames->HalfArray,
                               UsdGeomTokens->vertex)
            .Set(VtValue(sigma));
        primvars.CreatePrimvar(TfToken("primvars:athenea:volume:albedo"), SdfValueTypeNames->Color3hArray,
                               UsdGeomTokens->vertex)
            .Set(VtValue(albedo));
        if (options.volumeTemperature) {
            primvars.CreatePrimvar(TfToken("primvars:athenea:volume:temperature"), SdfValueTypeNames->HalfArray,
                                   UsdGeomTokens->vertex)
                .Set(VtValue(temperature));
        }
        splats.GetPrim().CreateAttribute(TfToken("primvars:athenea:splat:volume"), SdfValueTypeNames->Bool, true)
            .Set(true);
    }

    // THE MATERIAL'S OWN ROUGHNESS, before `--specular-filter` widened the
    // stored one by the spread of normals under each gaussian.
    if (options.materialRoughness.size() >= count && count > 0) {
        VtFloatArray own(options.materialRoughness.begin(), options.materialRoughness.begin() + count);
        UsdGeomPrimvarsAPI(splats.GetPrim())
            .CreatePrimvar(TfToken("primvars:athenea:splat:materialRoughness"), SdfValueTypeNames->FloatArray,
                           UsdGeomTokens->vertex)
            .Set(VtValue(own));
    }

    // HOW THE SURFACE TURNS UNDER EACH GAUSSIAN: three floats a record, its
    // shape operator in the gaussian's own two axes. Written only with them.
    if (options.curvature.size() >= size_t{count} * 3 && count > 0) {
        VtFloatArray shape(options.curvature.begin(), options.curvature.begin() + size_t{count} * 3);
        UsdGeomPrimvar curvature = UsdGeomPrimvarsAPI(splats.GetPrim())
                                       .CreatePrimvar(TfToken("primvars:athenea:splat:curvature"),
                                                      SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex, 3);
        curvature.Set(VtValue(shape));
    }

    // HOW MUCH OF AN ENVIRONMENT REACHES EACH GAUSSIAN. Nine floats a record
    // of the direct half, and twenty-seven more of the indirect one where it
    // was baked, vertex-interpolated like everything else a gaussian carries.
    // A cloud with these is lit by whatever sky it is put under, which is the
    // whole reason they are here rather than a colour baked under one dome.
    // Sixteen and forty-eight at degree 3, a TX transfer's; the count a
    // record is the layout, as it is for everything else a transfer keeps.
    const uint32_t transferPer = options.transferCoefficients == 16 ? 16u : 9u;
    if (options.transferDirect.size() >= size_t{count} * transferPer && count > 0) {
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        VtFloatArray direct(options.transferDirect.begin(),
                            options.transferDirect.begin() + size_t{count} * transferPer);
        UsdGeomPrimvar made = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:transferDirect"),
                                                     SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex);
        made.Set(VtValue(direct));
        made.SetElementSize(static_cast<int>(transferPer));
        if (options.transferIndirect.size() >= size_t{count} * transferPer * 3) {
            VtFloatArray indirect(options.transferIndirect.begin(),
                                  options.transferIndirect.begin() + size_t{count} * transferPer * 3);
            UsdGeomPrimvar bounced = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:transferIndirect"),
                                                            SdfValueTypeNames->FloatArray,
                                                            UsdGeomTokens->vertex);
            bounced.Set(VtValue(indirect));
            bounced.SetElementSize(static_cast<int>(transferPer * 3));
            // THE REFLECTED FIELD, only beside the indirect half that couples
            // it to a sky.
            if (options.transferReflected.size() >= size_t{count} * 48) {
                VtFloatArray field(options.transferReflected.begin(),
                                   options.transferReflected.begin() + size_t{count} * 48);
                UsdGeomPrimvar reflected = primvars.CreatePrimvar(
                    TfToken("primvars:athenea:splat:transferReflected"), SdfValueTypeNames->FloatArray,
                    UsdGeomTokens->vertex);
                reflected.Set(VtValue(field));
                reflected.SetElementSize(48);
            }
        }
        // Two ints a record, or eight or thirty-two: the count is the layout.
        const uint32_t words = options.shadowWords == 8 || options.shadowWords == 32 ? options.shadowWords : 2u;
        if (options.shadowBits.size() >= size_t{count} * words) {
            VtIntArray bits(options.shadowBits.begin(), options.shadowBits.begin() + size_t{count} * words);
            UsdGeomPrimvar open = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:shadowBits"),
                                                         SdfValueTypeNames->IntArray, UsdGeomTokens->vertex);
            open.Set(VtValue(bits));
            open.SetElementSize(static_cast<int>(words));
        }
    } else if (options.transferZonal.size() >= size_t{count} * 10 && count > 0) {
        // THE SAME, AS ZONAL LOBES IN EACH GAUSSIAN'S FRAME: ten floats a
        // record, which turn with the gaussian. What a cloud a skeleton
        // carries keeps (proposal 014 B); a reader that does not know the
        // primvar draws the cloud relit with no transfer, which is what it
        // drew before there was one. The shadow bits beside it are over the
        // gaussian's own frame.
        UsdGeomPrimvarsAPI primvars(splats.GetPrim());
        VtFloatArray zonal(options.transferZonal.begin(), options.transferZonal.begin() + size_t{count} * 10);
        UsdGeomPrimvar made = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:transferZonal"),
                                                     SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex);
        made.Set(VtValue(zonal));
        made.SetElementSize(10);
        if (options.shadowBits.size() >= size_t{count} * 2) {
            VtIntArray bits(options.shadowBits.begin(), options.shadowBits.begin() + size_t{count} * 2);
            UsdGeomPrimvar open = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:shadowBits"),
                                                         SdfValueTypeNames->IntArray, UsdGeomTokens->vertex);
            open.Set(VtValue(bits));
            open.SetElementSize(2);
        }
    }

    if (options.relight) {
        // The cloud's colours are an albedo, not radiance: a mesh's material
        // said what the surface reflects, and nothing has lit it yet. The
        // scene's lights do that (AtheneaSplatLightingAPI), which is what makes a
        // converted mesh sit under the same lights the mesh would have.
        static const TfToken kRelight("primvars:athenea:splat:relight");
        splats.GetPrim().CreateAttribute(kRelight, SdfValueTypeNames->Bool, true).Set(true);
    }
    if (options.ior > 1.0F) {
        static const TfToken kIor("primvars:athenea:splat:ior");
        splats.GetPrim().CreateAttribute(kIor, SdfValueTypeNames->Float, false).Set(options.ior);
    }
    const bool lightColours = options.linear || linear || e.colour == io::SplatEncoding::Colour::LinearLight;
    if (lightColours) {
        // Its colours are linear light, which is what every cloud is blended
        // in; without this a reader takes them for a capture's sRGB and
        // decodes them a second time.
        static const TfToken kLinear("primvars:athenea:splat:linear");
        splats.GetPrim().CreateAttribute(kLinear, SdfValueTypeNames->Bool, true).Set(true);
    }
    // AND SAID IN USD'S OWN WORDS. The ParticleField schema says nothing of
    // the space its harmonics are in; UsdColorSpaceAPI is how any prim says
    // it, inherited by every attribute that does not say otherwise, and USD
    // takes a prim that says nothing for linear Rec.709 -- which a capture,
    // trained on sRGB photographs, is not. So it is said either way: linear
    // for light, sRGB for a capture's colours. The primvar above stays, for
    // Hydra: a colour space reaches a delegate only on a colour primvar, and
    // the harmonics are float3[].
    UsdColorSpaceAPI::Apply(splats.GetPrim())
        .CreateColorSpaceNameAttr(VtValue(lightColours ? GfColorSpaceNames->LinearRec709
                                                       : GfColorSpaceNames->SRGBRec709));
    if (options.litBody) {
        // Its colours are light, not an albedo: what a frame adds is the
        // reflection, which is the part a single colour cannot hold.
        static const TfToken kLit("primvars:athenea:splat:litBody");
        splats.GetPrim().CreateAttribute(kLit, SdfValueTypeNames->Bool, true).Set(true);
    }
    if (options.lodTree) {
        static const TfToken kTree("primvars:athenea:splat:lodTree");
        splats.GetPrim().CreateAttribute(kTree, SdfValueTypeNames->Bool, true).Set(true);
    }
    if (options.surfel) {
        // Surfels among the gaussians: a scale of exactly 0, drawn as discs.
        static const TfToken kSurfel("primvars:athenea:splat:surfel");
        splats.GetPrim().CreateAttribute(kSurfel, SdfValueTypeNames->Bool, true).Set(true);
    }
    if (options.catcher) {
        // A shadow catcher: drawn black, covering what the object took.
        static const TfToken kCatcher("primvars:athenea:splat:catcher");
        splats.GetPrim().CreateAttribute(kCatcher, SdfValueTypeNames->Bool, true).Set(true);
    }
    if (options.lightCatcher) {
        // A light catcher: its lamps' layers drawn, added, and nothing else.
        static const TfToken kLightCatcher("primvars:athenea:splat:lightCatcher");
        splats.GetPrim().CreateAttribute(kLightCatcher, SdfValueTypeNames->Bool, true).Set(true);
    }

    // AND THE SCHEMA THOSE PRIMVARS ARE DECLARED BY. They were written and
    // the API never applied, so `relight` came out `custom` and a host that
    // asks the prim which APIs it has -- usdview, a validator -- saw none of
    // the lighting a cloud carries: its PBR, its transfer, its index.
    {
        static const TfToken kLighting[] = {
            TfToken("primvars:athenea:splat:relight"),      TfToken("primvars:athenea:splat:litBody"),
            TfToken("primvars:athenea:splat:surfel"),
            TfToken("primvars:athenea:splat:ior"),          TfToken("primvars:athenea:splat:metallic"),
            TfToken("primvars:athenea:splat:roughness"),    TfToken("primvars:athenea:splat:transmission"),
            TfToken("primvars:athenea:splat:transferDirect"), TfToken("primvars:athenea:splat:transferIndirect"),
            TfToken("primvars:athenea:splat:thinWalled"),   TfToken("primvars:athenea:splat:shadowBits"),
            TfToken("primvars:athenea:splat:schlickMetal"), TfToken("primvars:athenea:splat:curvature"),
            TfToken("primvars:athenea:splat:normal"),       TfToken("primvars:athenea:splat:linear"),
            TfToken("primvars:athenea:splat:emission"),     TfToken("primvars:athenea:splat:coatWeight"),
            TfToken("primvars:athenea:splat:specularWeight"), TfToken("primvars:athenea:splat:sheenColor"),
            TfToken("primvars:athenea:splat:materialRoughness")};
        const UsdPrim prim = splats.GetPrim();
        if (std::any_of(std::begin(kLighting), std::end(kLighting),
                        [&](const TfToken& name) { return prim.GetAttribute(name).HasAuthoredValue(); })) {
            prim.ApplyAPI(TfToken("AtheneaSplatLightingAPI"));
        }
    }

    // THE RIG, WHEN THE CLOUD IS CARRIED BY ONE.
    //
    // Four joints a gaussian and their weights, the transform out of the
    // cloud's space, and the joints' own transforms as time samples -- which
    // is the only thing about an animated cloud that changes from frame to
    // frame. The splitting below is a rearrangement of values the device
    // computed, not arithmetic on them: the conversion writes `(joint,
    // weight)` pairs and USD wants two arrays.
    if (options.skinning != nullptr && options.skinning->valid()) {
        const SplatSkinning& rig = *options.skinning;
        const size_t carried = rig.influences.size() / 8;
        if (carried != positions.size()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "the rig carries {} gaussians and the cloud has {}", carried,
                               positions.size());
        }
        VtIntArray   indices(carried * 4);
        VtFloatArray weights(carried * 4);
        for (size_t k = 0; k < carried * 4; ++k) {
            indices[k] = static_cast<int>(rig.influences[k * 2]);
            weights[k] = rig.influences[k * 2 + 1];
        }
        // THE BINDING IS UsdSkel'S. SkelBindingAPI on the cloud, as on a mesh:
        // the influences under `skel:jointIndices` and `skel:jointWeights`
        // (four a gaussian, the elementSize says), the bind transform, the
        // Skeleton by relationship and the joints by name. Any UsdSkel reader
        // sees a skinnable prim; this engine's own reader used to want the
        // same numbers under names of its own (AtheneaSplatSkinningAPI), and
        // still reads them from a file that has them.
        UsdSkelBindingAPI bound = UsdSkelBindingAPI::Apply(splats.GetPrim());
        bound.CreateJointIndicesPrimvar(false, 4).Set(indices);
        bound.CreateJointWeightsPrimvar(false, 4).Set(weights);
        GfMatrix4d bind;
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 4; ++column) {
                bind[row][column] = rig.geomBindTransform[static_cast<size_t>(row) * 4 +
                                                          static_cast<size_t>(column)];
            }
        }
        bound.CreateGeomBindTransformAttr().Set(bind);
        if (!rig.skeleton.empty()) {
            bound.CreateSkeletonRel().SetTargets({SdfPath(rig.skeleton)});
        }
        if (!rig.jointNames.empty()) {
            VtTokenArray names(rig.jointNames.size());
            for (size_t j = 0; j < rig.jointNames.size(); ++j) {
                names[j] = TfToken(rig.jointNames[j]);
            }
            bound.CreateJointsAttr().Set(names);
        }

        // AND THE JOINTS' TRANSFORMS, WRITTEN DOWN. The Skeleton's animation
        // gives them at any instant, resolved at render time; this is the
        // same numbers at the instants the conversion read them, kept so a
        // stage that composes the cloud without its Skeleton still moves,
        // and one with it skips the resolving. AtheneaSplatSkinningAPI's one
        // remaining attribute.
        UsdGeomPrimvarsAPI rigged(splats.GetPrim());

        // HOW THE WEIGHTS CHANGE ACROSS EACH GAUSSIAN: six halves a gaussian,
        // what makes the skinner's frame the whole Jacobian of the blend
        // (splat_skin.slang). The conversion packed them as words of two
        // halves, low first, which is a VtHalfArray's own layout on a
        // little-endian machine -- copied, not converted.
        if (rig.weightGradients.size() == carried * 3) {
            VtHalfArray slopes(carried * 6);
            static_assert(sizeof(GfHalf) == 2);
            std::memcpy(slopes.data(), rig.weightGradients.data(), carried * 3 * sizeof(uint32_t));
            UsdGeomPrimvar gradients = rigged.CreatePrimvar(
                TfToken("primvars:athenea:splat:jointWeightGradients"), SdfValueTypeNames->HalfArray,
                UsdGeomTokens->vertex, 6);
            gradients.Set(slopes);
        } else if (!rig.weightGradients.empty()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "the rig's weight gradients cover {} gaussians and the cloud has {}",
                               rig.weightGradients.size() / 3, positions.size());
        }
        UsdGeomPrimvar moved = rigged.CreatePrimvar(TfToken("primvars:athenea:splat:skinningXforms"),
                                                    SdfValueTypeNames->Matrix4dArray,
                                                    UsdGeomTokens->constant);
        for (size_t frame = 0; frame < rig.times.size(); ++frame) {
            VtMatrix4dArray at(rig.joints);
            const float* held = rig.xforms.data() + frame * rig.joints * 16;
            for (uint32_t joint = 0; joint < rig.joints; ++joint) {
                for (int row = 0; row < 4; ++row) {
                    for (int column = 0; column < 4; ++column) {
                        at[joint][row][column] = held[joint * 16 + static_cast<size_t>(row) * 4 +
                                                     static_cast<size_t>(column)];
                    }
                }
            }
            moved.Set(at, UsdTimeCode(rig.times[frame]));
        }
        stage->SetStartTimeCode(rig.times.front());
        stage->SetEndTimeCode(rig.times.back());
        // WITHOUT THIS THE CLOUD PLAYS SLOW. A layer that does not say what a
        // time code is worth is read at 24, and USD scales every sample it
        // holds by the root layer's rate over that one -- so a cloud sampled
        // at 30 and composed under a stage at 30 was stretched by 30/24 and
        // drifted further from the mesh the further the clip ran.
        stage->SetTimeCodesPerSecond(rig.timeCodesPerSecond);
    }

    if (options.addCamera) {
        // The centre where the cloud is drawn: turned with it about x.
        GfVec3d centre = (lo + hi) * 0.5;
        if (options.rotateXDegrees != 0.0) {
            const double a = GfDegreesToRadians(options.rotateXDegrees);
            centre = GfVec3d(centre[0], centre[1] * std::cos(a) - centre[2] * std::sin(a),
                             centre[1] * std::sin(a) + centre[2] * std::cos(a));
        }
        const double size = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-3});
        UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/World/Camera"));
        camera.CreateFocalLengthAttr(VtValue(35.0F));
        camera.CreateHorizontalApertureAttr(VtValue(24.576F));
        camera.CreateVerticalApertureAttr(VtValue(13.824F));
        camera.CreateClippingRangeAttr(VtValue(GfVec2f(static_cast<float>(size * 0.001), static_cast<float>(size * 20.0))));
        // Looking down -Z at the centre from in front of it.
        UsdGeomXformCommonAPI(camera.GetPrim()).SetTranslate(
            GfVec3d(centre[0], centre[1], centre[2] + size * 1.2));
    }
    authoring.reset();
    const PhaseTime saving("export.save");
    if (!stage->GetRootLayer()->Save()) {
        return Error::make(ErrorCode::IoFailure, "cannot save '{}'", path.string());
    }
    return ok();
}

}   // namespace

Result<void> writeParticleFieldStage(gpu::ShaderLibrary& library, const io::RawSplats& raw,
                                     const std::filesystem::path& path, const ExportOptions& options) {
    if (raw.encoding.record != io::SplatEncoding::Record::Floats) {
        // SPZ's packed streams: their records made on the device first.
        auto loader = scene::CloudLoader::create(library);
        if (!loader) return std::move(loader).error();
        auto floats = loader->records(raw);
        if (!floats) return std::move(floats).error();
        return writeParticleFieldStage(library, *floats, path, options);
    }
    const io::SplatEncoding& e = raw.encoding;
    if (raw.records.size() < size_t{raw.count} * e.floatsPerRecord) {
        return Error(ErrorCode::InvalidArgument, "export: fewer records than the count says");
    }
    gpu::Device& device = library.device();
    return writeStage(
        library, e, raw.count, raw.linear,
        [&](uint32_t first, uint32_t n) {
            return buffer(device, uint64_t{n} * e.floatsPerRecord, 4, "export.raw",
                          raw.records.data() + size_t{first} * e.floatsPerRecord);
        },
        path, options);
}

Result<void> writeParticleFieldStage(gpu::ShaderLibrary& library, const DeviceSplatRecords& records,
                                     const std::filesystem::path& path, const ExportOptions& options) {
    const io::SplatEncoding& e = records.encoding;
    const uint64_t recordBytes = uint64_t{e.floatsPerRecord} * 4;
    if (!records.records.valid() || records.records.bytes() < uint64_t{records.count} * recordBytes) {
        return Error(ErrorCode::InvalidArgument, "export: fewer records on the device than the count says");
    }
    gpu::Device& device = library.device();
    return writeStage(
        library, e, records.count, records.linear,
        [&](uint32_t first, uint32_t n) -> Result<gpu::Buffer> {
            // The whole cloud in one slice is the buffer itself; a slice of
            // a larger one is copied out of it on the device.
            if (first == 0 && n == records.count) {
                return records.records;
            }
            auto part = buffer(device, uint64_t{n} * e.floatsPerRecord, 4, "export.raw");
            if (!part) return std::move(part).error();
            gpu::CommandBatch batch(device);
            batch.encoder()->copyBuffer(part->rhi(), 0, records.records.rhi(), uint64_t{first} * recordBytes,
                                        uint64_t{n} * recordBytes);
            batch.markDirty();
            ATHENEA_TRY(batch.submit(true));
            return part;
        },
        path, options);
}

Result<void> writeVisibility(const std::filesystem::path& path, const std::string& prim,
                             std::span<const float> parts, std::span<const int32_t> texels,
                             std::span<const int32_t> partOf, std::span<const int32_t> ambient) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open USD stage '{}'", path.string());
    }
    const UsdPrim held = stage->GetPrimAtPath(SdfPath(prim));
    if (!held) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': no such prim on '{}'", prim, path.string());
    }
    UsdGeomPrimvarsAPI primvars(held);
    VtFloatArray partArray(parts.begin(), parts.end());
    VtIntArray texelArray(texels.begin(), texels.end());
    primvars.CreatePrimvar(TfToken("primvars:athenea:splat:visibilityParts"), SdfValueTypeNames->FloatArray,
                           UsdGeomTokens->constant)
        .Set(partArray);
    primvars.CreatePrimvar(TfToken("primvars:athenea:splat:visibilityTexels"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->constant)
        .Set(texelArray);
    VtIntArray ambientArray(ambient.begin(), ambient.end());
    primvars.CreatePrimvar(TfToken("primvars:athenea:splat:visibilityAmbient"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->constant)
        .Set(ambientArray);
    VtIntArray partOfArray(partOf.begin(), partOf.end());
    primvars.CreatePrimvar(TfToken("primvars:athenea:splat:visibilityPartOf"), SdfValueTypeNames->IntArray,
                           UsdGeomTokens->vertex)
        .Set(partOfArray);
    if (!stage->GetRootLayer()->Save()) {
        return Error::make(ErrorCode::IoFailure, "cannot save '{}'", path.string());
    }
    return ok();
}

Result<std::vector<ParticleFieldPrim>> particleFieldPrims(const std::filesystem::path& path) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open USD stage '{}'", path.string());
    }
    std::vector<ParticleFieldPrim> found;
    UsdGeomXformCache xforms;
    for (const UsdPrim& prim : stage->Traverse()) {
        if (prim.IsA<UsdVolParticleField3DGaussianSplat>()) {
            const GfMatrix4d world = xforms.GetLocalToWorldTransform(prim);
            float ior = 0.0F;
            const UsdGeomPrimvar index = UsdGeomPrimvarsAPI(prim).GetPrimvar(TfToken("athenea:splat:ior"));
            if (index && index.GetInterpolation() == UsdGeomTokens->constant) {
                index.Get(&ior);
            }
            found.push_back({prim.GetPath().GetString(), !GfIsClose(world, GfMatrix4d(1.0), 1e-9), ior});
        }
    }
    return found;
}

Result<void> writeSplatTransfer(const std::filesystem::path& input, const std::filesystem::path& output,
                                const std::string& prim, const SplatTransferArrays& arrays) {
    UsdStageRefPtr source = UsdStage::Open(input.string());
    if (!source) {
        return Error::make(ErrorCode::IoFailure, "cannot open USD stage '{}'", input.string());
    }
    if (!source->Export(output.string())) {
        return Error::make(ErrorCode::IoFailure, "cannot write '{}'", output.string());
    }
    UsdStageRefPtr stage = UsdStage::Open(output.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open USD stage '{}'", output.string());
    }
    UsdVolParticleField3DGaussianSplat field(stage->GetPrimAtPath(SdfPath(prim)));
    if (!field) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': no ParticleField on '{}'", prim, input.string());
    }
    const uint32_t n = arrays.count;
    const uint32_t words = arrays.shadowWords == 32 ? 32u : 8u;
    VtVec3fArray positions;
    field.GetPrim().GetAttribute(TfToken("positions")).Get(&positions);
    if (positions.size() != n) {
        return Error::make(ErrorCode::InvalidArgument, "splat-transfer: {} gaussians baked for {} positions on '{}'", n,
                           positions.size(), prim);
    }
    if (arrays.direct.size() != size_t{n} * 16 || arrays.indirect.size() != size_t{n} * 48 ||
        arrays.reflected.size() != size_t{n} * 48 || arrays.shadowBits.size() != size_t{n} * words) {
        return Error::make(ErrorCode::InvalidArgument, "splat-transfer: arrays of the wrong size for {} gaussians", n);
    }
    UsdGeomPrimvarsAPI primvars(field.GetPrim());
    const auto floats = [&](const char* name, const std::vector<float>& values, int elementSize) {
        UsdGeomPrimvar made = primvars.CreatePrimvar(TfToken(name), SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex);
        made.Set(VtValue(VtFloatArray(values.begin(), values.end())));
        made.SetElementSize(elementSize);
    };
    floats("primvars:athenea:splat:transferDirect", arrays.direct, 16);
    floats("primvars:athenea:splat:transferIndirect", arrays.indirect, 48);
    floats("primvars:athenea:splat:transferReflected", arrays.reflected, 48);
    if (arrays.curvature.size() == size_t{n} * 3) {
        floats("primvars:athenea:splat:curvature", arrays.curvature, 3);
    }
    UsdGeomPrimvar open = primvars.CreatePrimvar(TfToken("primvars:athenea:splat:shadowBits"),
                                                 SdfValueTypeNames->IntArray, UsdGeomTokens->vertex);
    open.Set(VtValue(VtIntArray(arrays.shadowBits.begin(), arrays.shadowBits.end())));
    open.SetElementSize(static_cast<int>(words));
    if (!stage->GetRootLayer()->Save()) {
        return Error::make(ErrorCode::IoFailure, "cannot save '{}'", output.string());
    }
    return ok();
}

namespace {

/// WHETHER A FIELD MARKED A MERGE TREE IS ONE (usd/tree_leaves.slang's
/// treeWhole): its roots' sizes sum to its leaves and every link goes up to a
/// larger node. A cut of a tree, written with the tree's flag and arrays
/// (decimate --cut-* until the SSF branch), is not. The CPU reads three
/// counters.
Result<bool> treeIsWhole(gpu::ShaderLibrary& library, const VtIntArray& sizes, const VtIntArray& parents) {
    gpu::Device& device = library.device();
    const uint32_t n = static_cast<uint32_t>(sizes.size());
    auto size = gpu::Buffer::fromSpan<int>(device, std::span<const int>(sizes.cdata(), sizes.size()), "tree.size");
    auto parent =
        gpu::Buffer::fromSpan<int>(device, std::span<const int>(parents.cdata(), parents.size()), "tree.parent");
    const std::vector<uint32_t> zeros(4, 0u);
    auto tally = gpu::Buffer::fromSpan<uint32_t>(device, std::span<const uint32_t>(zeros), "tree.tally");
    if (!size) return std::move(size).error();
    if (!parent) return std::move(parent).error();
    if (!tally) return std::move(tally).error();
    auto whole = gpu::ComputeKernel::create(library, "athenea/usd/tree_leaves", "treeWhole");
    if (!whole) return std::move(whole).error();
    gpu::CommandBatch batch(device);
    whole->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) {
        c["recordSize"].setBinding(size->rhi());
        c["recordParent"].setBinding(parent->rhi());
        c["tally"].setBinding(tally->rhi());
        for (const char* unused : {"lodSize", "selected", "dest", "source", "target"}) {
            c[unused].setBinding(tally->rhi());
        }
        c["params"]["count"].setData(n);
    });
    ATHENEA_TRY(batch.submit(true));
    std::array<uint32_t, 4> counts{};
    ATHENEA_TRY(tally->read(device, 0, sizeof counts, counts.data()));
    return counts[0] == counts[1] && counts[2] == 0;
}

/// A tree's leaves kept, in place: every buffer the cloud carries a gaussian
/// at a time compacted to the gaussians whose `lodSize` is one
/// (usd/tree_leaves.slang), on the device; the CPU reads the count.
Result<void> keepTreeLeaves(gpu::ShaderLibrary& library, scene::CloudLoader& loader, const VtIntArray& sizes,
                            scene::GpuSplats& splats) {
    gpu::Device& device = library.device();
    auto byRecord = gpu::Buffer::fromSpan<int>(device, std::span<const int>(sizes.cdata(), sizes.size()),
                                               "tree.lodSize");
    if (!byRecord) return std::move(byRecord).error();
    auto lodSize = loader.keptOnly(splats, *byRecord, 1, "tree.lodSize.kept");
    if (!lodSize) return std::move(lodSize).error();
    const uint32_t n = splats.count;
    const auto make = [&](const char* entry) -> Result<gpu::ComputeKernel> {
        return gpu::ComputeKernel::create(library, "athenea/usd/tree_leaves", entry);
    };
    auto leaves = make("treeLeaves");
    if (!leaves) return std::move(leaves).error();
    auto gather = make("treeGather");
    if (!gather) return std::move(gather).error();
    auto prefix = gpu::PrefixSum::create(library);
    if (!prefix) return std::move(prefix).error();
    const auto words = [&](uint64_t count, const char* label) {
        gpu::BufferDesc desc;
        desc.bytes = std::max<uint64_t>(count, 1) * 4;
        desc.elementBytes = 4;
        desc.label = label;
        return gpu::Buffer::create(device, desc);
    };
    auto selected = words(n, "tree.selected");
    auto dest = words(n, "tree.dest");
    auto total = words(1, "tree.total");
    if (!selected) return std::move(selected).error();
    if (!dest) return std::move(dest).error();
    if (!total) return std::move(total).error();
    {
        gpu::CommandBatch batch(device);
        leaves->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) {
            c["lodSize"].setBinding(lodSize->rhi());
            c["selected"].setBinding(selected->rhi());
            for (const char* unused : {"dest", "source", "target"}) {
                c[unused].setBinding(dest->rhi());
            }
            c["params"]["count"].setData(n);
        });
        ATHENEA_TRY(prefix->apply(batch, *selected, *dest, *total, n));
        ATHENEA_TRY(batch.submit(true));
    }
    uint32_t kept = 0;
    ATHENEA_TRY(total->read(device, 0, sizeof kept, &kept));
    if (kept == 0) {
        return Error::make(ErrorCode::InvalidArgument, "{}: a merge tree with no leaf", splats.source);
    }
    // Every buffer a gaussian at a time, with its words a gaussian.
    std::vector<std::pair<gpu::Buffer*, uint32_t>> members = {
        {&splats.positions, 4}, {&splats.shape, 4}, {&splats.sh, splats.shWords},
        {&splats.pbr, 1}, {&splats.crypto, 1}, {&splats.transfer, splats.transferWords},
        {&splats.shadowBits, splats.shadowWords}, {&splats.origin, 1}, {&splats.normals, 1},
        {&splats.curvature, splats.curvaturePacked ? 1u : 3u}, {&splats.emission, 1}, {&splats.lobes, 3},
        {&splats.lightLayers, splats.lightLayerCount}};
    gpu::CommandBatch batch(device);
    for (auto& [member, perGaussian] : members) {
        if (!member->valid() || perGaussian == 0 || member->bytes() < uint64_t{n} * perGaussian * 4) {
            continue;
        }
        auto into = words(uint64_t{kept} * perGaussian, "tree.leaves");
        if (!into) return std::move(into).error();
        gather->dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) {
            c["lodSize"].setBinding(lodSize->rhi());
            c["selected"].setBinding(selected->rhi());
            c["dest"].setBinding(dest->rhi());
            c["source"].setBinding(member->rhi());
            c["target"].setBinding(into->rhi());
            c["params"]["count"].setData(n);
            c["params"]["words"].setData(perGaussian);
        });
        *member = std::move(*into);
    }
    batch.markDirty();
    ATHENEA_TRY(batch.submit(true));
    splats.count = kept;
    ++splats.revision;
    log::info("{}: a merge tree, {} leaves kept of {} gaussians", splats.source, kept, n);
    return ok();
}

}   // namespace

Result<scene::GpuSplats> uploadParticleField(gpu::ShaderLibrary& library, scene::CloudLoader& loader,
                                             const std::filesystem::path& path, const std::string& prim) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    UsdPrim field;
    if (!prim.empty()) {
        field = stage->GetPrimAtPath(SdfPath(prim));
    } else {
        for (const UsdPrim& candidate : stage->Traverse()) {
            if (candidate.IsA<UsdVolParticleField3DGaussianSplat>()) {
                field = candidate;
                break;
            }
        }
    }
    if (!field || !field.IsA<UsdVolParticleField3DGaussianSplat>()) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField{}", path.string(),
                           prim.empty() ? std::string() : " at " + prim);
    }
    // Each array as the file keeps it, float or half: the names hdAthenea's
    // ParticleField reads (ParticleField.cpp), here with their namespace.
    const auto get = [&](const char* name) {
        VtValue value;
        if (const UsdAttribute attribute = field.GetAttribute(TfToken(name))) {
            attribute.Get(&value);
        }
        return value;
    };
    const auto either = [&](const char* full, const char* half) {
        VtValue value = get(full);
        return streamOf(value).empty() ? get(half) : value;
    };
    const auto splat = [&](const char* name) { return get((std::string("primvars:athenea:splat:") + name).c_str()); };
    if (!splat("jointIndices").IsEmpty() || !get("primvars:skel:jointIndices").IsEmpty()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "{}: a skeleton carries this cloud, and levels of detail cannot merge what it moves",
                           field.GetPath().GetString());
    }
    ParticleFieldArrays a;
    a.positions = either("positions", "positionsh");
    a.orientations = either("orientations", "orientationsh");
    a.scales = either("scales", "scalesh");
    a.opacities = either("opacities", "opacitiesh");
    const VtValue degree = get("radiance:sphericalHarmonicsDegree");
    a.shDegree = degree.IsHolding<int>() ? degree.UncheckedGet<int>() : 0;
    a.shCoefficients = either("radiance:sphericalHarmonicsCoefficients", "radiance:sphericalHarmonicsCoefficientsh");
    a.metallic = splat("metallic");
    a.roughness = splat("roughness");
    a.transmission = splat("transmission");
    a.cryptoObject = splat("cryptoObject");
    a.transferDirect = splat("transferDirect");
    a.transferIndirect = splat("transferIndirect");
    a.transferReflected = splat("transferReflected");
    a.transferZonal = splat("transferZonal");
    a.thinWalled = splat("thinWalled");
    a.schlickMetal = splat("schlickMetal");
    a.materialRoughness = splat("materialRoughness");
    a.curvature = splat("curvature");
    a.shadowBits = splat("shadowBits");
    a.normals = splat("normal");
    const VtValue linear = splat("linear");
    a.linear = linear.IsHolding<bool>() && linear.UncheckedGet<bool>();
    a.emission = splat("emission");
    a.hardness = splat("hardness");
    a.specularWeight = splat("specularWeight");
    a.specularColour = splat("specularColor");
    a.specularIor = splat("specularIor");
    a.coatWeight = splat("coatWeight");
    a.coatRoughness = splat("coatRoughness");
    a.coatIor = splat("coatIor");
    a.sheenColour = splat("sheenColor");
    a.sheenRoughness = splat("sheenRoughness");
    a.coatDarkening = splat("coatDarkening");
    static const std::string kLayer = "primvars:athenea:splat:lightLayer:";
    for (const UsdAttribute& attribute : field.GetAttributes()) {
        const std::string& name = attribute.GetName().GetString();
        if (name.size() > kLayer.size() && name.compare(0, kLayer.size(), kLayer) == 0) {
            VtValue value;
            attribute.Get(&value);
            a.lightLayers.emplace_back(name.substr(kLayer.size()), value);
        }
    }
    const VtValue manifest = splat("cryptoManifest");
    if (manifest.IsHolding<std::string>()) {
        a.cryptoManifest = manifest.UncheckedGet<std::string>();
    }
    const scene::SplatStreams streams = splatStreams(a, field.GetPath().GetString());
    if (streams.count == 0) {
        return Error::make(ErrorCode::InvalidArgument, "{}: no gaussians", field.GetPath().GetString());
    }
    auto splats = loader.upload(streams);
    if (!splats) return std::move(splats).error();
    if (!streams.lightLayers.empty()) {
        ATHENEA_TRY(loader.uploadLightLayers(*splats, streams.lightLayers));
    }
    // A MERGE TREE (`lodTree`, athenea decimate --tree): its leaves alone,
    // the cloud the tree was built from. Its merges stand for runs of them
    // and would be drawn over them.
    const VtValue tree = splat("lodTree");
    // A CUT OF A TREE IS NOT A TREE: `decimate --cut-*` wrote its cuts with the
    // flag and the arrays of the tree they were cut from (until the SSF
    // branch), and a merge in a cut stands in place of leaves the file does
    // not hold -- keeping the leaves alone left holes (the example pawn's
    // glass head, 57 k of 292 k nodes). Its roots do not sum to its leaves
    // (treeIsWhole): it is drawn as it is, every node, as Hydra draws it.
    bool cut = false;
    if (tree.IsHolding<bool>() && tree.UncheckedGet<bool>()) {
        const VtValue parents = splat("lodParent");
        const VtValue sizes = splat("lodSize");
        if (parents.IsHolding<VtIntArray>() && sizes.IsHolding<VtIntArray>() &&
            parents.UncheckedGet<VtIntArray>().size() == sizes.UncheckedGet<VtIntArray>().size()) {
            auto whole = treeIsWhole(library, sizes.UncheckedGet<VtIntArray>(), parents.UncheckedGet<VtIntArray>());
            if (!whole) return std::move(whole).error();
            cut = !*whole;
        }
        if (cut) {
            log::warn("{}: marked a merge tree, but its roots do not stand for its leaves: a cut of one, drawn as "
                      "it is, every node",
                      field.GetPath().GetString());
        }
    }
    if (!cut && tree.IsHolding<bool>() && tree.UncheckedGet<bool>()) {
        const VtValue sizes = splat("lodSize");
        if (!sizes.IsHolding<VtIntArray>() || sizes.UncheckedGet<VtIntArray>().size() != streams.count) {
            return Error::make(ErrorCode::InvalidArgument, "{}: a merge tree without one lodSize a gaussian",
                               field.GetPath().GetString());
        }
        ATHENEA_TRY(keepTreeLeaves(library, loader, sizes.UncheckedGet<VtIntArray>(), *splats));
    }
    return splats;
}

Result<scene::GpuSplats> loadParticleField(scene::CloudLoader& loader, const std::filesystem::path& path,
                                           const std::string& prim, uint32_t maxDegree) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    UsdPrim field;
    if (!prim.empty()) {
        field = stage->GetPrimAtPath(SdfPath(prim));
    } else {
        for (const UsdPrim& candidate : stage->Traverse()) {
            if (candidate.IsA<UsdVolParticleField3DGaussianSplat>()) {
                field = candidate;
                break;
            }
        }
    }
    if (!field || !field.IsA<UsdVolParticleField3DGaussianSplat>()) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField{}", path.string(),
                           prim.empty() ? std::string() : " at " + prim);
    }
    // The earliest value: a cloud whose arrays are sampled has no default.
    const UsdTimeCode at = UsdTimeCode::EarliestTime();
    const auto get = [&](const std::string& name) {
        VtValue v;
        if (const UsdAttribute a = field.GetAttribute(TfToken(name))) {
            a.Get(&v, at);
        }
        return v;
    };
    const auto either = [&](const TfToken& full, const TfToken& half) {
        VtValue v = get(full.GetString());
        return v.IsEmpty() ? get(half.GetString()) : v;
    };
    const auto primvar = [&](const char* name) { return get(std::string("primvars:athenea:splat:") + name); };
    ParticleFieldArrays a;
    a.positions = either(UsdVolTokens->positions, UsdVolTokens->positionsh);
    a.orientations = either(UsdVolTokens->orientations, UsdVolTokens->orientationsh);
    a.scales = either(UsdVolTokens->scales, UsdVolTokens->scalesh);
    a.opacities = either(UsdVolTokens->opacities, UsdVolTokens->opacitiesh);
    const VtValue degree = get(UsdVolTokens->radianceSphericalHarmonicsDegree.GetString());
    a.shDegree = degree.IsHolding<int>() ? degree.UncheckedGet<int>() : 0;
    a.shCoefficients = either(UsdVolTokens->radianceSphericalHarmonicsCoefficients,
                              UsdVolTokens->radianceSphericalHarmonicsCoefficientsh);
    a.metallic = primvar("metallic");
    a.roughness = primvar("roughness");
    a.transmission = primvar("transmission");
    a.cryptoObject = primvar("cryptoObject");
    a.transferDirect = primvar("transferDirect");
    a.transferIndirect = primvar("transferIndirect");
    a.transferReflected = primvar("transferReflected");
    a.transferZonal = primvar("transferZonal");
    a.thinWalled = primvar("thinWalled");
    a.schlickMetal = primvar("schlickMetal");
    a.materialRoughness = primvar("materialRoughness");
    a.curvature = primvar("curvature");
    a.shadowBits = primvar("shadowBits");
    a.normals = primvar("normal");
    const VtValue linear = primvar("linear");
    a.linear = linear.IsHolding<bool>() && linear.UncheckedGet<bool>();
    a.emission = primvar("emission");
    a.hardness = primvar("hardness");
    a.specularWeight = primvar("specularWeight");
    a.specularColour = primvar("specularColor");
    a.specularIor = primvar("specularIor");
    a.coatWeight = primvar("coatWeight");
    a.coatRoughness = primvar("coatRoughness");
    a.coatIor = primvar("coatIor");
    a.sheenColour = primvar("sheenColor");
    a.sheenRoughness = primvar("sheenRoughness");
    a.coatDarkening = primvar("coatDarkening");
    const scene::SplatStreams streams = splatStreams(a, path.filename().string());
    return loader.upload(streams, maxDegree);
}

Result<SplatSkinning> readSplatSkinning(const std::filesystem::path& path, const std::string& prim) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    UsdPrim field;
    if (!prim.empty()) {
        field = stage->GetPrimAtPath(SdfPath(prim));
    } else {
        for (const UsdPrim& candidate : stage->Traverse()) {
            if (candidate.IsA<UsdVolParticleField3DGaussianSplat>()) {
                field = candidate;
                break;
            }
        }
    }
    if (!field) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField", path.string());
    }
    const auto attribute = [&](std::initializer_list<const char*> names) {
        for (const char* n : names) {
            if (UsdAttribute a = field.GetAttribute(TfToken(n)); a && a.HasValue()) return a;
        }
        return UsdAttribute();
    };
    const UsdTimeCode at = UsdTimeCode::EarliestTime();
    VtIntArray indices;
    VtFloatArray weights;
    UsdAttribute ia = attribute({"primvars:athenea:splat:jointIndices", "primvars:skel:jointIndices"});
    UsdAttribute wa = attribute({"primvars:athenea:splat:jointWeights", "primvars:skel:jointWeights"});
    if (!ia || !wa || !ia.Get(&indices, at) || !wa.Get(&weights, at) || indices.size() != weights.size()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': no joints and weights a gaussian", path.string());
    }
    SplatSkinning s;
    if (UsdGeomPrimvar(ia).GetElementSize() != 4) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': four joints a gaussian are read, not {}", path.string(),
                           UsdGeomPrimvar(ia).GetElementSize());
    }
    s.influences.resize(indices.size() * 2);
    for (size_t k = 0; k < indices.size(); ++k) {
        s.influences[2 * k] = static_cast<float>(indices[k]);   // the skinner's (joint, weight) pair
        s.influences[2 * k + 1] = weights[k];
    }
    if (UsdAttribute ga = attribute({"primvars:athenea:splat:jointWeightGradients"})) {
        VtHalfArray halves;
        if (ga.Get(&halves, at)) {
            s.weightGradients.resize((halves.size() + 1) / 2, 0u);
            for (size_t k = 0; k < halves.size(); ++k) {
                s.weightGradients[k / 2] |= uint32_t{halves[k].bits()} << (16 * (k & 1));
            }
        }
    }
    if (UsdAttribute ba = attribute({"primvars:athenea:splat:geomBindTransform", "primvars:skel:geomBindTransform"})) {
        GfMatrix4d m;
        if (ba.Get(&m, at)) {
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) s.geomBindTransform[size_t(r * 4 + c)] = static_cast<float>(m[r][c]);
        }
    }
    UsdAttribute xa = attribute({"primvars:athenea:splat:skinningXforms"});
    if (!xa) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': no joint matrices (skinningXforms)", path.string());
    }
    std::vector<double> times;
    xa.GetTimeSamples(&times);
    if (times.empty()) times.push_back(UsdTimeCode::Default().GetValue());
    for (const double t : times) {
        VtMatrix4dArray m;
        if (!xa.Get(&m, t)) continue;
        if (s.joints == 0) s.joints = static_cast<uint32_t>(m.size());
        if (m.size() != s.joints) continue;
        for (size_t j = 0; j < m.size(); ++j)
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) s.xforms.push_back(static_cast<float>(m[j][r][c]));
        s.times.push_back(t);
    }
    return s;
}

Result<io::RawSplats> readParticleFieldRecords(const std::filesystem::path& path, const std::string& prim,
                                               std::string* where, bool* moved) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    UsdVolParticleField3DGaussianSplat field;
    if (!prim.empty()) {
        field = UsdVolParticleField3DGaussianSplat(stage->GetPrimAtPath(SdfPath(prim)));
    } else {
        for (const UsdPrim& candidate : stage->Traverse()) {
            if (candidate.IsA<UsdVolParticleField3DGaussianSplat>()) {
                field = UsdVolParticleField3DGaussianSplat(candidate);
                break;
            }
        }
    }
    if (!field) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField{}", path.string(),
                           prim.empty() ? std::string() : " at " + prim);
    }
    VtVec3fArray positions;
    VtQuatfArray orientations;
    VtQuathArray orientationsHalf;
    VtVec3fArray scales;
    VtFloatArray opacities;
    VtVec3fArray coefficients;
    int degree = 0;
    // The earliest value: a cloud whose arrays are sampled has no default.
    const UsdTimeCode at = UsdTimeCode::EarliestTime();
    field.GetPositionsAttr().Get(&positions, at);
    if (!field.GetOrientationsAttr().Get(&orientations, at) && field.GetOrientationsAttr().Get(&orientationsHalf, at)) {
        orientations.reserve(orientationsHalf.size());
        for (const GfQuath& q : orientationsHalf) {
            orientations.push_back(GfQuatf(q));
        }
    }
    field.GetScalesAttr().Get(&scales, at);
    field.GetOpacitiesAttr().Get(&opacities, at);
    field.GetRadianceSphericalHarmonicsDegreeAttr().Get(&degree, at);
    field.GetRadianceSphericalHarmonicsCoefficientsAttr().Get(&coefficients, at);
    const size_t n = positions.size();
    if (n == 0 || orientations.size() != n || scales.size() != n || opacities.size() != n) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': a ParticleField needs one position, orientation, scale "
                           "and opacity a gaussian", field.GetPath().GetString());
    }
    const uint32_t perSplat = static_cast<uint32_t>((degree + 1) * (degree + 1));
    if (coefficients.size() != n * perSplat) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': {} harmonic coefficients for {} gaussians at degree {}",
                           field.GetPath().GetString(), coefficients.size(), n, degree);
    }
    // Three floats a gaussian of a primvar, where the field keeps one: a
    // shorter array is no array.
    const auto threes = [&](const char* name) {
        VtVec3fArray out;
        const UsdGeomPrimvar primvar = UsdGeomPrimvarsAPI(field.GetPrim()).GetPrimvar(TfToken(name));
        VtValue value;
        if (primvar && primvar.Get(&value, at)) {
            if (value.IsHolding<VtVec3fArray>()) {
                out = value.UncheckedGet<VtVec3fArray>();
            } else if (value.IsHolding<VtVec3hArray>()) {
                for (const GfVec3h& h : value.UncheckedGet<VtVec3hArray>()) {
                    out.push_back(GfVec3f(h));
                }
            }
        }
        if (out.size() != n) {
            out.clear();
        }
        return out;
    };
    // The shading normal and the radiance given off, where the field keeps
    // them: three floats more a record each, after the harmonics.
    const VtVec3fArray normals = threes("athenea:splat:normal");
    const VtVec3fArray emissions = threes("athenea:splat:emission");
    io::RawSplats raw;
    raw.source = path.string();
    // The space its colours are in: light where the stage says so, the sRGB
    // of a capture where it does not.
    // `primvars:athenea:splat:linear`, or USD's colour space for the
    // harmonics where that is not authored (fieldColoursLinear).
    raw.linear = fieldColoursLinear(field.GetPrim()).value_or(false);
    io::SplatEncoding& e = raw.encoding;
    const uint32_t keep = perSplat - 1;
    e.floatsPerRecord = 14 + 3 * keep + (normals.empty() ? 0 : 3) + (emissions.empty() ? 0 : 3);
    if (!normals.empty()) {
        e.normal = 14 + 3 * keep;
    }
    if (!emissions.empty()) {
        e.emission = 14 + 3 * keep + (normals.empty() ? 0 : 3);
    }
    e.x = 0; e.y = 1; e.z = 2; e.opacity = 3;
    e.scale0 = 4; e.scale1 = 5; e.scale2 = 6;
    e.rotW = 7; e.rotX = 8; e.rotY = 9; e.rotZ = 10;
    e.dc0 = 11; e.dc1 = 12; e.dc2 = 13;
    e.restBase = 14;
    e.restPerColour = keep;
    e.restColourOuter = 0;
    e.opacity_ = io::SplatEncoding::Opacity::Linear;
    e.scale_ = io::SplatEncoding::Scale::Linear;
    raw.count = static_cast<uint32_t>(n);
    raw.records.resize(n * e.floatsPerRecord);
    for (size_t i = 0; i < n; ++i) {
        float* r = raw.records.data() + i * e.floatsPerRecord;
        r[0] = positions[i][0];
        r[1] = positions[i][1];
        r[2] = positions[i][2];
        r[3] = opacities[i];
        r[4] = scales[i][0];
        r[5] = scales[i][1];
        r[6] = scales[i][2];
        r[7] = orientations[i].GetReal();
        r[8] = orientations[i].GetImaginary()[0];
        r[9] = orientations[i].GetImaginary()[1];
        r[10] = orientations[i].GetImaginary()[2];
        for (uint32_t k = 0; k < perSplat; ++k) {
            const GfVec3f& c = coefficients[i * perSplat + k];
            r[11 + 3 * k] = c[0];
            r[12 + 3 * k] = c[1];
            r[13 + 3 * k] = c[2];
        }
        if (!normals.empty()) {
            r[e.normal] = normals[i][0];
            r[e.normal + 1] = normals[i][1];
            r[e.normal + 2] = normals[i][2];
        }
        if (!emissions.empty()) {
            r[e.emission] = emissions[i][0];
            r[e.emission + 1] = emissions[i][1];
            r[e.emission + 2] = emissions[i][2];
        }
    }
    if (where != nullptr) {
        *where = field.GetPath().GetString();
    }
    if (moved != nullptr) {
        UsdGeomXformCache cache;
        *moved = cache.GetLocalToWorldTransform(field.GetPrim()) != GfMatrix4d(1.0);
    }
    return raw;
}

namespace {

/// The words of one array, however USD typed it: floats as floats (halves
/// and doubles widened -- a format's own types, not arithmetic on the data),
/// ints as ints, a quaternion real first. `false` for a type no gaussian
/// carries.
template <typename T>
float floatOf(const T& v) {
    return static_cast<float>(v);
}

template <typename Array, size_t Components>
void wordsOfVectors(const Array& array, std::vector<uint32_t>& words, bool integer) {
    words.reserve(array.size() * Components);
    for (const auto& element : array) {
        for (size_t c = 0; c < Components; ++c) {
            if (integer) {
                words.push_back(static_cast<uint32_t>(element[c]));
            } else {
                const float f = floatOf(element[c]);
                uint32_t w;
                std::memcpy(&w, &f, 4);
                words.push_back(w);
            }
        }
    }
}

template <typename Array>
void wordsOfScalars(const Array& array, std::vector<uint32_t>& words, bool integer) {
    words.reserve(array.size());
    for (const auto& element : array) {
        if (integer) {
            words.push_back(static_cast<uint32_t>(element));
        } else {
            const float f = floatOf(element);
            uint32_t w;
            std::memcpy(&w, &f, 4);
            words.push_back(w);
        }
    }
}

template <typename Quats>
void wordsOfQuats(const Quats& array, std::vector<uint32_t>& words) {
    words.reserve(array.size() * 4);
    for (const auto& q : array) {
        const float parts[4] = {floatOf(q.GetReal()), floatOf(q.GetImaginary()[0]), floatOf(q.GetImaginary()[1]),
                                floatOf(q.GetImaginary()[2])};
        for (const float f : parts) {
            uint32_t w;
            std::memcpy(&w, &f, 4);
            words.push_back(w);
        }
    }
}

/// Components an element of `value` has, and whether they are integers; 0
/// for a type this does not carry.
uint32_t componentsOf(const VtValue& value, bool& integer) {
    integer = false;
    if (value.IsHolding<VtFloatArray>() || value.IsHolding<VtHalfArray>() || value.IsHolding<VtDoubleArray>()) return 1;
    if (value.IsHolding<VtVec2fArray>() || value.IsHolding<VtVec2hArray>() || value.IsHolding<VtVec2dArray>()) return 2;
    if (value.IsHolding<VtVec3fArray>() || value.IsHolding<VtVec3hArray>() || value.IsHolding<VtVec3dArray>()) return 3;
    if (value.IsHolding<VtVec4fArray>() || value.IsHolding<VtVec4hArray>() || value.IsHolding<VtVec4dArray>() ||
        value.IsHolding<VtQuatfArray>() || value.IsHolding<VtQuathArray>()) {
        return 4;
    }
    integer = true;
    if (value.IsHolding<VtIntArray>() || value.IsHolding<VtUIntArray>()) return 1;
    if (value.IsHolding<VtVec2iArray>()) return 2;
    if (value.IsHolding<VtVec3iArray>()) return 3;
    if (value.IsHolding<VtVec4iArray>()) return 4;
    integer = false;
    return 0;
}

size_t lengthOf(const VtValue& value) {
    return value.GetArraySize();
}

std::vector<uint32_t> wordsOf(const VtValue& v) {
    std::vector<uint32_t> w;
    if (v.IsHolding<VtFloatArray>()) wordsOfScalars(v.UncheckedGet<VtFloatArray>(), w, false);
    else if (v.IsHolding<VtHalfArray>()) wordsOfScalars(v.UncheckedGet<VtHalfArray>(), w, false);
    else if (v.IsHolding<VtDoubleArray>()) wordsOfScalars(v.UncheckedGet<VtDoubleArray>(), w, false);
    else if (v.IsHolding<VtVec2fArray>()) wordsOfVectors<VtVec2fArray, 2>(v.UncheckedGet<VtVec2fArray>(), w, false);
    else if (v.IsHolding<VtVec2hArray>()) wordsOfVectors<VtVec2hArray, 2>(v.UncheckedGet<VtVec2hArray>(), w, false);
    else if (v.IsHolding<VtVec2dArray>()) wordsOfVectors<VtVec2dArray, 2>(v.UncheckedGet<VtVec2dArray>(), w, false);
    else if (v.IsHolding<VtVec3fArray>()) wordsOfVectors<VtVec3fArray, 3>(v.UncheckedGet<VtVec3fArray>(), w, false);
    else if (v.IsHolding<VtVec3hArray>()) wordsOfVectors<VtVec3hArray, 3>(v.UncheckedGet<VtVec3hArray>(), w, false);
    else if (v.IsHolding<VtVec3dArray>()) wordsOfVectors<VtVec3dArray, 3>(v.UncheckedGet<VtVec3dArray>(), w, false);
    else if (v.IsHolding<VtVec4fArray>()) wordsOfVectors<VtVec4fArray, 4>(v.UncheckedGet<VtVec4fArray>(), w, false);
    else if (v.IsHolding<VtVec4hArray>()) wordsOfVectors<VtVec4hArray, 4>(v.UncheckedGet<VtVec4hArray>(), w, false);
    else if (v.IsHolding<VtVec4dArray>()) wordsOfVectors<VtVec4dArray, 4>(v.UncheckedGet<VtVec4dArray>(), w, false);
    else if (v.IsHolding<VtQuatfArray>()) wordsOfQuats(v.UncheckedGet<VtQuatfArray>(), w);
    else if (v.IsHolding<VtQuathArray>()) wordsOfQuats(v.UncheckedGet<VtQuathArray>(), w);
    else if (v.IsHolding<VtIntArray>()) wordsOfScalars(v.UncheckedGet<VtIntArray>(), w, true);
    else if (v.IsHolding<VtUIntArray>()) wordsOfScalars(v.UncheckedGet<VtUIntArray>(), w, true);
    else if (v.IsHolding<VtVec2iArray>()) wordsOfVectors<VtVec2iArray, 2>(v.UncheckedGet<VtVec2iArray>(), w, true);
    else if (v.IsHolding<VtVec3iArray>()) wordsOfVectors<VtVec3iArray, 3>(v.UncheckedGet<VtVec3iArray>(), w, true);
    else if (v.IsHolding<VtVec4iArray>()) wordsOfVectors<VtVec4iArray, 4>(v.UncheckedGet<VtVec4iArray>(), w, true);
    return w;
}

float floatAt(const std::vector<uint32_t>& words, size_t k) {
    float f;
    std::memcpy(&f, &words[k], 4);
    return f;
}

template <typename Array, size_t Components>
VtValue vectorsOf(const std::vector<uint32_t>& words, bool integer) {
    Array out(words.size() / Components);
    for (size_t e = 0; e < out.size(); ++e) {
        for (size_t c = 0; c < Components; ++c) {
            using Scalar = std::decay_t<decltype(out[e][c])>;
            out[e][c] = integer ? static_cast<Scalar>(static_cast<int32_t>(words[e * Components + c]))
                                : static_cast<Scalar>(floatAt(words, e * Components + c));
        }
    }
    return VtValue(out);
}

template <typename Array>
VtValue scalarsOf(const std::vector<uint32_t>& words, bool integer) {
    Array out(words.size());
    for (size_t e = 0; e < out.size(); ++e) {
        using Scalar = std::decay_t<decltype(out[e])>;
        out[e] = integer ? static_cast<Scalar>(static_cast<int32_t>(words[e])) : static_cast<Scalar>(floatAt(words, e));
    }
    return VtValue(out);
}

template <typename Array, typename Quat, typename Scalar>
VtValue quatsOf(const std::vector<uint32_t>& words) {
    Array out(words.size() / 4);
    for (size_t e = 0; e < out.size(); ++e) {
        out[e] = Quat(Scalar(floatAt(words, e * 4)), Scalar(floatAt(words, e * 4 + 1)), Scalar(floatAt(words, e * 4 + 2)),
                      Scalar(floatAt(words, e * 4 + 3)));
    }
    return VtValue(out);
}

/// Words back into the array type `like` holds.
VtValue valueLike(const VtValue& like, const std::vector<uint32_t>& w) {
    if (like.IsHolding<VtFloatArray>()) return scalarsOf<VtFloatArray>(w, false);
    if (like.IsHolding<VtHalfArray>()) return scalarsOf<VtHalfArray>(w, false);
    if (like.IsHolding<VtDoubleArray>()) return scalarsOf<VtDoubleArray>(w, false);
    if (like.IsHolding<VtVec2fArray>()) return vectorsOf<VtVec2fArray, 2>(w, false);
    if (like.IsHolding<VtVec2hArray>()) return vectorsOf<VtVec2hArray, 2>(w, false);
    if (like.IsHolding<VtVec2dArray>()) return vectorsOf<VtVec2dArray, 2>(w, false);
    if (like.IsHolding<VtVec3fArray>()) return vectorsOf<VtVec3fArray, 3>(w, false);
    if (like.IsHolding<VtVec3hArray>()) return vectorsOf<VtVec3hArray, 3>(w, false);
    if (like.IsHolding<VtVec3dArray>()) return vectorsOf<VtVec3dArray, 3>(w, false);
    if (like.IsHolding<VtVec4fArray>()) return vectorsOf<VtVec4fArray, 4>(w, false);
    if (like.IsHolding<VtVec4hArray>()) return vectorsOf<VtVec4hArray, 4>(w, false);
    if (like.IsHolding<VtVec4dArray>()) return vectorsOf<VtVec4dArray, 4>(w, false);
    if (like.IsHolding<VtQuatfArray>()) return quatsOf<VtQuatfArray, GfQuatf, float>(w);
    if (like.IsHolding<VtQuathArray>()) return quatsOf<VtQuathArray, GfQuath, GfHalf>(w);
    if (like.IsHolding<VtIntArray>()) return scalarsOf<VtIntArray>(w, true);
    if (like.IsHolding<VtUIntArray>()) return scalarsOf<VtUIntArray>(w, true);
    if (like.IsHolding<VtVec2iArray>()) return vectorsOf<VtVec2iArray, 2>(w, true);
    if (like.IsHolding<VtVec3iArray>()) return vectorsOf<VtVec3iArray, 3>(w, true);
    if (like.IsHolding<VtVec4iArray>()) return vectorsOf<VtVec4iArray, 4>(w, true);
    return VtValue();
}

UsdVolParticleField3DGaussianSplat fieldOn(const UsdStageRefPtr& stage, const std::string& prim) {
    if (!prim.empty()) {
        return UsdVolParticleField3DGaussianSplat(stage->GetPrimAtPath(SdfPath(prim)));
    }
    for (const UsdPrim& candidate : stage->Traverse()) {
        if (candidate.IsA<UsdVolParticleField3DGaussianSplat>()) {
            return UsdVolParticleField3DGaussianSplat(candidate);
        }
    }
    return UsdVolParticleField3DGaussianSplat();
}

/// The schema's own arrays, which a decimation writes from the gaussians.
bool isSchemaArray(const TfToken& name) {
    static const std::set<TfToken> schema{TfToken("positions"), TfToken("orientations"), TfToken("orientationsh"),
                                          TfToken("scales"), TfToken("opacities"),
                                          TfToken("radiance:sphericalHarmonicsCoefficients"), TfToken("extent")};
    return schema.contains(name);
}

}   // namespace

Result<SplatSources> readSplatSources(const std::filesystem::path& path, const std::string& prim) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    const UsdVolParticleField3DGaussianSplat field = fieldOn(stage, prim);
    if (!field) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField", path.string());
    }
    const UsdGeomPrimvarsAPI primvars(field.GetPrim());
    SplatSources out;
    VtIntArray mesh, triangle;
    VtVec2iArray cell, id;
    VtVec2fArray uv;
    VtStringArray meshes;
    if (!primvars.GetPrimvar(TfToken("athenea:splat:sourceMesh")).Get(&mesh) || mesh.empty()) {
        return Error::make(ErrorCode::NotFound, "'{}' carries no source coordinates (primvars:athenea:splat:sourceMesh)",
                           path.string());
    }
    primvars.GetPrimvar(TfToken("athenea:splat:sourceTriangle")).Get(&triangle);
    primvars.GetPrimvar(TfToken("athenea:splat:sourceCell")).Get(&cell);
    primvars.GetPrimvar(TfToken("athenea:splat:sourceUv")).Get(&uv);
    primvars.GetPrimvar(TfToken("athenea:splat:sourceId")).Get(&id);
    primvars.GetPrimvar(TfToken("athenea:splat:sourceMeshes")).Get(&meshes);
    const size_t n = mesh.size();
    out.mesh.assign(mesh.begin(), mesh.end());
    out.triangle.assign(n, 0);
    out.cell.assign(n * 2, 0);
    out.uv.assign(n * 2, std::numeric_limits<float>::quiet_NaN());
    out.id.assign(n * 2, 0u);
    for (size_t i = 0; i < n; ++i) {
        if (triangle.size() == n) out.triangle[i] = triangle[i];
        if (cell.size() == n) {
            out.cell[i * 2] = cell[i][0];
            out.cell[i * 2 + 1] = cell[i][1];
        }
        if (uv.size() == n) {
            out.uv[i * 2] = uv[i][0];
            out.uv[i * 2 + 1] = uv[i][1];
        }
        if (id.size() == n) {
            out.id[i * 2] = static_cast<uint32_t>(id[i][0]);
            out.id[i * 2 + 1] = static_cast<uint32_t>(id[i][1]);
        }
    }
    out.meshes.assign(meshes.begin(), meshes.end());
    return out;
}

Result<std::vector<GaussianArray>> readGaussianArrays(const std::filesystem::path& path, const std::string& prim,
                                                     uint32_t count) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
    }
    const UsdVolParticleField3DGaussianSplat field = fieldOn(stage, prim);
    if (!field || count == 0) {
        return Error::make(ErrorCode::NotFound, "'{}' has no gaussian ParticleField", path.string());
    }
    std::vector<GaussianArray> out;
    const UsdGeomPrimvarsAPI primvars(field.GetPrim());
    for (const UsdAttribute& attribute : field.GetPrim().GetAuthoredAttributes()) {
        const TfToken name = attribute.GetName();
        std::vector<double> times;
        attribute.GetTimeSamples(&times);
        // The schema's arrays are written from the gaussians -- unless they
        // move, when every sample is merged as any other array's.
        if (isSchemaArray(name) && times.empty()) {
            continue;
        }
        if (name == TfToken("extent")) {
            continue;
        }
        VtValue value;
        if (!attribute.Get(&value, UsdTimeCode::EarliestTime()) || !value.IsArrayValued()) {
            continue;
        }
        GaussianArray array;
        array.name = name.GetString();
        array.typeName = attribute.GetTypeName().GetAsToken().GetString();
        const uint32_t components = componentsOf(value, array.integer);
        if (components == 0) {
            continue;
        }
        const UsdGeomPrimvar primvar = primvars.GetPrimvar(UsdGeomPrimvar::StripPrimvarsName(name));
        if (UsdGeomPrimvar::IsPrimvar(attribute)) {
            const TfToken interpolation = primvar.GetInterpolation();
            if (interpolation != UsdGeomTokens->vertex && interpolation != UsdGeomTokens->varying) {
                continue;   // constant or uniform: one for the field, copied as it is
            }
            if (primvar.IsIndexed()) {
                athenea::log::info("decimate: '{}' is indexed, which a gaussian's own values are not; left as it is",
                               array.name);
                continue;
            }
            array.interpolation = interpolation.GetString();
            array.elementSize = static_cast<uint32_t>(std::max(primvar.GetElementSize(), 1));
        }
        const size_t length = lengthOf(value);
        if (length != size_t{count} * array.elementSize) {
            if (!array.interpolation.empty()) {
                athenea::log::info("decimate: '{}' has {} values for {} gaussians; left as it is", array.name, length,
                               count);
            }
            continue;   // not a gaussian's
        }
        array.width = components * array.elementSize;
        array.values.push_back(wordsOf(value));
        array.times = times;
        for (const double t : times) {
            VtValue sample;
            attribute.Get(&sample, UsdTimeCode(t));
            if (lengthOf(sample) != length) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "'{}' changes length at time {}: a gaussian's array cannot be decimated", array.name,
                                   t);
            }
            array.values.push_back(wordsOf(sample));
        }
        out.push_back(std::move(array));
    }
    return out;
}

Result<void> writeTreeOpacities(const std::filesystem::path& input, const std::filesystem::path& output,
                                const std::string& prim, const std::vector<float>& opacities,
                                const std::string& renameFrom, const std::string& renameTo,
                                const std::vector<GaussianArray>& added) {
    SdfLayerRefPtr source = SdfLayer::FindOrOpen(input.string());
    if (!source) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", input.string());
    }
    if (!source->Export(output.string())) {
        return Error::make(ErrorCode::IoFailure, "cannot write '{}'", output.string());
    }
    SdfLayerRefPtr copy = SdfLayer::FindOrOpen(output.string());
    if (!copy) {
        return Error::make(ErrorCode::IoFailure, "cannot reopen '{}'", output.string());
    }
    copy->Reload(true);
    if (std::filesystem::absolute(input).parent_path() != std::filesystem::absolute(output).parent_path()) {
        UsdUtilsModifyAssetPaths(copy, [&](const std::string& asset) {
            if (asset.empty() || !std::filesystem::path(asset).is_relative()) {
                return asset;
            }
            return SdfComputeAssetPathRelativeToLayer(source, asset);
        });
    }
    UsdStageRefPtr stage = UsdStage::Open(copy);
    UsdVolParticleField3DGaussianSplat field = stage ? fieldOn(stage, prim) : UsdVolParticleField3DGaussianSplat();
    if (!field) {
        return Error::make(ErrorCode::NotFound, "'{}': no gaussian ParticleField to write into", output.string());
    }
    stage->SetEditTarget(stage->GetRootLayer());
    VtFloatArray values;
    if (!field.GetOpacitiesAttr().Get(&values) || values.size() != opacities.size()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': {} opacities, the tree has {} gaussians", input.string(),
                           values.size(), opacities.size());
    }
    for (size_t k = 0; k < values.size(); ++k) {
        if (!std::isnan(opacities[k])) {
            values[k] = opacities[k];
        }
    }
    field.GetOpacitiesAttr().Set(values);
    const UsdAttribute from = renameFrom.empty() ? UsdAttribute() : field.GetPrim().GetAttribute(TfToken(renameFrom));
    VtValue moved;
    if (!renameFrom.empty() && from && from.Get(&moved)) {
        UsdGeomPrimvarsAPI(field.GetPrim())
            .CreatePrimvar(TfToken(renameTo.substr(std::string("primvars:").size())), from.GetTypeName(),
                           UsdGeomTokens->vertex)
            .Set(moved);
        field.GetPrim().RemoveProperty(TfToken(renameFrom));
    }
    for (const GaussianArray& a : added) {
        if (a.values.empty()) {
            continue;
        }
        const TfToken name(a.name.substr(std::string("primvars:").size()));
        const TfToken interpolation(a.interpolation.empty() ? "vertex" : a.interpolation);
        if (a.typeName == "float[]") {
            VtFloatArray v(a.values[0].size());
            std::memcpy(v.data(), a.values[0].data(), v.size() * sizeof(float));
            UsdGeomPrimvarsAPI(field.GetPrim())
                .CreatePrimvar(name, SdfValueTypeNames->FloatArray, interpolation)
                .Set(VtValue(v));
            continue;
        }
        VtIntArray v(a.values[0].size());
        for (size_t k = 0; k < v.size(); ++k) {
            v[k] = static_cast<int>(a.values[0][k]);
        }
        UsdGeomPrimvarsAPI(field.GetPrim()).CreatePrimvar(name, SdfValueTypeNames->IntArray, interpolation).Set(VtValue(v));
    }
    if (!copy->Save()) {
        return Error::make(ErrorCode::IoFailure, "cannot save '{}'", output.string());
    }
    return ok();
}

Result<void> writeDecimatedStage(const std::filesystem::path& input, const std::filesystem::path& output,
                                 const std::string& prim, const std::filesystem::path& gaussians,
                                 const std::vector<GaussianArray>& arrays, const std::vector<std::string>& drop) {
    SdfLayerRefPtr source = SdfLayer::FindOrOpen(input.string());
    if (!source) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}'", input.string());
    }
    if (!source->Export(output.string())) {
        return Error::make(ErrorCode::IoFailure, "cannot write '{}'", output.string());
    }
    SdfLayerRefPtr copy = SdfLayer::FindOrOpen(output.string());
    if (!copy) {
        return Error::make(ErrorCode::IoFailure, "cannot reopen '{}'", output.string());
    }
    copy->Reload(true);
    // Anchored where they came from: a copy elsewhere would lose every
    // relative path -- a texture, a sublayer, the skeleton's layer.
    if (std::filesystem::absolute(input).parent_path() != std::filesystem::absolute(output).parent_path()) {
        UsdUtilsModifyAssetPaths(copy, [&](const std::string& asset) {
            if (asset.empty() || !std::filesystem::path(asset).is_relative()) {
                return asset;
            }
            return SdfComputeAssetPathRelativeToLayer(source, asset);
        });
        copy->Save();
    }
    UsdStageRefPtr stage = UsdStage::Open(copy);
    UsdStageRefPtr kept = UsdStage::Open(gaussians.string());
    if (!stage || !kept) {
        return Error::make(ErrorCode::IoFailure, "cannot open '{}' or '{}'", output.string(), gaussians.string());
    }
    UsdVolParticleField3DGaussianSplat field = fieldOn(stage, prim);
    const UsdVolParticleField3DGaussianSplat fewer = fieldOn(kept, "/World/Splats");
    if (!field || !fewer) {
        return Error::make(ErrorCode::NotFound, "'{}': no gaussian ParticleField to write into", output.string());
    }
    stage->SetEditTarget(stage->GetRootLayer());
    // What the caller says no longer holds of these gaussians (a tree's
    // bookkeeping, for gaussians that are no longer its nodes).
    for (const std::string& name : drop) {
        field.GetPrim().RemoveProperty(TfToken(name));
    }
    // The schema's own arrays, as the gaussians are now.
    for (const char* name : {"positions", "orientations", "scales", "opacities",
                             "radiance:sphericalHarmonicsCoefficients", "radiance:sphericalHarmonicsDegree",
                             "extent"}) {
        const UsdAttribute from = fewer.GetPrim().GetAttribute(TfToken(name));
        VtValue value;
        if (!from || !from.Get(&value)) {
            continue;
        }
        UsdAttribute to = field.GetPrim().GetAttribute(TfToken(name));
        if (!to) {
            to = field.GetPrim().CreateAttribute(TfToken(name), from.GetTypeName());
        }
        // A half orientation where the file had one: the value, retyped.
        if (to.GetTypeName() != from.GetTypeName() && value.IsHolding<VtQuatfArray>() &&
            to.GetTypeName() == SdfValueTypeNames->QuathArray) {
            VtQuathArray halves;
            for (const GfQuatf& q : value.UncheckedGet<VtQuatfArray>()) {
                halves.push_back(GfQuath(q));
            }
            value = VtValue(halves);
        }
        to.Set(value);
    }
    if (field.GetPrim().HasAttribute(TfToken("orientationsh")) && fewer.GetOrientationsAttr()) {
        field.GetPrim().RemoveProperty(TfToken("orientationsh"));
    }
    // The constants the decimation says about what it wrote: surfels among
    // the gaussians, a merge tree.
    for (const char* name : {"primvars:athenea:splat:surfel", "primvars:athenea:splat:lodTree"}) {
        const UsdAttribute from = fewer.GetPrim().GetAttribute(TfToken(name));
        bool value = false;
        if (from && from.Get(&value) && value) {
            field.GetPrim().CreateAttribute(TfToken(name), SdfValueTypeNames->Bool, false).Set(true);
        } else if (std::string(name) == "primvars:athenea:splat:lodTree") {
            // What was written is not a tree (a cut of one, a decimation): the
            // copy must not say it is, or a reader keeps its "leaves" alone.
            field.GetPrim().RemoveProperty(TfToken(name));
        }
    }
    // Everything else a gaussian carries, merged.
    for (const GaussianArray& array : arrays) {
        UsdAttribute to = field.GetPrim().GetAttribute(TfToken(array.name));
        if (!to && array.times.empty() && !array.values.empty() &&
            (array.typeName == "float[]" || array.typeName == "int[]")) {
            // One the source did not have -- what the decimation adds (the
            // coverage, the tree): a primvar a gaussian, as its words say.
            const bool integer = array.typeName == "int[]";
            UsdGeomPrimvar primvar = UsdGeomPrimvarsAPI(field.GetPrim())
                                         .CreatePrimvar(TfToken(array.name.substr(std::string("primvars:").size())),
                                                        integer ? SdfValueTypeNames->IntArray
                                                                : SdfValueTypeNames->FloatArray,
                                                        UsdGeomTokens->vertex);
            if (integer) {
                VtIntArray v(array.values[0].size());
                for (size_t k = 0; k < v.size(); ++k) {
                    v[k] = static_cast<int>(array.values[0][k]);
                }
                primvar.Set(v);
            } else {
                VtFloatArray v(array.values[0].size());
                for (size_t k = 0; k < v.size(); ++k) {
                    std::memcpy(&v[k], &array.values[0][k], 4);
                }
                primvar.Set(v);
            }
            continue;
        }
        if (!to) {
            continue;
        }
        VtValue like;
        to.Get(&like, UsdTimeCode::EarliestTime());
        if (!array.times.empty()) {
            to.Clear();   // the samples are the merged ones, every one of them
            for (size_t k = 0; k < array.times.size(); ++k) {
                to.Set(valueLike(like, array.values[k + 1]), UsdTimeCode(array.times[k]));
            }
        } else {
            to.Set(valueLike(like, array.values[0]));
        }
    }
    // Written whole, not saved over: a crate saved in place appends what
    // changed and keeps what it replaced, and a copy of a 600k cloud cut to
    // 55k came out larger than the cloud (366 MB against 335).
    const std::filesystem::path fresh = output.string() + ".fresh" + output.extension().string();
    if (!stage->GetRootLayer()->Export(fresh.string())) {
        return Error::make(ErrorCode::IoFailure, "cannot write '{}'", fresh.string());
    }
    std::error_code moved;
    std::filesystem::rename(fresh, output, moved);
    if (moved) {
        return Error::make(ErrorCode::IoFailure, "cannot replace '{}': {}", output.string(), moved.message());
    }
    return ok();
}

Result<void> writeLodAssembly(const std::filesystem::path& path, const std::vector<LodLevelFile>& levels,
                              const std::string& group) {
    if (levels.empty()) {
        return Error(ErrorCode::InvalidArgument, "a level of detail assembly needs at least one level");
    }
    const UsdStageRefPtr finest = UsdStage::Open(levels.front().path.string());
    if (!finest) {
        return Error::make(ErrorCode::IoFailure, "'{}': cannot open the finest level", levels.front().path.string());
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    const UsdStageRefPtr stage = UsdStage::CreateNew(path.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot create '{}'", path.string());
    }
    UsdGeomSetStageUpAxis(stage, UsdGeomGetStageUpAxis(finest));
    UsdGeomSetStageMetersPerUnit(stage, UsdGeomGetStageMetersPerUnit(finest));
    if (finest->HasAuthoredTimeCodeRange()) {
        stage->SetStartTimeCode(finest->GetStartTimeCode());
        stage->SetEndTimeCode(finest->GetEndTimeCode());
    }
    stage->SetTimeCodesPerSecond(finest->GetTimeCodesPerSecond());
    UsdGeomXform::Define(stage, SdfPath("/World"));
    stage->SetDefaultPrim(stage->GetPrimAtPath(SdfPath("/World")));
    const std::filesystem::path directory = path.parent_path();
    for (size_t level = 0; level < levels.size(); ++level) {
        const SdfPath at(level == 0 ? "/World/Splats" : "/World/Splats_lod" + std::to_string(level));
        UsdPrim prim = stage->DefinePrim(at);
        // Relative where the level lies beside the assembly, as a conversion
        // writes it, so the files travel together.
        std::filesystem::path file = levels[level].path;
        if (file.parent_path() == directory || file.parent_path().empty()) {
            file = std::filesystem::path(".") / file.filename();
        }
        prim.GetReferences().AddReference(file.generic_string(), SdfPath("/World/Splats"));
        // The level names the Skeleton it was converted from, which is not on
        // this stage and lies outside what the reference brings: said empty
        // here, or every read of the binding warns. The joints travel in the
        // level's own cache, which is what a cloud is posed by.
        prim.CreateRelationship(TfToken("skel:skeleton")).SetTargets({});
        UsdGeomPrimvarsAPI primvars(prim);
        primvars.CreatePrimvar(TfToken("athenea:lod:group"), SdfValueTypeNames->String, UsdGeomTokens->constant)
            .Set(group);
        primvars.CreatePrimvar(TfToken("athenea:lod:cell"), SdfValueTypeNames->Float, UsdGeomTokens->constant)
            .Set(static_cast<float>(levels[level].cell));
    }
    if (!stage->GetRootLayer()->Save()) {
        return Error::make(ErrorCode::IoFailure, "cannot write '{}'", path.string());
    }
    return ok();
}

}   // namespace athenea::usd
