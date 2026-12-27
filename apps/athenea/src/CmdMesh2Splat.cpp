// Copyright (c) 2026 jesus luque.
//
// `athenea mesh2splat`: a USD stage of meshes in, a stage of gaussian splats out,
// converted by the mesh2splat effect (based on mesh2splat, Electronic Arts,
// BSD-3-Clause+) running as an AOFX effect.
//
// WHO DOES WHAT, AND WHY IT IS SPLIT THIS WAY
//
// The effect knows nothing about USD. It is handed a picture of triangles, up
// to three maps, and a handful of numbers, and it writes gaussian records into
// the picture it is given -- which is all an AOFX effect can be handed, and
// which is exactly why it also runs unchanged in openFXplayer.
//
// So the stage is this side's work: open it, read its meshes
// (`usd::MeshStage`), triangulate them on the device (`geom::MeshBuilder`),
// pack the triangles into a picture (`athenea/usd/mesh_pack`), turn every texture
// a material names into rows of linear float4 (`athenea/usd/texture_rows`, through
// `material::TextureStore`), run the effect once per mesh, and write what comes
// back as a `UsdVolParticleField3DGaussianSplat` (`usd::writeParticleFieldStage`).
//
// The pictures live in the AOFX host's own image storage, which on a device
// with unified memory is the same memory a kernel reads. So the triangles are
// written where the effect will read them, with nothing copied: the host's
// share of the work is opening files and counting, and every number is a
// kernel's.
//
// And the records stay there. Each run's picture is laid out into the
// cloud's own buffers by a kernel (`athenea/usd/mesh2splat_gather`), the bake's
// rays are set up from them on the device (`mesh2splat_span`), the path
// tracer answers into a device buffer that a kernel writes back into the
// records (`mesh2splat_bake`), and the export decodes them where they are
// (`usd::DeviceSplatRecords`). What crosses to the processor is counts, and
// at the very end the values a USD array holds -- which are the processor's
// business by definition.
#include <algorithm>
#include <bit>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "athenea/core/PhaseTime.h"
#include "Commands.h"
#include "Output.h"
#include "Mesh2SplatValidate.h"
#include "aofx/Effect.h"
#include "athenea/aofx/EffectRegistry.h"
#include "athenea/aofx/EffectRender.h"
#include "athenea/core/Hash.h"
#include "athenea/core/Platform.h"
#include "athenea/geom/Mesh.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/algo/PrefixSum.h"
#include "athenea/gpu/algo/RadixSort.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "athenea/gpu_host/Context.h"
#include "athenea/gpu_host/ImageStorage.h"
#include "athenea/image/Image.h"
#include "athenea/lod/Athc.h"
#include "athenea/technique/PathTracer.h"
#include "athenea/lod/Lod.h"
#include "athenea/material/TextureStore.h"
#include "athenea/scene/GpuClouds.h"
#include "athenea/scene/SplatSkinner.h"
#include "athenea/usd/Export.h"
#include "athenea/usd/MeshStage.h"
#include "athenea/usd/ShadowCatcher.h"
#include "athenea/usd/StageRenderer.h"

namespace athenea::cli {
namespace {

/// A glass that is a sheet: it transmits, and its surface says it is thin.
bool thinGlass(const athenea::usd::StageMaterial& material) {
    return material.thinWalled && material.transmission > 0.0F;
}


/// Rest coefficients a colour, by degree: (degree + 1)^2 - 1.
constexpr uint32_t kRestPerDegree[4] = {0, 3, 8, 15};

/// Entries a row of every picture this command makes. A multiple of four, so
/// that the padding an image adds to its rows is none -- and small enough that
/// a mesh of a few triangles is not a picture one pixel tall and a million
/// wide, which no pool would allocate.
constexpr uint32_t kRowEntries = 4096;

/// A picture tall enough to hold `entries` of them.
[[nodiscard]] image::PixelRect pictureFor(uint64_t entries) {
    const uint64_t rows = (entries + kRowEntries - 1) / kRowEntries;
    return {0, 0, static_cast<int32_t>(kRowEntries), static_cast<int32_t>(std::max<uint64_t>(rows, 1))};
}

/// A slang-rhi view of an image's own pixels: the same memory, no copy. Only
/// where the host's storage put the image on the device, which is every
/// backend gpe adopts.
[[nodiscard]] Result<gpu::Buffer> viewOf(gpu_host::Context& context, const image::ImagePtr& image,
                                         const char* label) {
    gpu_host::ImageStorage* storage = context.sharedStorage();
    if (storage == nullptr) {
        return Error(ErrorCode::DeviceFailure, "the AOFX host has no device image storage");
    }
    const uint64_t buffer = storage->bufferFor(image->address());
    if (buffer == 0) {
        return Error::make(ErrorCode::DeviceFailure,
                           "the {} picture is on the heap, not the device: {} by {}, {:.1f} MB -- the "
                           "pool would not serve it",
                           label, image->bounds().width(), image->bounds().height(),
                           static_cast<double>(image->sizeBytes()) / (1024.0 * 1024.0));
    }
    return context.renderView(buffer, image->sizeBytes(), 16, label);
}

struct Options {
    std::vector<std::string> hidden;
    /// Materials whose glass is a sheet though they do not say so, and
    /// materials whose glass is solid whatever their mesh looks like.
    std::vector<std::string> thinGlass;
    std::vector<std::string> solidGlass;
    std::string              stage;
    std::string              output = "splats.usda";
    std::string              prim;
    uint32_t                 resolution = 512;
    uint32_t                 lodLevels = 1;
    /// WHICH BOX THE DENSITY IS MEASURED OVER. "per-model": `resolution`
    /// cells across the whole converted set's longest side, one cell for
    /// everything, so a floor in the stage dilutes the car on it (a 16-unit
    /// floor gave a 1.9-unit car an eighth of the cells it converts alone
    /// with). "per-mesh": each mesh's own box, its cell held between
    /// `cellMin` and `cellMax` in world units (0: derived -- the model's
    /// cell, and an eighth of it).
    std::string              density = "per-model";
    double                   cellMin = 0.0;
    double                   cellMax = 0.0;
    uint64_t                 maxSplats = 2000000;
    /// A CAMERA DECIDES THE CELL: one cell, one pixel of it where each mesh
    /// is nearest (Mesh2GS). Empty: the density's box does.
    std::string              cellFromCamera;
    std::vector<std::string> detail;               // PRIM=FACTOR: that prim's cells finer than the rest's, linearly
    std::vector<std::string> skip;                 // prims not converted, though they stay in the stage the bake lights
    uint32_t                 deviceMb = 2048;       // the device pool's ceiling (unified memory); its pictures take half
    uint32_t                 cameraPixels = 1920;
    /// A LEVEL OF DETAIL'S CELL FROM A CAMERA: the camera's pixel this many
    /// times wider (set by the levels' loop, 2^level), as `resolution` is
    /// halved for a box.
    double                   lodCoarsen = 1.0;
    /// FINER WHERE THE SURFACE ASKS (mesh2splat_cells): a sharp reflector
    /// whose normal turns under a cell -- a metal or a clear glass -- and an
    /// albedo that moves across one. "auto" (the most a cell is made finer:
    /// 4), "off", or that most as a number; parsed into the three below.
    /// OFF UNLESS ASKED: on the Corvette the finer chrome took its
    /// per-material gate from 0.53 to 1.66 (a side emblem's sliver triangles,
    /// docs/decisions.md), so a conversion that names none of the three is
    /// the conversion it was, to the bit.
    std::string              refineMetal = "off";
    std::string              refineTexture = "off";
    std::string              refineGlass = "off";
    double                   refineMetalMost = 1.0;
    double                   refineGlassMost = 1.0;
    double                   refineTextureMost = 1.0;
    // Their 0.65 is the width they chose for their own renderer; traced here
    // it leaves a converted surface 30% transparent (docs/decisions.md has
    // the table). 1.0 closes it to 91%, 1.2 to 96%.
    double                   sigma = 1.0;
    double                   flatness = 0.1;
    double                   opacity = 1.0;
    /// What a fully transmitting solid covers; negative chooses: 1 with a
    /// TX transfer, whose frame draws the lens's own image (its sky bent
    /// through both faces, the field where the way is closed), 0.6 otherwise.
    double                   minOpacity = -1.0;
    /// A cut-out map reads below this where there is no surface.
    double                   opacityCut = 0.5;
    uint32_t                 maxCells = 1u << 18;
    /// A MAP NO BIGGER THAN THIS, AND A CEILING BY DEFAULT.
    ///
    /// A map travels to the effect as a float4 picture, sixteen bytes a texel
    /// where the file holds one: a 4k map is 268 MB on the device and a car
    /// with fifteen of them does not fit the pool at all. The conversion
    /// samples a map once a cell, and at resolution 512 the whole model is
    /// 512 cells across, so most of a 4k map is thrown away before it is
    /// looked at. 0 reads them at their own size.
    uint32_t                 textureSize = 1024;
    bool                     noTextures = false;
    bool                     normalMapTurns = false;
    /// Leave the material's displacement out: every gaussian on the flat mesh.
    bool                     noDisplacement = false;
    /// The most gaussians the relief may split one cell into, along each of
    /// its two axes.
    uint32_t                 displaceRefine = 8;
    /// FEWER GAUSSIANS WHERE THE SURFACE IS THE SAME: a block of cells whose
    /// maps move by no more than this is one gaussian of its size (0: a
    /// gaussian a cell), up to 2^simplifyLevels cells a side.
    double                   simplify = 0.0;
    uint32_t                 simplifyLevels = 3;
    /// NO FURTHER THAN THE SURFACE GOES: a gaussian's size square to a hard
    /// edge of its triangle (open, or folded past kCreaseDegrees) is held to
    /// its distance from it over this (the effect's `edgeReach`; 0: not held).
    double                   edgeReach = 1.5;
    /// Where no cell fits the budget -- the triangles smaller than a cell
    /// alone are over it -- a part keeps the first of its gaussians in mesh
    /// order, instead of thinning its sub-cell triangles across the whole
    /// part.
    bool                     budgetInOrder = false;
    /// FIBRES (proposal 106): linear BasisCurves read as strands, each segment
    /// a chain of `fibrePerSegment` gaussians along it, with a budget of
    /// their own (what they count is theirs; the surfaces share the rest).
    bool                     fibres = false;
    uint32_t                 fibrePerSegment = 2;
    double                   fibreAxial = -1.0;   ///< sigma along over the spacing; < 0: 0.5 for one, 0.75 for more
    double                   fibreOpacity = 1.0;
    /// Bake a fibre as a surface facing its own normal rather than turning
    /// that normal about the tangent (a comparison).
    bool                     fibrePlainBake = false;
    bool                     addCamera = true;
    /// Bake the path tracer's answer into the gaussians (the default), or
    /// carry the material and be relit.
    bool                     bake = true;
    /// BAKE THE TRANSFER RATHER THAN THE LIGHT: how much of an environment
    /// reaches each gaussian, so the cloud can be lit by any sky afterwards.
    /// Excludes the radiance bake, which keeps one sky's light instead.
    bool                     transfer = false;
    bool                     indirect = true;
    /// THE TRANSFER'S OPEN DIRECTIONS, cells a side of an octahedral grid
    /// over the whole sphere: 16 (256 bits a gaussian) or 32 (1024), which is
    /// what a reflection's occlusion and a glass's view through are read from
    /// (task TX); 0, the first transfer's 64 over the half a gaussian faces.
    uint32_t                 transferCells = 16;
    /// THE TRANSFER'S DEGREE: 3 (sixteen coefficients direct, forty-eight
    /// indirect: task TX, step 3), or 2 (nine and twenty-seven, the first
    /// transfer's).
    uint32_t                 transferDegree = 3;
    /// HOW MUCH THE SURFACE'S TURN UNDER A GAUSSIAN ROUGHENS IT (Toksvig,
    /// the effect's `normalSpread`): negative is 1 for --transfer and 0
    /// otherwise, so a relit or baked conversion is what it was.
    double                   specularFilter = -1.0;
    /// Gaussians a slice of the transfer's bake (Converter::transfer); 0
    /// chooses by memory.
    uint32_t                 transferSlice = 0;
    /// --subsurface-grid / --subsurface-sweeps: the diffusion solve of a
    /// material that scatters inside (0: none).
    uint32_t                 subsurfaceGrid = 64;
    uint32_t                 subsurfaceSweeps = 1500;
    /// --validate DIR (Mesh2SplatValidate.h) and what it is measured with.
    std::string              validate;
    std::string              validateCamera;
    std::vector<uint32_t>    validateSize;
    uint32_t                 validatePaths = 512;
    uint32_t                 validateBounces = 6;
    std::vector<std::string> validateMaterials;
    std::string              validateSky;
    /// THE TRANSFER AS ZONAL LOBES in each gaussian's own frame (proposal 014
    /// B): 1 or 2 lobes, which turn with the gaussian; 0 is nine harmonics in
    /// the world for a still cloud and two lobes for one a skeleton carries,
    /// whose gaussians turn every frame.
    uint32_t                 transferLobes = 0;
    /// PATHS A GAUSSIAN, 256 on average since every gaussian is blended in
    /// linear light: these everywhere, then `bakeExtra` more shared out
    /// where the noise is (docs/decisions.md, "The bake's grain"). A transfer
    /// takes the two together.
    uint32_t                 bakeSamples = 128;
    uint32_t                 bakeBounces = 3;
    /// How much of the direction the light leaves in the cloud carries: 0 is
    /// a colour, 1 to 3 are harmonics. Two is where a highlight starts to
    /// look like one.
    uint32_t                 bakeDegree = 2;
    std::vector<float>       bakeToward;           // x y z: the one place every gaussian is seen from
    /// EMISSION GROUPS WHOSE INDIRECT LIGHT IS BAKED as a layer each
    /// (`primvars:athenea:splat:lightLayer:emission:<group>`), all in one pass.
    std::vector<std::string> lightGroups;
    float                    bakeTowardRadius = 0.15F;
    /// ADAPTIVE: paths a gaussian on average added after the first pass,
    /// where the relative variance per cost says they are worth most.
    uint32_t                 bakeExtra = 128;
    uint32_t                 bakePassSamples = 64;
    uint32_t                 bakeBounceCache = 96;
    bool                     bakeTraceFirstPass = false;
    double                   bakeBandShrink = 0.15;
    /// A-TROUS PASSES of the splat bake filter (0: none), over the whole
    /// light unless `bakeFilterIndirectOnly`.
    uint32_t                 bakeFilter = 3;
    double                   bakeFilterLuminance = 2.0;
    /// The indirect half alone, as proposal 012 had it, rather than the
    /// whole light (which is where the grain was, measured on the pawn).
    bool                     bakeFilterIndirectOnly = false;
    bool                     defaultLights = false;
    /// Carry the skeleton: the gaussians are built in the bind pose and each
    /// keeps the joints that move it.
    bool                     skinned = false;
    /// START:END[:STEP] in time codes; empty is the stage's own range.
    std::string              range;
    double                   time = 0.0;
    std::vector<std::string> paths;
    /// THE GROUND'S SHADOW AS GAUSSIANS (usd/ShadowCatcher.h): convert, of the
    /// stage, a patch on the ground under --prim and around it, baked as a
    /// transfer with the object and the ground as what its rays meet, and
    /// written as a catcher -- black, covering what the object takes.
    bool                     shadowCatcher = false;
    std::string              catcherGround;
    double                   catcherMargin = 1.5;
    /// How far a shadow catcher's ring of coarser cells reaches past the
    /// footprint, in heights (0: no ring): a low light's long shadow.
    double                   catcherReach = 3.0;
    /// The catcher's cell, world units; 0 is a hundredth of the object's height
    /// (a thirtieth for a light catcher, whose light is smooth).
    double                   catcherCell = 0.0;
    /// THE LAMPS' LIGHT ON THE GROUND AS GAUSSIANS: the same patch, reaching
    /// `lightReach` of the object's lengths ahead and behind, baked as the
    /// radiance it sends out under the stage's lights and written as a light
    /// catcher -- added over whatever is drawn (docs/decisions.md, light
    /// groups). One per group, with the group alone lit, makes its layers.
    bool                     lightCatcher = false;
    double                   lightReach = 3.0;
};

/// One map the conversion reads, as a picture. Several materials name the same
/// file, and a metallic and a roughness file become one picture, so these are
/// kept by what went into them.
struct MapKey {
    std::string metallic;   ///< also the only file, for a one-file map
    std::string roughness;
    bool        packed = false;

    friend bool operator<(const MapKey& a, const MapKey& b) {
        if (a.metallic != b.metallic) return a.metallic < b.metallic;
        if (a.roughness != b.roughness) return a.roughness < b.roughness;
        return static_cast<int>(a.packed) < static_cast<int>(b.packed);
    }
};

/// A TRANSFER KEPT AS ZONAL LOBES IN EACH GAUSSIAN'S FRAME (proposal 014 B):
/// the effect that fits them, how many, how the records are laid out (the
/// cloud is decoded to learn each gaussian's frame as a frame will draw it),
/// and -- for a cloud a skeleton carries -- the joints' transforms at the
/// bake's instant, which pose the cloud onto the stage the bake traces.
struct ZonalTransfer {
    aofx::Effect*         effect = nullptr;
    uint32_t              lobes = 2;
    io::SplatEncoding     encoding;
    /// Sixteen floats a joint at `--time`, as `MeshStage::skeletonTransforms`
    /// gives them; empty for a cloud nothing carries.
    std::vector<float>    xforms;
    std::array<float, 16> geomBind{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
                                   0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
};

class Converter {
public:
    Converter(gpu_host::Context& context, gpu::ShaderLibrary& library, const Options& options)
        : context_(&context), library_(&library), options_(&options) {}

    [[nodiscard]] Result<void> prepare() {
        auto pack = gpu::ComputeKernel::create(*library_, "athenea/usd/mesh_pack", "meshPack");
        if (!pack) return std::move(pack).error();
        pack_ = std::move(*pack);
        auto chunks = gpu::ComputeKernel::create(*library_, "athenea/usd/mesh_pack", "streamBoundsChunks");
        if (!chunks) return std::move(chunks).error();
        chunks_ = std::move(*chunks);
        auto reduce = gpu::ComputeKernel::create(*library_, "athenea/scene/bounds_reduce", "boundsReduce");
        if (!reduce) return std::move(reduce).error();
        reduce_ = std::move(*reduce);
        auto slices = gpu::ComputeKernel::create(*library_, "athenea/scene/bounds_reduce_slices", "boundsReduceSlices");
        if (!slices) return std::move(slices).error();
        reduceSlices_ = std::move(*slices);
        auto rows = gpu::ComputeKernel::create(*library_, "athenea/usd/texture_rows", "textureRows");
        if (!rows) return std::move(rows).error();
        rows_ = std::move(*rows);
        const auto make = [&](const char* module, const char* entry, gpu::ComputeKernel& into) -> Result<void> {
            auto made = gpu::ComputeKernel::create(*library_, module, entry);
            if (!made) return std::move(made).error();
            into = std::move(*made);
            return ok();
        };
        ATHENEA_TRY(make("athenea/usd/mesh2splat_gather", "m2sGather", gather_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_gather", "m2sNoInfluence", noInfluence_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_span", "m2sRecordChunks", recordChunks_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_span", "m2sRaySpan", raySpan_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_bake", "m2sBakeInto", bakeInto_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_bake", "m2sTransferInto", transferInto_));
        for (auto& [entry, into] : std::initializer_list<std::pair<const char*, gpu::ComputeKernel*>>{
                 {"sssZero", &sss_.zero}, {"sssBoxInit", &sss_.boxInit}, {"sssBox", &sss_.box},
                 {"sssFrame", &sss_.frame}, {"sssInject", &sss_.inject}, {"sssSeed", &sss_.seed},
                 {"sssFlood", &sss_.flood}, {"sssRhs", &sss_.rhs}, {"sssSweep", &sss_.sweep},
                 {"sssResidual", &sss_.residual}, {"sssOut", &sss_.out},
                 {"sssExit", &sss_.exit}, {"sssBalance", &sss_.balance},
                 {"sssMediumSum", &sss_.mediumSum}, {"sssMedium", &sss_.medium}}) {
            ATHENEA_TRY(make("athenea/usd/mesh2splat_sss", entry, *into));
        }
        ATHENEA_TRY(make("athenea/usd/transfer_zonal_io", "zonalPoseRays", zonalPoseRays_));
        ATHENEA_TRY(make("athenea/usd/transfer_zonal_io", "zonalPack", zonalPack_));
        ATHENEA_TRY(make("athenea/usd/transfer_zonal_io", "zonalUnpack", zonalUnpack_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_subset", "m2sSubsetFlags", subsetFlags_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_subset", "m2sSubsetScatter", subsetScatter_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_cells", "m2sCells", cells_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_sheet", "m2sSheetEdges", sheetEdges_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_sheet", "m2sSheetRuns", sheetRuns_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_sheet", "m2sSheetSum", sheetSum_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_edges", "m2sEdgeKeys", edgeKeys_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_edges", "m2sEdgeRuns", edgeRuns_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_edges", "m2sEdgeWrite", edgeWrite_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_edges", "m2sEdgeCopy", edgeCopy_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_order", "m2sSourceKey", sourceKey_));
        ATHENEA_TRY(make("athenea/usd/mesh2splat_order", "m2sPermute", permute_));
        auto sort = gpu::RadixSort::create(*library_);
        if (!sort) return std::move(sort).error();
        sort_ = std::move(*sort);
        auto prefix = gpu::PrefixSum::create(*library_);
        if (!prefix) return std::move(prefix).error();
        prefix_ = std::move(*prefix);
        auto textures = material::TextureStore::create(*library_);
        if (!textures) return std::move(textures).error();
        textures_ = std::move(*textures);
        return ok();
    }

    /// A piece that is a whole mesh, not one of its subsets.
    static constexpr uint32_t kWhole = 0xFFFFFFFF;

    /// FINER WHERE THE SURFACE ASKS: the effect's measures a piece (two
    /// histograms of 24 half-octave bins and two sums, `m2sMeasure`), the
    /// rows `mesh2splat_cells` writes a piece, and the rules' constants,
    /// calibrated on the Corvette (docs/decisions.md, "Finer where the
    /// surface asks"): a cell may turn a sharp reflector's normal by four
    /// lobes over three quarters of its area, a lobe being roughness^2 and
    /// no narrower than 0.02; sharp is a base roughness under 0.2; an albedo
    /// is busy where its brightness spreads by 0.02 across a cell, over a
    /// tenth of the piece's area at least.
    static constexpr uint32_t kMeasureWords = 50;
    static constexpr uint32_t kCellRows = 12;
    static constexpr float    kTurnPerLobe = 4.0F;
    static constexpr float    kAlphaMin = 0.02F;
    static constexpr float    kSharpRoughness = 0.2F;
    static constexpr float    kDetailShare = 0.1F;
    static constexpr double   kDetailFloor = 0.02;

    /// How much finer piece `p` walks for what its surface asks (1: as it was).
    [[nodiscard]] double refinedBy(size_t p) const {
        const size_t n = pieces_.size();
        const size_t at = 3 + 5 * n + p;
        return at < cellValues_.size() ? static_cast<double>(cellValues_[at]) : 1.0;
    }

    /// What the log says of it: nothing for a piece left as it was.
    [[nodiscard]] std::string refinedSaying(size_t p) const {
        const double finer = refinedBy(p);
        if (!(finer > 1.0)) {
            return {};
        }
        const size_t n = pieces_.size();
        const double byMetal = static_cast<double>(cellValues_[3 + 6 * n + p]);
        const double byTexture = static_cast<double>(cellValues_[3 + 7 * n + p]);
        const double byGlass = static_cast<double>(cellValues_[3 + 11 * n + p]);
        char said[256];
        if (std::max(byMetal, byGlass) >= byTexture) {
            std::snprintf(said, sizeof(said),
                          ", refined x%.2f for its curvature: a sharp %s (roughness %.2f) whose normal turns "
                          "%.3g rad a cell over a quarter of it",
                          finer, byGlass > byMetal ? "glass" : "reflector",
                          static_cast<double>(pieces_[p].material->roughness),
                          static_cast<double>(cellValues_[3 + 8 * n + p]));
        } else {
            std::snprintf(said, sizeof(said),
                          ", refined x%.2f for its texture: a texel is %.3g of a cell where the albedo moves, on "
                          "%.0f%% of it",
                          finer, static_cast<double>(cellValues_[3 + 9 * n + p]),
                          100.0 * static_cast<double>(cellValues_[3 + 10 * n + p]));
        }
        return said;
    }

    /// WHAT ONE RUN OF THE EFFECT CONVERTS: a mesh; or, where its GeomSubsets
    /// bind materials of their own, the triangles of one subset, or those no
    /// subset claims -- each with the material it is bound to. A mesh of
    /// three materials used to be converted with the mesh's alone.
    struct Piece {
        size_t                    mesh = 0;          ///< which of the stage's meshes
        uint32_t                  subset = kWhole;   ///< kWhole, 0 (no subset's), or the subset's index + 1
        std::string               path;              ///< for the log: the mesh, or the GeomSubset
        const usd::StageMaterial* material = nullptr;
        uint32_t                  triangles = 0;
        gpu::Buffer               list;              ///< the subset's triangles, in the mesh's order
    };
    /// The pieces of every mesh, and for each subset the list of its
    /// triangles, made on the device (`athenea/usd/mesh2splat_subset`); what
    /// crosses back is how many each holds.
    [[nodiscard]] Result<void> makePieces(const std::vector<usd::StageMesh>& meshes) {
        gpu::Device& device = library_->device();
        pieces_.clear();
        std::vector<gpu::Buffer> totals;
        for (size_t m = 0; m < meshes.size(); ++m) {
            const usd::StageMesh& one = meshes[m];
            const uint32_t triangles = one.mesh.triangles;
            if (one.subsets.empty() || triangles == 0 || !one.mesh.triangleSubsets.valid()) {
                pieces_.push_back({m, kWhole, one.path, &one.material, triangles, {}});
                totals.emplace_back();
                continue;
            }
            // Every subset, and then what none of them claims.
            for (uint32_t k = 0; k <= one.subsets.size(); ++k) {
                const bool rest = k == one.subsets.size();
                const uint32_t wanted = rest ? 0u : k + 1;
                const auto words = [&](uint64_t n, const char* label) {
                    gpu::BufferDesc desc;
                    desc.bytes = std::max<uint64_t>(n, 1) * 4;
                    desc.elementBytes = 4;
                    desc.label = label;
                    return gpu::Buffer::create(device, desc);
                };
                auto flags = words(triangles, "mesh2splat.subsetFlags");
                auto offsets = words(triangles, "mesh2splat.subsetOffsets");
                auto list = words(triangles, "mesh2splat.subsetList");
                auto total = words(1, "mesh2splat.subsetTotal");
                if (!flags || !offsets || !list || !total) {
                    return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot list a subset's triangles");
                }
                const auto bind = [&](rhi::ShaderCursor cursor) {
                    cursor["triangleSubsets"].setBinding(one.mesh.triangleSubsets.rhi());
                    cursor["flags"].setBinding(flags->rhi());
                    cursor["offsets"].setBinding(offsets->rhi());
                    cursor["list"].setBinding(list->rhi());
                    cursor["subset"]["triangles"].setData(triangles);
                    cursor["subset"]["wanted"].setData(wanted);
                };
                // A batch a list: the prefix sum's scratch is its own, and
                // is not to be shared between lists in flight.
                gpu::CommandBatch batch(device);
                subsetFlags_.dispatch(batch, {triangles, 1, 1}, bind);
                ATHENEA_TRY(prefix_.apply(batch, *flags, *offsets, *total, triangles));
                subsetScatter_.dispatch(batch, {triangles, 1, 1}, bind);
                ATHENEA_TRY(batch.submit(true));
                pieces_.push_back({m, wanted, rest ? one.path : one.subsets[k].path,
                                   rest ? &one.material : &one.subsets[k].material, 0, std::move(*list)});
                totals.push_back(std::move(*total));
            }
        }
        for (size_t p = 0; p < pieces_.size(); ++p) {
            if (totals[p].valid()) {
                ATHENEA_TRY(totals[p].read(device, 0, sizeof(uint32_t), &pieces_[p].triangles));
            }
        }
        return ok();
    }

    /// WHICH GLASS IS A SHEET, from the mesh and nothing else. A transmitting
    /// piece whose material does not already say it is thin is read
    /// thin-walled where it is a sheet or a slab:
    ///
    /// - open: its triangles leave edges with one triangle on them, or share
    ///   one among more than two -- a windscreen modelled as one surface;
    /// - thin: twice its volume over its area (2V/A, research 055) under four
    ///   of the model's cells or a fiftieth of its own size (the root of its
    ///   area) -- the Corvette's glass is closed slabs 3 to 4 mm thick, two
    ///   parallel faces that bend nothing, where a ball reads two thirds of
    ///   its radius and stays solid.
    ///
    /// Both measured on the device from the triangles the piece was packed
    /// into (`mesh2splat_sheet`): the edges keyed by where their points
    /// stand, sorted and their runs counted; the volume and the area summed.
    /// Three counts and two sums come back. Over a two-hundredth of the edges
    /// open is open, so a closed glass with a stray hole is not. Each decision
    /// is printed. `--thin-glass` names one neither measure shows.
    [[nodiscard]] Result<void> classifySheets() {
        gpu::Device& device = library_->device();
        sheet_.assign(pieces_.size(), false);
        for (size_t p = 0; p < pieces_.size(); ++p) {
            const Piece& piece = pieces_[p];
            const usd::StageMaterial& material = *piece.material;
            if (material.transmission <= 0.0F || material.thinWalled || piece.triangles == 0 ||
                p >= streams_.size() || !streams_[p]) {
                continue;
            }
            // `--solid-glass`: the caller's word over the mesh's.
            const std::string name = material.path.substr(material.path.find_last_of('/') + 1);
            if (std::any_of(options_->solidGlass.begin(), options_->solidGlass.end(),
                            [&](const std::string& want) { return want == material.path || want == name; })) {
                cli::out("mesh2splat: %s is solid glass (--solid-glass)\n", piece.path.c_str());
                continue;
            }
            const uint32_t edges = piece.triangles * 3;
            const auto words = [&](uint64_t n, uint32_t element, const char* label) {
                gpu::BufferDesc desc;
                desc.bytes = std::max<uint64_t>(n, 1) * element;
                desc.elementBytes = element;
                desc.label = label;
                return gpu::Buffer::create(device, desc);
            };
            auto view = viewOf(*context_, streams_[p], "mesh2splat.sheetPicture");
            if (!view) return std::move(view).error();
            gpu::SortBuffers buffers;
            auto lo = words(edges, 4, "mesh2splat.sheetKeysLo");
            auto hi = words(edges, 4, "mesh2splat.sheetKeysHi");
            auto values = words(edges, 4, "mesh2splat.sheetValues");
            auto scratchLo = words(edges, 4, "mesh2splat.sheetScratchLo");
            auto scratchHi = words(edges, 4, "mesh2splat.sheetScratchHi");
            auto scratchValues = words(edges, 4, "mesh2splat.sheetScratchValues");
            auto counts = words(3, 4, "mesh2splat.sheetCounts");
            auto measures = words(piece.triangles, 8, "mesh2splat.sheetMeasures");
            auto sums = words(2, 4, "mesh2splat.sheetSums");
            if (!lo || !hi || !values || !scratchLo || !scratchHi || !scratchValues || !counts || !measures ||
                !sums) {
                return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot measure a glass");
            }
            buffers.keysLo = *lo;
            buffers.keysHi = *hi;
            buffers.values = *values;
            buffers.scratchKeysLo = *scratchLo;
            buffers.scratchKeysHi = *scratchHi;
            buffers.scratchValues = *scratchValues;
            const uint32_t zero[3] = {0, 0, 0};
            ATHENEA_TRY(counts->write(device, 0, sizeof(zero), zero));
            const auto bind = [&](rhi::ShaderCursor cursor) {
                cursor["picture"].setBinding(view->rhi());
                cursor["keysLo"].setBinding(buffers.keysLo.rhi());
                cursor["keysHi"].setBinding(buffers.keysHi.rhi());
                cursor["values"].setBinding(buffers.values.rhi());
                cursor["counts"].setBinding(counts->rhi());
                cursor["measures"].setBinding(measures->rhi());
                cursor["sums"].setBinding(sums->rhi());
                cursor["sheet"]["triangles"].setData(piece.triangles);
                cursor["sheet"]["count"].setData(edges);
                cursor["sheet"]["width"].setData(static_cast<uint32_t>(streams_[p]->bounds().width()));
                cursor["sheet"]["stride"].setData(static_cast<uint32_t>(streams_[p]->stride()));
            };
            {
                gpu::CommandBatch batch(device);
                sheetEdges_.dispatch(batch, {piece.triangles, 1, 1}, bind);
                ATHENEA_TRY(sort_.sort(batch, buffers, edges, 64));
                sheetRuns_.dispatch(batch, {edges, 1, 1}, bind);
                sheetSum_.dispatch(batch, {256, 1, 1}, bind);
                ATHENEA_TRY(batch.submit(true));
            }
            uint32_t said[3] = {0, 0, 0};
            float measured[2] = {0.0F, 0.0F};
            ATHENEA_TRY(counts->read(device, 0, sizeof(said), said));
            ATHENEA_TRY(sums->read(device, 0, sizeof(measured), measured));
            const bool open = said[1] * 200u > said[0] || said[2] > 0;
            const double area = std::max(static_cast<double>(measured[1]), 1.0e-30);
            const double thickness = 2.0 * std::abs(static_cast<double>(measured[0])) / area;
            const double size = std::sqrt(area);
            const bool slab = !open && (thickness < 4.0 * modelCell_ || thickness < 0.02 * size);
            // A TINTED SHEET STAYS SOLID, for now: a thin wall lets what
            // stands behind it through by its coverage, which is grey -- the
            // Corvette's tinted panes (transmission colour 0.52) let the cabin
            // through untinted at twice the path traced brightness. A solid
            // glass carries its tint in the field.
            const auto& tint = material.transmissionColour;
            const float through = 0.2126F * tint[0] + 0.7152F * tint[1] + 0.0722F * tint[2];
            const bool tinted = through < 0.9F;
            sheet_[p] = (open || slab) && !tinted;
            cli::out("mesh2splat: %s is %s glass: %u of its %u edges open, %u shared by more than two; "
                        "%.4g thick (2V/A) against a cell of %.4g and a size of %.4g\n",
                        piece.path.c_str(),
                        (open || slab) && tinted ? "tinted, kept solid"
                        : open                   ? "sheet (thin-walled)"
                        : slab                   ? "slab (thin-walled)"
                                                 : "solid",
                        said[1], said[0], said[2], thickness, modelCell_, size);
        }
        return ok();
    }

    /// Whether piece `p`'s glass is a sheet: its material says so, the
    /// caller does (`--thin-glass`, read into the material), or its mesh
    /// does (`classifySheets`).
    [[nodiscard]] bool thinGlassOf(size_t p) const {
        return thinGlass(*pieces_[p].material) ||
               (p < sheet_.size() && sheet_[p] && pieces_[p].material->transmission > 0.0F);
    }

    /// WHERE EACH SURFACE STOPS OR FOLDS (`mesh2splat_edges`): a mesh at a
    /// time, its pieces' edges and corners keyed by where their points stand
    /// and sorted; each hard edge -- open, folded past kCreaseDegrees, or
    /// shared by more than two -- is a bit of its own triangle and a line
    /// told to the triangles at its ends. Over the whole mesh, so a boundary
    /// between two of its materials on one smooth surface is not an edge.
    /// Each piece's are kept six entries a triangle in a buffer of its own
    /// (`edgeClip` makes its Edges clip when it is converted). Nothing
    /// crosses back.
    [[nodiscard]] Result<void> markEdges() {
        edges_.assign(pieces_.size(), gpu::Buffer{});
        closed_.assign(pieces_.size(), 0);
        if (!(options_->edgeReach > 0.0)) {
            return ok();
        }
        gpu::Device& device = library_->device();
        static constexpr float kCreaseDegrees = 40.0F;
        static constexpr uint32_t kEdgeLines = 5;   // mesh2splat_edges' kLines
        const float creaseCos = std::cos(kCreaseDegrees * 3.14159265F / 180.0F);
        size_t first = 0;
        while (first < pieces_.size()) {
            const size_t mesh = pieces_[first].mesh;
            size_t last = first;
            uint64_t total = 0;
            while (last < pieces_.size() && pieces_[last].mesh == mesh) {
                if (last < streams_.size() && streams_[last]) {
                    total += pieces_[last].triangles;
                }
                ++last;
            }
            if (total == 0 || total * 3 > 0xFFFFFFF0ull / 4) {
                first = last;
                continue;
            }
            const uint32_t triangles = static_cast<uint32_t>(total);
            const uint32_t edges = triangles * 3;
            const auto words = [&](uint64_t n, uint32_t element, const char* label) {
                gpu::BufferDesc desc;
                desc.bytes = std::max<uint64_t>(n, 1) * element;
                desc.elementBytes = element;
                desc.label = label;
                return gpu::Buffer::create(device, desc);
            };
            gpu::SortBuffers buffers;
            auto lo = words(edges, 4, "mesh2splat.edgeKeysLo");
            auto hi = words(edges, 4, "mesh2splat.edgeKeysHi");
            auto values = words(edges, 4, "mesh2splat.edgeValues");
            auto scratchLo = words(edges, 4, "mesh2splat.edgeScratchLo");
            auto scratchHi = words(edges, 4, "mesh2splat.edgeScratchHi");
            auto scratchValues = words(edges, 4, "mesh2splat.edgeScratchValues");
            gpu::SortBuffers corners;
            auto cornerKeys = words(edges, 4, "mesh2splat.cornerKeys");
            auto cornerValues = words(edges, 4, "mesh2splat.cornerValues");
            auto cornerScratch = words(edges, 4, "mesh2splat.cornerScratch");
            auto cornerScratchValues = words(edges, 4, "mesh2splat.cornerScratchValues");
            auto points = words(edges, 16, "mesh2splat.edgePoints");
            auto flags = words(triangles, 4, "mesh2splat.edgeFlags");
            auto lineCount = words(triangles, 4, "mesh2splat.edgeLineCount");
            auto lines = words(uint64_t{triangles} * kEdgeLines, 16, "mesh2splat.edgeLines");
            gpu::BufferDesc openDesc;
            openDesc.bytes = 4;
            openDesc.elementBytes = 4;
            openDesc.label = "mesh2splat.openEdges";
            const uint32_t none = 0;
            auto openEdges = gpu::Buffer::create(device, openDesc, &none);
            if (!openEdges ||
                !lo || !hi || !values || !scratchLo || !scratchHi || !scratchValues || !cornerKeys ||
                !cornerValues || !cornerScratch || !cornerScratchValues || !points || !flags || !lineCount ||
                !lines) {
                return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot mark a mesh's edges");
            }
            buffers.keysLo = *lo;
            buffers.keysHi = *hi;
            buffers.values = *values;
            buffers.scratchKeysLo = *scratchLo;
            buffers.scratchKeysHi = *scratchHi;
            buffers.scratchValues = *scratchValues;
            corners.keysLo = *cornerKeys;
            corners.values = *cornerValues;
            corners.scratchKeysLo = *cornerScratch;
            corners.scratchValues = *cornerScratchValues;
            struct Held {
                size_t      piece;
                uint32_t    first;
                gpu::Buffer picture;
            };
            std::vector<Held> held;
            uint32_t offset = 0;
            for (size_t p = first; p < last; ++p) {
                if (p >= streams_.size() || !streams_[p] || pieces_[p].triangles == 0) {
                    continue;
                }
                auto data = words(uint64_t{pieces_[p].triangles} * 6, 16, "mesh2splat.edges");
                if (!data) return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot keep a piece's edges");
                edges_[p] = std::move(*data);
                auto in = viewOf(*context_, streams_[p], "mesh2splat.edgePicture");
                if (!in) return std::move(in).error();
                held.push_back({p, offset, std::move(*in)});
                offset += pieces_[p].triangles;
            }
            const auto bind = [&](rhi::ShaderCursor cursor, const Held& h) {
                cursor["picture"].setBinding(h.picture.rhi());
                cursor["edgeData"].setBinding(edges_[h.piece].rhi());
                cursor["edgePicture"].setBinding(edges_[h.piece].rhi());
                cursor["keysLo"].setBinding(buffers.keysLo.rhi());
                cursor["keysHi"].setBinding(buffers.keysHi.rhi());
                cursor["values"].setBinding(buffers.values.rhi());
                cursor["cornerKeys"].setBinding(corners.keysLo.rhi());
                cursor["cornerValues"].setBinding(corners.values.rhi());
                cursor["points"].setBinding(points->rhi());
                cursor["flags"].setBinding(flags->rhi());
                cursor["lineCount"].setBinding(lineCount->rhi());
                cursor["lines"].setBinding(lines->rhi());
                cursor["openEdges"].setBinding(openEdges->rhi());
                cursor["edge"]["triangles"].setData(pieces_[h.piece].triangles);
                cursor["edge"]["first"].setData(h.first);
                cursor["edge"]["count"].setData(edges);
                cursor["edge"]["width"].setData(static_cast<uint32_t>(streams_[h.piece]->bounds().width()));
                cursor["edge"]["stride"].setData(static_cast<uint32_t>(streams_[h.piece]->stride()));
                cursor["edge"]["creaseCos"].setData(creaseCos);
            };
            {
                gpu::CommandBatch batch(device);
                for (const Held& h : held) {
                    edgeKeys_.dispatch(batch, {pieces_[h.piece].triangles, 1, 1},
                                       [&](rhi::ShaderCursor cursor) { bind(cursor, h); });
                }
                ATHENEA_TRY(sort_.sort(batch, buffers, edges, 64));
                ATHENEA_TRY(sort_.sort(batch, corners, edges, 32));
                edgeRuns_.dispatch(batch, {edges, 1, 1},
                                   [&](rhi::ShaderCursor cursor) { bind(cursor, held.front()); });
                for (const Held& h : held) {
                    edgeWrite_.dispatch(batch, {pieces_[h.piece].triangles, 1, 1},
                                        [&](rhi::ShaderCursor cursor) { bind(cursor, h); });
                }
                ATHENEA_TRY(batch.submit(true));
            }
            // A COUNTER BACK: whether the mesh is a closed shell -- its open
            // edges (or shared by more than two) fewer than twice the square
            // root of all of them (about one and a half a triangle, welded by
            // where their points stand). Its back faces are then hidden by
            // its front, which is what lets a cut drop a node facing away
            // (`primvars:athenea:splat:closed`): a car's doors are two skins
            // whose inner one, drawn, sorted in front of the outer in patches
            // -- a net of dark cracks at the phone's size (research). Not a
            // share of the edges: an open sheet's border grows as the root of
            // its area, so a fine enough tube passed under 2 % -- a rim's
            // barrel (1 %) culled, light between the spokes (sparkwebgpu-ce);
            // against the root the rims stand at 4, the logos at 1.4.
            uint32_t open = 0xFFFFFFFFu;
            ATHENEA_TRY(openEdges->read(device, 0, sizeof(uint32_t), &open));
            const double meshEdges = 1.5 * double(triangles);
            for (const Held& h : held) {
                closed_[h.piece] = double(open) < 2.0 * std::sqrt(meshEdges) ? 1 : 0;
            }
            first = last;
        }
        return ok();
    }

    /// Piece `p`'s Edges clip, made from what markEdges kept just before the
    /// piece is converted: the pictures come from the device's image pool,
    /// which would not hold the whole stage's at once beside its meshes (the
    /// Corvette's 4.3 million triangles want 412 MB of them). None where no
    /// edge is held.
    [[nodiscard]] Result<image::ImagePtr> edgeClip(size_t p) {
        if (p >= edges_.size() || !edges_[p].valid() || !streams_[p]) {
            return image::ImagePtr{};
        }
        gpu::Device& device = library_->device();
        auto picture = image::Image::create(pictureFor(uint64_t{pieces_[p].triangles} * 6));
        if (!picture) return std::move(picture).error();
        auto view = viewOf(*context_, *picture, "mesh2splat.edges");
        if (!view) return std::move(view).error();
        gpu::CommandBatch batch(device);
        edgeCopy_.dispatch(batch, {pieces_[p].triangles * 6, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["edgeData"].setBinding(edges_[p].rhi());
            cursor["edgePicture"].setBinding(view->rhi());
            cursor["edge"]["triangles"].setData(pieces_[p].triangles);
            cursor["edge"]["width"].setData(static_cast<uint32_t>((*picture)->bounds().width()));
            cursor["edge"]["stride"].setData(static_cast<uint32_t>((*picture)->stride()));
        });
        ATHENEA_TRY(batch.submit(true));
        (*picture)->deviceWrote();
        return *picture;
    }

    /// Every piece's triangles into a picture of its own, and the model's box
    /// -- which is what the projection grid is measured against -- folded from
    /// those pictures on the device, with each mesh's own beside it.
    [[nodiscard]] Result<void> packMeshes(std::vector<usd::StageMesh>& meshes) {
        gpu::Device& device = library_->device();
        ATHENEA_TRY(makePieces(meshes));
        const size_t pieces = pieces_.size();
        streams_.resize(pieces);
        skins_.resize(pieces);
        uv2s_.resize(pieces);
        triangles_.resize(pieces);
        uint64_t chunkTotal = 0;
        std::vector<uint32_t> chunkFirst(pieces, 0);
        std::vector<uint32_t> chunkCount(pieces, 0);
        // A mesh's pieces are consecutive, so its chunks are one run: the
        // box it is measured over is folded from that run.
        std::vector<uint32_t> meshChunkFirst(meshes.size(), 0);
        std::vector<uint32_t> meshChunkCount(meshes.size(), 0);
        for (size_t k = 0; k < pieces; ++k) {
            const uint64_t entries = uint64_t{pieces_[k].triangles} * 6;
            chunkFirst[k] = static_cast<uint32_t>(chunkTotal);
            chunkCount[k] = static_cast<uint32_t>((entries + kChunkEntries - 1) / kChunkEntries);
            const size_t m = pieces_[k].mesh;
            if (meshChunkCount[m] == 0) {
                meshChunkFirst[m] = chunkFirst[k];
            }
            meshChunkCount[m] += chunkCount[k];
            chunkTotal += chunkCount[k];
        }
        if (chunkTotal == 0) {
            return Error(ErrorCode::InvalidArgument, "no triangles to convert");
        }
        gpu::BufferDesc desc;
        desc.bytes = chunkTotal * 2 * 16;
        desc.elementBytes = 16;
        desc.label = "mesh2splat.extents";
        auto extents = gpu::Buffer::create(device, desc);
        if (!extents) return std::move(extents).error();
        // The model's box in the first two entries, then each mesh's own:
        // the per-mesh density is measured over those.
        desc.bytes = (1 + meshes.size()) * 2 * 16;
        desc.label = "mesh2splat.bounds";
        auto bounds = gpu::Buffer::create(device, desc);
        if (!bounds) return std::move(bounds).error();
        std::vector<uint32_t> sliceRuns;
        sliceRuns.reserve(meshes.size() * 2);
        for (size_t m = 0; m < meshes.size(); ++m) {
            sliceRuns.push_back(meshChunkFirst[m]);
            sliceRuns.push_back(meshChunkCount[m]);
        }
        auto sliceBuffer = gpu::Buffer::fromSpan<uint32_t>(device, sliceRuns, "mesh2splat.slices");
        if (!sliceBuffer) return std::move(sliceBuffer).error();

        gpu::CommandBatch batch(device);
        for (size_t k = 0; k < pieces; ++k) {
            const Piece& piece = pieces_[k];
            const usd::StageMesh& owner = meshes[piece.mesh];
            const geom::GpuMesh& mesh = owner.mesh;
            triangles_[k] = piece.triangles;
            if (piece.triangles == 0) {
                continue;
            }
            const uint64_t entries = uint64_t{piece.triangles} * 6;
            auto picture = image::Image::create(pictureFor(entries));
            if (!picture) return std::move(picture).error();
            streams_[k] = *picture;
            auto view = viewOf(*context_, streams_[k], "mesh2splat.stream");
            if (!view) return std::move(view).error();

            // The joints each corner is carried by, in a second picture of
            // exactly the same shape, so the two are addressed alike and the
            // effect needs no second set of dimensions.
            const usd::StageSkinning& skin = owner.skinning;
            gpu::Buffer influences;
            std::optional<gpu::Buffer> skinView;
            if (skin.bound && !skin.influences.empty()) {
                gpu::BufferDesc held;
                held.bytes = skin.influences.size() * 4;
                held.elementBytes = 8;
                held.label = "mesh2splat.influences";
                auto made = gpu::Buffer::create(device, held, skin.influences.data());
                if (!made) return std::move(made).error();
                influences = std::move(*made);
                auto second = image::Image::create(pictureFor(entries));
                if (!second) return std::move(second).error();
                skins_[k] = *second;
                auto held2 = viewOf(*context_, skins_[k], "mesh2splat.skin");
                if (!held2) return std::move(held2).error();
                skinView = std::move(*held2);
            }

            const geom::GpuPrimvar* normals = mesh.primvar("normals");
            const geom::GpuPrimvar* uvs = mesh.primvar("st");
            // The second set of texture coordinates, where a material reads
            // some of its maps by one: a third picture of the same shape.
            const geom::GpuPrimvar* uvs2 = mesh.primvar("st2");
            std::optional<gpu::Buffer> uv2View;
            if (uvs2 != nullptr) {
                auto third = image::Image::create(pictureFor(entries));
                if (!third) return std::move(third).error();
                uv2s_[k] = *third;
                auto held3 = viewOf(*context_, uv2s_[k], "mesh2splat.uv2");
                if (!held3) return std::move(held3).error();
                uv2View = std::move(*held3);
            }
            const uint32_t stride = static_cast<uint32_t>(streams_[k]->stride());
            const uint32_t chunkThreads = chunkCount[k];
            const auto bind = [&](rhi::ShaderCursor cursor) {
                cursor["positions"].setBinding(mesh.positions.rhi());
                cursor["indices"].setBinding(mesh.indices.rhi());
                cursor["triangleCorners"].setBinding(mesh.triangleCorners.rhi());
                cursor["triangleFaces"].setBinding(mesh.triangleFaces.rhi());
                // Every buffer the kernel declares must be bound, there or
                // not: a missing primvar is said with its count, not by
                // leaving a binding empty.
                cursor["normals"].setBinding(normals != nullptr ? normals->values.rhi()
                                                                : mesh.positions.rhi());
                cursor["uvs"].setBinding(uvs != nullptr ? uvs->values.rhi() : mesh.positions.rhi());
                cursor["uvs2"].setBinding(uvs2 != nullptr ? uvs2->values.rhi() : mesh.positions.rhi());
                cursor["influences"].setBinding(influences.valid() ? influences.rhi()
                                                                   : mesh.positions.rhi());
                cursor["skinStream"].setBinding(skinView ? skinView->rhi() : view->rhi());
                cursor["uv2Stream"].setBinding(uv2View ? uv2View->rhi() : view->rhi());
                cursor["stream"].setBinding(view->rhi());
                cursor["extents"].setBinding(extents->rhi());
                cursor["pack"]["triangles"].setData(piece.triangles);
                cursor["pack"]["listed"].setData(piece.list.valid() ? 1u : 0u);
                cursor["triangleList"].setBinding(piece.list.valid() ? piece.list.rhi() : mesh.indices.rhi());
                cursor["pack"]["destFirst"].setData(uint32_t{0});
                cursor["pack"]["normalMode"].setData(normals != nullptr
                                                         ? static_cast<uint32_t>(normals->interpolation)
                                                         : kNoPrimvar);
                cursor["pack"]["normalCount"].setData(normals != nullptr ? normals->count : 0U);
                cursor["pack"]["uvMode"].setData(uvs != nullptr ? static_cast<uint32_t>(uvs->interpolation)
                                                                : kNoPrimvar);
                cursor["pack"]["uvCount"].setData(uvs != nullptr ? uvs->count : 0U);
                cursor["pack"]["uv2Mode"].setData(uvs2 != nullptr ? static_cast<uint32_t>(uvs2->interpolation)
                                                                  : kNoPrimvar);
                cursor["pack"]["uv2Count"].setData(uvs2 != nullptr ? uvs2->count : 0U);
                cursor["pack"]["points"].setData(mesh.points);
                cursor["pack"]["corners"].setData(mesh.corners);
                cursor["pack"]["destWidth"].setData(kRowEntries);
                cursor["pack"]["destStride"].setData(stride);
                cursor["pack"]["chunkFirst"].setData(uint32_t{0});
                cursor["pack"]["perPoint"].setData(skinView ? skin.perPoint : 0U);
                for (uint32_t r = 0; r < 3; ++r) {
                    const std::string world = "toWorld" + std::to_string(r);
                    const std::string normal = "normalTo" + std::to_string(r);
                    cursor["pack"][world.c_str()].setData(owner.toWorld.data() + r * 4, 16);
                    cursor["pack"][normal.c_str()].setData(owner.normalToWorld.data() + r * 4, 16);
                }
                cursor["pack"]["entries"].setData(static_cast<uint32_t>(entries));
                cursor["pack"]["chunkSize"].setData(kChunkEntries);
                cursor["pack"]["chunkCount"].setData(chunkThreads);
            };
            pack_.dispatch(batch, {piece.triangles, 1, 1}, bind);
            // Every mesh's chunks go into one buffer, each at its own offset,
            // so that one reduce at the end gives the model's box.
            const uint32_t first = chunkFirst[k];
            chunks_.dispatch(batch, {chunkThreads, 1, 1}, [&](rhi::ShaderCursor cursor) {
                bind(cursor);
                cursor["pack"]["chunkFirst"].setData(first);
            });
        }
        const uint32_t total = static_cast<uint32_t>(chunkTotal);
        reduce_.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["extents"].setBinding(extents->rhi());
            cursor["result"].setBinding(bounds->rhi());
            cursor["params"]["count"].setData(total * 2);
            cursor["params"]["chunkSize"].setData(kChunkEntries);
            cursor["params"]["chunkCount"].setData(total);
        });
        reduceSlices_.dispatch(batch, {static_cast<uint32_t>(meshes.size()), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["extents"].setBinding(extents->rhi());
            cursor["slices"].setBinding(sliceBuffer->rhi());
            cursor["result"].setBinding(bounds->rhi());
            cursor["params"]["slices"].setData(static_cast<uint32_t>(meshes.size()));
            cursor["params"]["resultFirst"].setData(2u);
        });
        ATHENEA_TRY(batch.submit(true));
        for (const image::ImagePtr& stream : streams_) {
            if (stream) {
                stream->deviceWrote();
            }
        }
        for (const image::ImagePtr& skin : skins_) {
            if (skin) {
                skin->deviceWrote();
            }
        }
        for (const image::ImagePtr& uv2 : uv2s_) {
            if (uv2) {
                uv2->deviceWrote();
            }
        }
        auto box = bounds->readAll<float>(device);
        if (!box) return std::move(box).error();
        for (int axis = 0; axis < 3; ++axis) {
            boundsMin_[axis] = (*box)[static_cast<size_t>(axis)];
            boundsMax_[axis] = (*box)[4 + static_cast<size_t>(axis)];
        }
        meshBounds_.resize(meshes.size());
        for (size_t k = 0; k < meshes.size(); ++k) {
            const size_t at = (1 + k) * 8;
            for (size_t axis = 0; axis < 3; ++axis) {
                meshBounds_[k][axis] = (*box)[at + axis];
                meshBounds_[k][3 + axis] = (*box)[at + 4 + axis];
            }
            // A mesh with no triangles folded nothing: give it the model's box.
            if (meshChunkCount[k] == 0) {
                for (size_t axis = 0; axis < 3; ++axis) {
                    meshBounds_[k][axis] = boundsMin_[axis];
                    meshBounds_[k][3 + axis] = boundsMax_[axis];
                }
            }
        }
        boxes_ = std::move(*bounds);
        return ok();
    }

    /// The camera a conversion sizes its cells by (`--cell-from-camera`),
    /// and how many pixels across its image is.
    void setCamera(const usd::StageCamera& camera, uint32_t pixels) {
        camera_ = camera;
        cameraPixels_ = pixels;
    }

    /// Every piece's cell, its factor and what the effect is given for it,
    /// worked out on the device (`athenea/usd/mesh2splat_cells` says what
    /// each value is); read back as the answer.
    [[nodiscard]] Result<void> deriveCells() {
        gpu::Device& device = library_->device();
        const uint32_t pieces = static_cast<uint32_t>(pieces_.size());
        std::vector<uint32_t> meshOf(pieces, 0);
        for (uint32_t p = 0; p < pieces; ++p) {
            meshOf[p] = static_cast<uint32_t>(pieces_[p].mesh);
        }
        auto meshBuffer = gpu::Buffer::fromSpan<uint32_t>(device, meshOf, "mesh2splat.pieceMesh");
        auto wantBuffer = gpu::Buffer::fromSpan<uint32_t>(device, wantedBy_, "mesh2splat.wanted");
        auto shareBuffer = gpu::Buffer::fromSpan<uint32_t>(device, shareOf_, "mesh2splat.share");
        // What each piece's surface asks (the effect's measures, zero before
        // it is measured), and the four numbers of its material the rules
        // read: base roughness, metallic, specular weight, transmission.
        measures_.resize(uint64_t{pieces} * kMeasureWords, 0.0F);
        std::vector<float> looks(uint64_t{pieces} * 4, 0.0F);
        for (uint32_t p = 0; p < pieces; ++p) {
            const usd::StageMaterial& m = *pieces_[p].material;
            looks[uint64_t{p} * 4 + 0] = m.roughness;
            looks[uint64_t{p} * 4 + 1] = m.metallic;
            looks[uint64_t{p} * 4 + 2] = m.specularWeight;
            looks[uint64_t{p} * 4 + 3] = m.transmission;
        }
        std::vector<float> measured = measures_;
        if (measured.empty()) {
            measured.assign(1, 0.0F);
        }
        auto measureBuffer = gpu::Buffer::fromSpan<float>(device, measured, "mesh2splat.measures");
        if (looks.empty()) {
            looks.assign(4, 0.0F);
        }
        auto lookBuffer = gpu::Buffer::fromSpan<float>(device, looks, "mesh2splat.looks");
        gpu::BufferDesc desc;
        desc.bytes = (3 + uint64_t{pieces} * kCellRows) * 4;
        desc.elementBytes = 4;
        desc.label = "mesh2splat.cells";
        auto cells = gpu::Buffer::create(device, desc);
        if (!meshBuffer || !wantBuffer || !shareBuffer || !measureBuffer || !lookBuffer || !cells) {
            return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot work out the cells");
        }
        gpu::CommandBatch batch(device);
        cells_.dispatch(batch, {std::max(pieces, 1u), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["bounds"].setBinding(boxes_.rhi());
            cursor["pieceMesh"].setBinding(meshBuffer->rhi());
            cursor["wanted"].setBinding(wantBuffer->rhi());
            cursor["share"].setBinding(shareBuffer->rhi());
            cursor["measures"].setBinding(measureBuffer->rhi());
            cursor["looks"].setBinding(lookBuffer->rhi());
            cursor["cells"].setBinding(cells->rhi());
            rhi::ShaderCursor c = cursor["params"];
            c["pieces"].setData(pieces);
            c["resolution"].setData(options_->resolution);
            c["cellMin"].setData(static_cast<float>(options_->cellMin));
            c["cellMax"].setData(static_cast<float>(options_->cellMax));
            c["perMesh"].setData(perMesh_ ? 1u : 0u);
            c["camera"].setData(camera_ ? 1u : 0u);
            c["refineMetal"].setData(static_cast<float>(options_->refineMetalMost));
            c["refineTexture"].setData(static_cast<float>(options_->refineTextureMost));
            c["refineGlass"].setData(static_cast<float>(options_->refineGlassMost));
            c["turnPerLobe"].setData(kTurnPerLobe);
            c["alphaMin"].setData(kAlphaMin);
            c["sharpRoughness"].setData(kSharpRoughness);
            c["detailShare"].setData(kDetailShare);
            c["coarsen"].setData(static_cast<float>(options_->lodCoarsen));
            if (camera_) {
                c["aperture"].setData(camera_->horizontalAperture);
                c["focal"].setData(camera_->focalLength);
                c["pixels"].setData(static_cast<float>(cameraPixels_));
                c["near"].setData(camera_->nearClip);
                c["toWorld0"].setData(camera_->toWorld.data(), 16);
                c["toWorld1"].setData(camera_->toWorld.data() + 4, 16);
                c["toWorld2"].setData(camera_->toWorld.data() + 8, 16);
            }
        });
        ATHENEA_TRY(batch.submit(true));
        auto read = cells->readAll<float>(device);
        if (!read) return std::move(read).error();
        cellValues_ = std::move(*read);
        modelCell_ = static_cast<double>(cellValues_[0]);
        cellMin_ = static_cast<double>(cellValues_[1]);
        cellMax_ = static_cast<double>(cellValues_[2]);
        return ok();
    }

    /// The maps every material names -- a mesh's and its subsets' -- decoded
    /// once and handed over as pictures.
    [[nodiscard]] Result<void> loadTextures() {
        if (options_->noTextures) {
            return ok();
        }
        const auto ask = [&](const usd::StageTexture& texture) {
            if (!texture.empty() && !ids_.contains(texture.file)) {
                ids_[texture.file] = textures_->request(
                    texture.file, texture.srgb ? "srgb_texture" : "raw");
            }
        };
        for (const Piece& piece : pieces_) {
            const usd::StageMaterial& material = *piece.material;
            ask(material.albedo);
            ask(material.normal);
            ask(material.metallicMap);
            ask(material.roughnessMap);
            // The cut-out too: it was never asked for, and passed only while
            // it happened to be the normal map's file (the sparrow's feathers
            // read their alpha off it). With the normal map repaired into a
            // file of its own, the cut silently went.
            ask(material.opacityMap);
            // What it gives off, where that is a map. sRGB where the file
            // says so: a map of light is a colour like any other.
            ask(material.emissionMap);
            // The maps on the layers, sRGB where the file says so: a
            // specular or sheen colour is a colour.
            for (const usd::StageMaterial::LayerMap& map : material.layerMaps) {
                ask(map.texture);
            }
            if (!options_->noDisplacement) {
                ask(material.displacementMap);
            }
        }
        if (ids_.empty()) {
            return ok();
        }
        auto loaded = textures_->commit();
        if (!loaded) return std::move(loaded).error();
        sampler_ = textures_->sampler(material::Wrap::Repeat, material::Wrap::Repeat);
        cli::out("mesh2splat: %zu of %zu textures decoded\n", *loaded, ids_.size());
        for (const auto& [file, id] : ids_) {
            const material::TextureInfo& info = textures_->info(id);
            if (!info.loaded) {
                cli::err("mesh2splat: '%s' did not decode: %s\n", file.c_str(),
                             info.error.c_str());
            }
        }
        return ok();
    }

    /// One map as a picture, cached. Without `pack` it is one file in all four
    /// channels -- an albedo, a normal map. With it, the two files are packed
    /// as glTF packs them, metallic in blue and roughness in green, which is
    /// what the conversion reads, and either of them may be absent.
    [[nodiscard]] Result<image::ImagePtr> mapPicture(const std::string& metallic,
                                                     const std::string& roughness, bool pack = false) {
        const MapKey key{metallic, roughness, pack};
        if (const auto held = maps_.find(key); held != maps_.end()) {
            return held->second;
        }
        const auto sizeOf = [&](const std::string& file, uint32_t& width, uint32_t& height) {
            const auto id = ids_.find(file);
            if (id == ids_.end()) {
                return;
            }
            const material::TextureInfo& info = textures_->info(id->second);
            if (info.loaded) {
                width = std::max(width, info.width);
                height = std::max(height, info.height);
            }
        };
        uint32_t width = 0;
        uint32_t height = 0;
        sizeOf(metallic, width, height);
        sizeOf(roughness, width, height);
        if (width == 0 || height == 0) {
            return image::ImagePtr{};
        }
        if (options_->textureSize > 0) {
            width = std::min(width, options_->textureSize);
            height = std::min(height, options_->textureSize);
        }
        auto picture = image::Image::create({0, 0, static_cast<int32_t>(width), static_cast<int32_t>(height)});
        if (!picture) return std::move(picture).error();
        auto view = viewOf(*context_, *picture, "mesh2splat.map");
        if (!view) return std::move(view).error();

        gpu::CommandBatch batch(library_->device());
        const uint32_t stride = static_cast<uint32_t>((*picture)->stride());
        // `fallback` is what the picture holds where no texture wrote, and
        // the kernel multiplies it into the material's own value: a channel
        // with no map leaves that value as it is, so it is one. It was
        // (roughness 0.5, metallic 0), which made a metal with only a
        // roughness map a dielectric -- 1 x 0 -- and halved a roughness that
        // came with only a metallic map.
        const std::array<float, 4> defaults{1.0F, 1.0F, 1.0F, 1.0F};
        const auto write = [&](const std::string& file, uint32_t channels, bool clear) {
            const auto id = ids_.find(file);
            const uint32_t which = id != ids_.end() ? id->second : 0;
            rows_.dispatch(batch, {width, height, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["rows"].setBinding(view->rhi());
                textures_->bind(cursor["table"]);
                cursor["params"]["id"].setData(which);
                cursor["params"]["sampler"].setData(sampler_);
                cursor["params"]["width"].setData(width);
                cursor["params"]["height"].setData(height);
                cursor["params"]["stride"].setData(stride);
                cursor["params"]["channels"].setData(channels);
                cursor["params"]["fromChannel"].setData(uint32_t{0});
                cursor["params"]["clear"].setData(clear ? 1U : 0U);
                cursor["params"]["base"].setData(uint32_t{0});
                cursor["params"]["fallback"].setData(defaults.data(), 16);
            });
        };
        if (!pack) {
            write(metallic, 15, true);   // a picture of its own: albedo, a normal map
        } else {
            // Blue is metallic, green is roughness: glTF's packing, and what
            // their fragment shader reads. The defaults go down first, so a
            // material that names one map and not the other keeps the
            // default for the one it does not name -- which is what it meant.
            write({}, 0, true);
            if (!metallic.empty()) {
                write(metallic, 4, false);
            }
            if (!roughness.empty()) {
                write(roughness, 2, false);
            }
        }
        ATHENEA_TRY(batch.submit(true));
        (*picture)->deviceWrote();
        maps_[key] = *picture;
        return *picture;
    }

    [[nodiscard]] Result<usd::DeviceSplatRecords> convert(aofx::Effect& effect,
                                                          std::vector<usd::StageMesh>& meshes) {
        usd::DeviceSplatRecords raw;
        raw.source = options_->stage;
        raw.encoding.x = 0; raw.encoding.y = 1; raw.encoding.z = 2; raw.encoding.opacity = 3;
        raw.encoding.scale0 = 4; raw.encoding.scale1 = 5; raw.encoding.scale2 = 6;
        raw.encoding.rotW = 7; raw.encoding.rotX = 8; raw.encoding.rotY = 9; raw.encoding.rotZ = 10;
        raw.encoding.dc0 = 11; raw.encoding.dc1 = 12; raw.encoding.dc2 = 13;
        raw.encoding.restBase = 23;
        raw.encoding.restPerColour = options_->bake ? kRestPerDegree[std::min(options_->bakeDegree, 3u)] : 0;
        raw.encoding.restColourOuter = 0;   // rgb per basis, which is how the bake writes them
        // What the gaussian reflects with, which is what lets a relit cloud
        // show the sheen its mesh had: two more floats a record.
        raw.encoding.metallic = 14;
        raw.encoding.roughness = 15;
        raw.encoding.transmission = 16;
        // AND WHICH WAY THE SURFACE FACED where the normal map turned it: the
        // shading normal, apart from the frame (whose short axis is the face's
        // own normal unless --normal-map-turns). Free -- the kernel worked it
        // out for every gaussian -- and what lets a relit cloud keep the
        // relief its mesh had.
        raw.encoding.normal = 17;
        // AND THE LIGHT IT GIVES OFF, where any material of the stage gives
        // off any: linear radiance, which a relit or transferred cloud adds
        // and a baked one already holds. The three floats are there either
        // way and say nothing when no material emits, so no file carries an
        // emission of zeros.
        // Every piece's material: a subset may be the lamp of its mesh.
        emits_ = std::any_of(pieces_.begin(), pieces_.end(),
                             [](const Piece& piece) { return piece.material->emits(); });
        raw.encoding.emission = emits_ ? 20u : io::SplatEncoding::kNoField;
        // AND WHAT THE MATERIALS LAYER OVER THEIR BASE -- a car's lacquer, a
        // specular's tint, a sheen -- where any of the stage's does: thirteen
        // floats more, last, after the harmonics the bake writes.
        layered_ = std::any_of(pieces_.begin(), pieces_.end(),
                               [](const Piece& piece) { return piece.material->layered(); });
        // AND WHETHER ANY MATERIAL HAS A FIELD THE STAGE COULD NOT SAY, which a
        // TX bake then reads back from the material itself (StageMaterial::sampled).
        sampling_ = std::any_of(pieces_.begin(), pieces_.end(),
                                [](const Piece& piece) { return piece.material->sampled != 0; });
        // AND HOW THE SURFACE TURNS UNDER EACH GAUSSIAN, for a TX transfer: a
        // frame turns the reflection across the gaussian by it. Apart from
        // the records, three floats a gaussian; not where the levels of
        // detail reorder the cloud or a skeleton carries it.
        curved_ = options_->transfer && options_->transferCells > 0 && options_->lodLevels <= 1 &&
                  !options_->skinned;
        raw.encoding.floatsPerRecord = recordFloats();
        raw.encoding.lobes = layered_ ? raw.encoding.floatsPerRecord - 13 : io::SplatEncoding::kNoField;
        raw.encoding.opacity_ = io::SplatEncoding::Opacity::Linear;
        raw.encoding.scale_ = io::SplatEncoding::Scale::Linear;
        // LINEAR LIGHT, BAKED OR NOT. Not baked, the colours are a
        // material's albedo; baked, the harmonics are fitted to the light the
        // paths returned, already in the form a cloud keeps them (the kernel
        // shifted the constant term). Neither is a capture's sRGB, and the
        // file says so (`primvars:athenea:splat:linear`): every cloud is
        // blended in linear light, and this one's colours are drawn as they
        // are.
        raw.encoding.colour = options_->bake ? io::SplatEncoding::Colour::ShDc
                                             : io::SplatEncoding::Colour::LinearLight;
        raw.linear = true;
        raw.encoding.rest = io::SplatEncoding::Rest::Float;
        raw.encoding.rotation = io::SplatEncoding::Rotation::Float;

        uint64_t written = 0;
        uint64_t wanted = 0;
        uint64_t degenerate = 0;
        uint64_t capped = 0;   ///< cells the relief wanted split finer than --displace-refine
        uint64_t beyond = 0;   ///< cells a triangle had past --max-cells, left unwalked
        size_t   unconverted = 0;   ///< meshes the budget ran out before
        uint32_t reruns = 0;
        // THE CELL'S BOUNDS, DERIVED ONCE. Per mesh, no mesh is coarser than
        // the model's cell (nothing loses density against per-model) and none
        // finer than an eighth of it: a density ratio of 64 between the
        // finest part and the coarsest, which is about what a floor and the
        // car on it are apart, and which keeps a bolt from walking a grid
        // sixteen hundred times finer than the body's. Worked out on the
        // device over the boxes it folded (`mesh2splat_cells`), with the
        // cell each piece walks -- from a camera, where one is given.
        perMesh_ = options_->density == "per-mesh";
        // EACH MESH'S RANK AMONG THE STAGE'S BY PRIM PATH: what the cloud's
        // order and its `sourceMesh` say, the same whatever order the stage
        // was traversed in (bookkeeping over names).
        {
            std::vector<size_t> byPath(meshes.size());
            for (size_t m = 0; m < meshes.size(); ++m) byPath[m] = m;
            std::stable_sort(byPath.begin(), byPath.end(),
                             [&](size_t a, size_t b) { return meshes[a].path < meshes[b].path; });
            meshRank_.assign(meshes.size(), 0);
            sourceMeshes_.clear();
            for (size_t r = 0; r < byPath.size(); ++r) {
                meshRank_[byPath[r]] = static_cast<uint32_t>(r);
                sourceMeshes_.push_back(meshes[byPath[r]].path);
            }
        }
        const size_t pieces = pieces_.size();
        wantedBy_.assign(pieces, 0);
        shareOf_.assign(pieces, 0);
        measures_.assign(pieces * kMeasureWords, 0.0F);
        floorKeep_.assign(pieces, 1.0F);
        ATHENEA_TRY(deriveCells());
        // Which glass is a sheet or a slab, now that the cell is known.
        ATHENEA_TRY(classifySheets());
        // Where each surface stops or folds.
        ATHENEA_TRY(markEdges());
        if (perMesh_ && !camera_) {
            cli::out("mesh2splat: density per mesh: %u cells across each mesh's longest side, the cell "
                        "held between %.4g and %.4g (the model's is %.4g)\n",
                        options_->resolution, cellMin_, cellMax_, modelCell_);
        }

        // WHAT EVERY PIECE WANTS, BEFORE ANY IS CONVERTED.
        //
        // The budget used to be spent in mesh order: a budget too small kept
        // the first meshes whole and the last ones not at all -- a car whose
        // wheels came after its body had none. So every piece is counted
        // first: the effect counts everything a run would write whatever its
        // budget, so a run with room for one gaussian is the count, and
        // costs a count and a scan. Then the budget is shared in proportion
        // to what each wants -- which is the same as one density floor for
        // all of them: every piece walks a cell sqrt(wanted / budget) times
        // coarser, so every mesh loses density alike and none is dropped.
        //
        // AND WHAT EACH PIECE'S SURFACE ASKS, measured by the same run
        // (`m2sMeasure`): how its normal turns under a cell, how fine and how
        // busy its albedo is there. `mesh2splat_cells` makes the cell of a
        // sharp reflector that turns, and of a busy map, finer; those pieces
        // are counted again at their new cell before the budget is shared.
        const bool refining =
            options_->refineMetalMost > 1.0 || options_->refineTextureMost > 1.0 || options_->refineGlassMost > 1.0;
        uint64_t total = 0;
        // NOT CONVERTED, STILL THERE: a skipped prim wants nothing, so it
        // takes none of the budget and writes no gaussian, but the stage
        // the bake traces keeps it -- its light, its shadow, its bounce.
        const auto skipped = [&](const std::string& path) {
            return std::any_of(options_->skip.begin(), options_->skip.end(), [&](const std::string& prim) {
                return path == prim ||
                       (path.size() > prim.size() && path.compare(0, prim.size(), prim) == 0 && path[prim.size()] == '/');
            });
        };
        // FIBRES COUNT ON THEIR OWN: a strand's gaussians do not depend on the
        // cell, so a coarser cell would not make fewer of them, and the
        // surfaces would pay for it. What they count is theirs, and the
        // surfaces share what is left.
        uint64_t fibreTotal = 0;
        const auto isFibre = [&](size_t k) { return meshes[pieces_[k].mesh].fibres; };
        for (size_t k = 0; k < pieces; ++k) {
            if (triangles_[k] == 0 || coversNothing(*pieces_[k].material) || skipped(pieces_[k].path)) {
                continue;
            }
            auto counted = runOne(effect, meshes[pieces_[k].mesh], k, 1, 0, refining && !isFibre(k));
            if (!counted) return std::move(counted).error();
            wantedBy_[k] = static_cast<uint32_t>(std::min<uint64_t>(counted->wanted, 0xFFFFFFFFu));
            (isFibre(k) ? fibreTotal : total) += wantedBy_[k];
            if (refining && counted->measures.size() == kMeasureWords) {
                std::copy(counted->measures.begin(), counted->measures.end(),
                          measures_.begin() + static_cast<std::ptrdiff_t>(k * kMeasureWords));
            }
        }
        if (refining) {
            ATHENEA_TRY(deriveCells());
            total = 0;
            fibreTotal = 0;
            for (size_t k = 0; k < pieces; ++k) {
                if (wantedBy_[k] > 0 && refinedBy(k) > 1.0 && !isFibre(k)) {
                    auto counted = runOne(effect, meshes[pieces_[k].mesh], k, 1, 0);
                    if (!counted) return std::move(counted).error();
                    wantedBy_[k] = static_cast<uint32_t>(std::min<uint64_t>(counted->wanted, 0xFFFFFFFFu));
                }
                (isFibre(k) ? fibreTotal : total) += wantedBy_[k];
            }
        }
        if (fibreTotal > 0) {
            cli::out("mesh2splat: the fibres want %llu gaussians, their own; the surfaces share the %llu left\n",
                     static_cast<unsigned long long>(fibreTotal),
                     static_cast<unsigned long long>(options_->maxSplats > fibreTotal
                                                         ? options_->maxSplats - fibreTotal : 0));
        }
        const uint64_t surfaceBudget = options_->maxSplats > fibreTotal ? options_->maxSplats - fibreTotal : 0;
        if (total > surfaceBudget) {
            // A slot for every piece that wants any, and the rest of the
            // budget in proportion: counts, not values.
            uint64_t wanting = 0;
            for (size_t k = 0; k < pieces; ++k) {
                wanting += wantedBy_[k] > 0 && !isFibre(k) ? 1 : 0;
            }
            const uint64_t spread = surfaceBudget > wanting ? surfaceBudget - wanting : 0;
            // A PIECE ASKED FOR IN MORE DETAIL (`--detail PRIM=FACTOR`) takes
            // FACTOR^2 times its proportional part, so its cell comes out
            // FACTOR times finer than the others' -- never more than it
            // wants; what it cannot take goes back to the rest, a few rounds.
            std::vector<std::pair<std::string, double>> details;
            for (const std::string& said : options_->detail) {
                const size_t equals = said.find('=');
                if (equals != std::string::npos) {
                    details.emplace_back(said.substr(0, equals), std::max(std::atof(said.c_str() + equals + 1), 0.01));
                }
            }
            std::vector<double> weight(pieces, 1.0);
            for (size_t k = 0; k < pieces; ++k) {
                for (const auto& [prim, factor] : details) {
                    const std::string& path = pieces_[k].path;
                    if (path == prim || (path.size() > prim.size() && path.compare(0, prim.size(), prim) == 0 &&
                                         path[prim.size()] == '/')) {
                        weight[k] = factor * factor;
                    }
                }
            }
            std::vector<bool> full(pieces, false);
            for (size_t k = 0; k < pieces; ++k) {
                if (isFibre(k)) {
                    full[k] = true;
                    shareOf_[k] = wantedBy_[k];
                }
            }
            uint64_t left = spread;
            for (int round = 0; round < 8; ++round) {
                double sum = 0.0;
                for (size_t k = 0; k < pieces; ++k) {
                    sum += !full[k] && wantedBy_[k] > 0 ? weight[k] * wantedBy_[k] : 0.0;
                }
                if (sum <= 0.0) {
                    break;
                }
                bool capped = false;
                uint64_t given = 0;
                for (size_t k = 0; k < pieces; ++k) {
                    if (full[k] || wantedBy_[k] == 0) {
                        continue;
                    }
                    const uint64_t part =
                        static_cast<uint64_t>(static_cast<double>(left) * weight[k] * wantedBy_[k] / sum);
                    shareOf_[k] = static_cast<uint32_t>(std::min<uint64_t>(part + 1, wantedBy_[k]));
                    if (part + 1 >= wantedBy_[k]) {
                        full[k] = true;
                        capped = true;
                        given += wantedBy_[k];
                    }
                }
                if (!capped) {
                    break;
                }
                left = left > given ? left - given : 0;
            }
            ATHENEA_TRY(deriveCells());
            cli::err(
                         "mesh2splat: warning: the meshes want %llu splats and --max-splats is %llu: the budget "
                         "is shared in proportion, every piece's cell coarsened alike\n",
                         static_cast<unsigned long long>(total),
                         static_cast<unsigned long long>(options_->maxSplats));
            // THE SHARE IS WHAT THE COARSER CELL WANTS, COUNTED AGAIN.
            //
            // The cell is coarsened by sqrt(wanted / share), which is right
            // for the inside of a surface and wrong at its edges: the cells a
            // triangle's border cuts, and a thin triangle's whole walk, shrink
            // with the cell and not with its square. So a piece walked at its
            // coarser cell wanted more than its share, the share capped it,
            // and since a triangle the budget cuts into writes nothing, what
            // it lost were its last whole triangles. On the overon set (22
            // Oct) thirty meshes were 15892 gaussians short in all, and a
            // 0.44 by 0.4 m triangle of an orange wall was a hole the host's
            // background showed through.
            //
            // So every piece is counted again at the cell it will walk, and
            // that count is its share. The proportional shares are scaled
            // alike -- the pieces keep their ratios -- by the largest factor
            // whose counts together still fit the budget: a step from the
            // first count by budget / sum, then halving between a factor that
            // fit and one that did not. A count is a step function of the
            // cell (a thin strip's cells come in whole rows), so the search
            // stops within 1% under the budget or after twelve rounds, on the
            // best fit it saw. A cell a little coarser for every piece, and no
            // triangle left out.
            const std::vector<uint32_t> proportional = shareOf_;
            std::vector<uint32_t>       counted(pieces, 0);
            std::vector<uint32_t>       best;
            uint64_t                    bestSum = 0;
            double                      bestScale = 0.0;
            double                      evaluated = 1.0;   // the factor the cells now stand at
            const auto shareAt = [&](double factor) -> Result<void> {
                for (size_t k = 0; k < pieces; ++k) {
                    if (wantedBy_[k] > 0) {
                        const double share = std::floor(static_cast<double>(proportional[k]) * factor);
                        shareOf_[k] = static_cast<uint32_t>(
                            std::clamp(share, 1.0, static_cast<double>(wantedBy_[k])));
                    }
                }
                return deriveCells();
            };
            constexpr int kRounds = 12;
            const auto search = [&]() -> Result<void> {
                best.clear();
                bestSum = 0;
                bestScale = 0.0;
                double fits = 0.0;   // the largest factor seen to fit
                double over = 0.0;   // the smallest seen not to, 0: none yet
                double scale = 1.0;
                if (evaluated != 1.0) {
                    ATHENEA_TRY(shareAt(1.0));
                    evaluated = 1.0;
                }
                for (int round = 0; round < kRounds; ++round) {
                    if (round > 0) {
                        ATHENEA_TRY(shareAt(scale));
                        evaluated = scale;
                    }
                    uint64_t sum = 0;
                    for (size_t k = 0; k < pieces; ++k) {
                        if (wantedBy_[k] == 0) {
                            continue;
                        }
                        auto again = runOne(effect, meshes[pieces_[k].mesh], k, 1, 0);
                        if (!again) return std::move(again).error();
                        counted[k] = static_cast<uint32_t>(std::min<uint64_t>(again->wanted, 0xFFFFFFFFu));
                        sum += counted[k];
                    }
                    if (sum <= options_->maxSplats) {
                        if (best.empty() || sum > bestSum) {
                            best = counted;
                            bestSum = sum;
                            bestScale = scale;
                        }
                        fits = std::max(fits, scale);
                        if (sum * 100 >= options_->maxSplats * 99) {
                            break;   // within 1% under the budget
                        }
                    } else {
                        over = over > 0.0 ? std::min(over, scale) : scale;
                    }
                    const double step =
                        static_cast<double>(options_->maxSplats) / static_cast<double>(std::max<uint64_t>(sum, 1));
                    const double next = fits > 0.0 && over > 0.0 ? 0.5 * (fits + over) : scale * step;
                    if (over > 0.0 && fits > 0.0 && over - fits < 1.0e-4 * over) {
                        break;   // nothing between the two to find
                    }
                    scale = next;
                }
                return ok();
            };
            ATHENEA_TRY(search());
            // WHERE NO CELL FITS, A PART IS THINNED ACROSS ITSELF, NOT CUT.
            //
            // A triangle smaller than a cell is one gaussian at any cell, so
            // a stage of thin triangles -- a hair tube is three faces 0.16 mm
            // across -- counts nearly the same however coarse the cell, and
            // where those alone are over the budget no factor fits. The
            // conversion's cut then kept the first triangles in the mesh's
            // order: Einar's beard wrote 0.36 M of the 0.97 M it counted, the
            // first 37 % of its strands whole and the rest not at all. So,
            // back at the proportional shares, each piece over its share is
            // counted once more with none of its sub-cell triangles: what
            // they add is what can be thinned, and the share of them kept is
            // what the piece's share leaves. Counts, which is the host's
            // business; which triangles is a hash in the effect
            // (m2sFloorKept). The search then runs again over the thinned
            // counts. `--budget-in-order` leaves the cut as it was.
            if (best.empty() && !options_->budgetInOrder) {
                ATHENEA_TRY(shareAt(1.0));
                evaluated = 1.0;
                size_t thinned = 0;
                for (size_t k = 0; k < pieces; ++k) {
                    if (wantedBy_[k] == 0 || isFibre(k)) {
                        continue;
                    }
                    auto coarse = runOne(effect, meshes[pieces_[k].mesh], k, 1, 0);
                    if (!coarse) return std::move(coarse).error();
                    if (coarse->wanted <= proportional[k]) {
                        continue;
                    }
                    floorKeep_[k] = 0.0F;
                    auto cells = runOne(effect, meshes[pieces_[k].mesh], k, 1, 0);
                    if (!cells) return std::move(cells).error();
                    const uint64_t floors = coarse->wanted - std::min(coarse->wanted, cells->wanted);
                    const uint64_t room = proportional[k] > cells->wanted ? proportional[k] - cells->wanted : 0;
                    floorKeep_[k] = floors > 0 ? static_cast<float>(std::min(1.0, static_cast<double>(room) /
                                                                                       static_cast<double>(floors)))
                                               : 1.0F;
                    if (floorKeep_[k] < 1.0F) {
                        ++thinned;
                        cli::out("mesh2splat: %s counts %llu at its cell for a share of %llu: %llu of them are "
                                 "sub-cell triangles, %.1f%% of those kept\n",
                                 pieces_[k].path.c_str(), static_cast<unsigned long long>(coarse->wanted),
                                 static_cast<unsigned long long>(proportional[k]),
                                 static_cast<unsigned long long>(floors),
                                 100.0 * static_cast<double>(floorKeep_[k]));
                    }
                }
                if (thinned > 0) {
                    ATHENEA_TRY(search());
                }
            }
            uint64_t sum = bestSum;
            if (best.empty()) {
                // Never seen to fit, thinned or not: the last count stands,
                // and the conversion's own cut keeps the first triangles, as
                // it did before.
                best = counted;
                sum = 0;
                for (size_t k = 0; k < pieces; ++k) sum += counted[k];
            } else if (bestScale != evaluated) {
                ATHENEA_TRY(shareAt(bestScale));   // the cells of the best fit, and its counts with them
            }
            for (size_t k = 0; k < pieces; ++k) {
                if (wantedBy_[k] > 0) {
                    shareOf_[k] = best[k];
                }
            }
            cli::out("mesh2splat: at their coarser cells the pieces want %llu splats, %.2f%% of --max-splats\n",
                     static_cast<unsigned long long>(sum),
                     100.0 * static_cast<double>(sum) /
                         static_cast<double>(std::max<uint64_t>(options_->maxSplats, 1)));
        } else {
            shareOf_ = wantedBy_;
        }
        for (size_t k = 0; k < pieces_.size(); ++k) {
            if (triangles_[k] == 0) {
                continue;
            }
            const Piece& piece = pieces_[k];
            const usd::StageMesh& owner = meshes[piece.mesh];
            const usd::StageMaterial& material = *piece.material;
            const uint64_t room = options_->maxSplats > written ? options_->maxSplats - written : 0;
            if (room == 0 || shareOf_[k] == 0) {
                if (room > 0) {
                    continue;   // it wanted nothing
                }
                // Said, not left to be noticed: every mesh from here on is
                // missing from the cloud.
                for (size_t rest = k; rest < pieces_.size(); ++rest) {
                    unconverted += triangles_[rest] > 0 ? 1 : 0;
                }
                break;
            }
            // THE MATTE NAMES PRIMS: a subset's gaussians are its mesh's,
            // as Hydra's ids are -- the matte picks the mesh, whatever its
            // faces are bound to.
            const uint32_t meshCrypto = athenea::core::cryptomatteId(owner.path);
            cryptoManifest_[owner.path] = meshCrypto;
            const usd::StageMaterial& what = material;
            cli::out("mesh2splat: %s uses %s (colour %.2f %.2f %.2f, albedo '%s', metallic %.2f, "
                        "roughness %.2f, transmission %.3f, opacity %.3f%s%s)\n",
                        piece.path.c_str(), what.path.empty() ? "no material" : what.path.c_str(),
                        static_cast<double>(what.baseColour[0]), static_cast<double>(what.baseColour[1]),
                        static_cast<double>(what.baseColour[2]), what.albedo.file.c_str(),
                        static_cast<double>(what.metallic), static_cast<double>(what.roughness),
                        static_cast<double>(what.transmission), static_cast<double>(what.opacity),
                        what.opacityMap.empty() ? ""
                        : what.opacityThreshold > 0.0F
                            ? (", cut-out at " + std::to_string(what.opacityThreshold)).c_str()
                            : ", coverage map",
                        what.emits() ? (", emission " + std::to_string(what.emission[0]) + " " +
                                        std::to_string(what.emission[1]) + " " + std::to_string(what.emission[2]) +
                                        (what.emissionMap.empty() ? "" : " x '" + what.emissionMap.file + "'"))
                                           .c_str()
                                     : "");
            if (what.layered()) {
                cli::out("mesh2splat: %s layers specular %.2f x (%.2f %.2f %.2f) at %.3f, coat %.2f rough %.2f "
                            "at %.3f, sheen (%.2f %.2f %.2f) rough %.2f\n",
                            piece.path.c_str(), static_cast<double>(what.specularWeight),
                            static_cast<double>(what.specularColour[0]), static_cast<double>(what.specularColour[1]),
                            static_cast<double>(what.specularColour[2]), static_cast<double>(what.ior),
                            static_cast<double>(what.coatWeight), static_cast<double>(what.coatRoughness),
                            static_cast<double>(what.coatIor), static_cast<double>(what.sheenColour[0]),
                            static_cast<double>(what.sheenColour[1]), static_cast<double>(what.sheenColour[2]),
                            static_cast<double>(what.sheenRoughness));
            }
            // A surface whose material says it is not there -- an opacity of
            // nothing, or a constant under its own threshold -- has no
            // gaussian worth writing.
            // (The count gave it no share.)
            if (coversNothing(what)) {
                cli::out("mesh2splat: %s covers nothing (opacity 0), skipped\n", piece.path.c_str());
                continue;
            }
            // A PICTURE FOR WHAT THIS MESH CAN WANT, NOT FOR THE WHOLE
            // BUDGET.
            //
            // The output used to be sized for everything still unconverted, a
            // mesh at a time. On the chess pawn, which has two, nobody
            // noticed; on a car of a hundred and sixty it asks the device for
            // a hundred and sixty pictures of a hundred and fifty megabytes,
            // the pool runs out around the thirteenth, and what it serves
            // instead is a heap image the effect cannot be handed.
            //
            // So the first run is sized by a guess, and the effect says how
            // many the mesh wanted whether or not they fit: a mesh that
            // overflows is run again at exactly that, and nothing else pays
            // for it.
            // A ceiling, because a picture is sixteen bytes an entry and six
            // entries a splat: two million is 192 MB, and the device pool
            // holds two gigabytes for every picture a conversion has open at
            // once. Asking for more than this does not fail, it dies --
            // measured on a car whose body wanted ten million at resolution
            // 1024 and took the process with it.
            // AND A MESH THAT WANTS MORE THAN THE CEILING IS CONVERTED IN
            // SLICES, each run starting at the triangle the last one's
            // budget cut into (the effect says which), in the mesh's own
            // order, so the output is the same array a single run of the
            // whole would have written. The sparrow's feathers wanted 6.7 M
            // and got the first 2.1 M: the cards later in the mesh -- half
            // the head and the breast -- were not in the cloud at all.
            constexpr uint64_t kRunCeiling = 2u << 20;
            uint64_t meshWritten = 0;
            uint64_t meshWanted = 0;
            bool     carried = false;
            uint32_t first = 0;
            uint32_t slices = 0;
            while (first < triangles_[k]) {
                // This piece's share, and never past the whole budget.
                const uint64_t global = options_->maxSplats > written ? options_->maxSplats - written : 0;
                const uint64_t mine = shareOf_[k] > meshWritten ? shareOf_[k] - meshWritten : 0;
                const uint64_t left = std::min(global, mine);
                if (left == 0) {
                    break;
                }
                // The count said how many: the first run is sized for them.
                const uint64_t guess = std::clamp<uint64_t>(left, 1, kRunCeiling);
                auto out = runOne(effect, owner, k, guess, first);
                if (!out) return std::move(out).error();
                if (out->wanted > out->written && out->written < std::min(left, kRunCeiling)) {
                    const uint64_t again = std::min({out->wanted, left, kRunCeiling});
                    if (again > guess) {
                        out = runOne(effect, owner, k, again, first);
                        if (!out) return std::move(out).error();
                        ++reruns;
                    }
                }
                if (slices == 0) {
                    meshWanted = out->wanted;   // the first run counts everything from here on
                    capped += out->capped;      // and so every cell the relief asked of
                    beyond += out->beyond;      // and every cell past the per-triangle bound
                }
                ++slices;
                written += out->written;
                meshWritten += out->written;
                degenerate += out->degenerate;
                // Into the cloud's own buffers, after everything before it,
                // on the device: the records, where the bake starts from,
                // and the joints.
                ATHENEA_TRY(keep(*out, written - out->written, material, piece, owner));
                displaced_ = displaced_ || (out->written > 0 && displaces(material));
                // WHICH PRIM THESE GAUSSIANS CAME FROM. The conversion knows
                // it -- this run is one mesh -- so the ancestry a matte needs
                // is inherited here and nowhere else (AtheneaSplatCryptomatteAPI).
                cryptoIds_.insert(cryptoIds_.end(), out->written, meshCrypto);
                // A MATERIAL THAT SCATTERS INSIDE: its gaussians, for the
                // transfer's diffusion solve (subsurfaceTransfer).
                // A list a gaussian long like the others, so that the
                // order by source (orderBySource) carries it along.
                int32_t sssIndex = -1;
                if (material.subsurfaceWeight > 0.0F) {
                    const auto found = std::find_if(sssParts_.begin(), sssParts_.end(),
                                                    [&](const SssPart& p) { return p.material == &material; });
                    sssIndex = static_cast<int32_t>(found - sssParts_.begin());
                    if (found == sssParts_.end()) sssParts_.push_back(SssPart{&material});
                }
                sssPartOf_.insert(sssPartOf_.end(), out->written, sssIndex);
                // And whether it is a sheet: a thin wall's transmission is
                // its gaussians' own transparency (see `glassOpacity`).
                thinWalled_.insert(thinWalled_.end(), out->written,
                                   thinGlassOf(k) ? int32_t{1} : int32_t{0});
                // And whether its metal is a Schlick (OpenPBR, glTF) rather
                // than a conductor: what a frame reflects a metal with.
                schlickMetal_.insert(schlickMetal_.end(), out->written,
                                     material.schlickMetal ? int32_t{1} : int32_t{0});
                // And whether its mesh is closed (markEdges): where its back
                // is hidden by its own front. Never a fibre's: its segments
                // (a, b, b) share every edge, and a strand has no back.
                closedOf_.insert(closedOf_.end(), out->written,
                                 k < closed_.size() && closed_[k] != 0 && !owner.fibres ? int32_t{1}
                                                                                         : int32_t{0});
                // And the material's own roughness, before --specular-filter
                // widens the stored one: what says whether a frame's field
                // answers the polish (splat_relight's kPolishFieldRoughness).
                // Under a map it is the map's, which a gaussian's record holds
                // widened; -1 then, which a frame reads as sharp.
                materialRoughness_.insert(
                    materialRoughness_.end(), out->written,
                    material.roughnessMap.empty() || options_->noTextures ? material.roughness : -1.0F);
                // AND WHAT ITS GLASS BENDS BY. A transmitting gaussian
                // refracts only with an index (rt_shade: `ior > 1`), and a
                // cloud keeps one: without it the pawn's glass head was a
                // milky ball in every mode, relit, transferred or baked.
                if (out->written > 0 && material.transmission > 0.0F && !thinGlassOf(k)) {
                    const float ior = material.ior;
                    if (glassIor_ > 0.0F && glassIor_ != ior) {
                        cli::err(
                                     "mesh2splat: %s bends by %.3f and an earlier glass by %.3f; the cloud's "
                                     "index is the first, and where the cloud carries the layers each gaussian "
                                     "bends by its own specular index instead\n",
                                     piece.path.c_str(), static_cast<double>(ior),
                                     static_cast<double>(glassIor_));
                    } else {
                        glassIor_ = ior;
                    }
                }
                // A MESH NOTHING CARRIES STILL TAKES ITS PLACE IN THE RIG.
                //
                // A stage's skinned meshes are rarely all of them -- the
                // sparrow comes with a cylinder and a plane beside the bird
                // -- and the influences have to stay one to one with the
                // gaussians or the cloud and its rig disagree about who is
                // who. Those gaussians get four joints of no weight, which
                // is what the skinner reads as "leave this one where the
                // bind pose put it".
                // (`keep` wrote them: the mesh's own, or four of no weight.)
                carried = carried || (out->carried && out->written > 0);
                if (out->wanted <= out->written || out->done <= first || out->done >= triangles_[k]) {
                    break;   // everything from here fit, or nothing more can
                }
                first = static_cast<uint32_t>(out->done);
            }
            wanted += meshWanted;
            // The cell this piece walked, as `mesh2splat_cells` worked it
            // out: the box it was measured over (or the camera), its longest
            // side over the resolution, held to the bounds, and coarsened to
            // fit its share. Said here so a log reads what a part got.
            const double cell = static_cast<double>(cellValues_[3 + k]);
            const double factor = static_cast<double>(cellValues_[3 + pieces + k]);
            cli::out("mesh2splat: %s -> %llu splats of %llu wanted (%u triangles%s, cell %.4g%s%s)%s\n",
                        piece.path.c_str(), static_cast<unsigned long long>(meshWritten),
                        static_cast<unsigned long long>(meshWanted), triangles_[k],
                        slices > 1 ? (", " + std::to_string(slices) + " slices").c_str() : "", cell,
                        refinedSaying(k).c_str(),
                        factor > 1.0 ? (", " + std::to_string(factor).substr(0, 4) + "x coarser for the budget").c_str()
                                     : "",
                        carried ? (", carried by " + owner.skinning.skeleton).c_str() : "");
        }
        if (written == 0) {
            return Error(ErrorCode::InvalidArgument, "the conversion produced no splats");
        }
        if (wanted > written) {
            cli::err(
                         "mesh2splat: warning: the budget is exhausted: %llu splats did not fit --max-splats %llu; "
                         "raise --max-splats, lower --resolution, or with --density per-mesh raise --cell-min\n",
                         static_cast<unsigned long long>(wanted - written),
                         static_cast<unsigned long long>(options_->maxSplats));
        }
        if (unconverted > 0) {
            cli::err("mesh2splat: warning: the budget ran out before %zu mesh(es), which are not in "
                                 "the cloud\n",
                         unconverted);
        }
        if (beyond > 0) {
            // A triangle walks at most --max-cells cells; the rest of a large
            // one is left bare, which reads as a hole in the cloud.
            cli::err(
                         "mesh2splat: warning: %llu cells lay past --max-cells %u on their triangles and were "
                         "not sampled; raise --max-cells or lower --resolution\n",
                         static_cast<unsigned long long>(beyond), options_->maxCells);
        }
        if (reruns > 0) {
            cli::out("mesh2splat: %u mesh run(s) wanted more than the first guess and ran again\n", reruns);
        }
        if (degenerate > 0) {
            cli::out("mesh2splat: %llu triangles had no frame to stand a gaussian on\n",
                        static_cast<unsigned long long>(degenerate));
        }
        if (capped > 0) {
            cli::out("mesh2splat: %llu cells of relief wanted more than %u gaussians along an axis and "
                        "were left thinner (--displace-refine)\n",
                        static_cast<unsigned long long>(capped), options_->displaceRefine);
        }
        // THE ORDER OF THE SURFACE: every buffer a gaussian long laid out by
        // where on its source each gaussian stands (mesh2splat_order).
        ATHENEA_TRY(orderBySource(static_cast<uint32_t>(written)));
        raw.count = static_cast<uint32_t>(written);
        raw.records = records_;
        count_ = raw.count;
        return raw;
    }

private:
    static constexpr uint32_t kChunkEntries = 1024;
    static constexpr uint32_t kNoPrimvar = 0xFFFFFFFF;

    /// Floats a record: the canonical fourteen, the three the material
    /// reflects with, the shading normal, the emission, and the harmonics
    /// where a bake writes them.
    [[nodiscard]] uint32_t recordFloats() const {
        return 23 + (options_->bake ? kRestPerDegree[std::min(options_->bakeDegree, 3u)] : 0) * 3 +
               (layered_ ? 13u : 0u);
    }

    struct OneMesh {
        uint64_t           written = 0;
        uint64_t           wanted = 0;
        uint64_t           degenerate = 0;
        /// Cells the relief would have split finer than `--displace-refine`.
        uint64_t           capped = 0;
        /// Cells past `--max-cells` on their triangle, left unwalked (the
        /// effect's fourth counter).
        uint64_t           beyond = 0;
        /// The first triangle the budget cut into; the triangle count when
        /// everything fit. Where the next slice starts.
        uint64_t           done = 0;
        /// What the effect wrote, as it wrote it: `recordEntries` float4
        /// entries a gaussian, the record's own `ownEntries` and, where the
        /// material displaces, three more (`mesh2splat_gather` reads them).
        image::ImagePtr    picture;
        uint32_t           recordEntries = 0;
        uint32_t           ownEntries = 0;
        bool               displaced = false;
        /// The gaussians carry the joints that move them: (joint, weight)
        /// four times a gaussian, beside the record rather than in it --
        /// `io::SplatEncoding` has no field for a skeleton.
        bool               carried = false;
        /// What the surface asks of the density (`m2sMeasure`), where the
        /// run measured it: kMeasureWords counts.
        std::vector<float> measures;
    };

    [[nodiscard]] Result<OneMesh> runOne(aofx::Effect& effect, const usd::StageMesh& mesh, size_t at,
                                         uint64_t room, uint32_t firstTriangle = 0, bool measure = false) {
        const usd::StageMaterial& material = *pieces_[at].material;
        // A MAP THAT WILL NOT FIT IS A MAP THIS MATERIAL DOES NOT HAVE.
        //
        // The device pool is finite and a stage decides how many maps it
        // wants, so the two can disagree -- and when they do, the material's
        // own constants are a poorer answer than the map and a far better one
        // than no conversion at all. Said once a file, not once a mesh.
        const auto mapOrNone = [&](const std::string& first, const std::string& second, bool pack) {
            auto picture = mapPicture(first, second, pack);
            if (picture) {
                return *picture;
            }
            if (refused_.insert(first + "|" + second).second) {
                cli::err("mesh2splat: '%s' is left out: %s\n",
                             (first.empty() ? second : first).c_str(), picture.error().toString().c_str());
            }
            return image::ImagePtr{};
        };
        const image::ImagePtr albedoMap =
            options_->noTextures || material.albedo.empty() ? image::ImagePtr{}
                                                            : mapOrNone(material.albedo.file, {}, false);
        const image::ImagePtr normalMap =
            options_->noTextures || material.normal.empty() ? image::ImagePtr{}
                                                            : mapOrNone(material.normal.file, {}, false);
        const bool anyMr = !options_->noTextures &&
                           (!material.metallicMap.empty() || !material.roughnessMap.empty());
        const image::ImagePtr mrMap =
            anyMr ? mapOrNone(material.metallicMap.file, material.roughnessMap.file, true)
                  : image::ImagePtr{};
        // THE CUT-OUT. A map on `opacity` is not a transmission: below the
        // cut the surface is not there at all. Loaded raw -- a mask is not
        // colour and must not be taken through sRGB.
        const image::ImagePtr cutMap =
            options_->noTextures || material.opacityMap.empty()
                ? image::ImagePtr{}
                : mapOrNone(material.opacityMap.file, {}, false);
        // What it gives off, where that is a map.
        const image::ImagePtr emissionMap =
            options_->noTextures || !emits_ || material.emissionMap.empty()
                ? image::ImagePtr{}
                : mapOrNone(material.emissionMap.file, {}, false);
        const image::ImagePtr* albedo = &albedoMap;
        const image::ImagePtr* normal = &normalMap;
        const image::ImagePtr* mr = &mrMap;

        // The records the effect writes go into a picture of their own, four
        // entries a splat: position and opacity, the three sizes, the rotation,
        // the colour.
        // Four entries a record, six with the PBR channels, nine when the
        // gaussian carries the joints that move it and how their weights
        // change across it.
        const bool carried = mesh.skinning.bound && skins_[at];
        const uint32_t kRecordEntries = carried ? 9U : 6U;
        const uint64_t budget = std::min<uint64_t>(room, 1ull << 23);
        // DISPLACED: three entries more a record -- the point of the flat
        // surface and its height, that surface's normal, the relief's.
        const bool displaced = !options_->noDisplacement && material.displaces();
        const image::ImagePtr heightMap =
            displaced && !options_->noTextures && !material.displacementMap.empty()
                ? mapOrNone(material.displacementMap.file, {}, false)
                : image::ImagePtr{};
        const uint32_t ownEntries = kRecordEntries;
        // AND ONE FOR WHAT IT GIVES OFF, the last, where the stage emits.
        // AND FOUR FOR WHAT THE MATERIAL LAYERS OVER ITS BASE, after it.
        // AND ONE FOR WHERE ON THE MESH IT STANDS, the very last (`sourceOrder`).
        const uint32_t recordEntries = kRecordEntries + (displaced ? 3U : 0U) + (emits_ ? 1U : 0U) +
                                       (layered_ ? 4U : 0U) + (curved_ ? 1U : 0U) + 1U;
        const image::PixelRect bounds = pictureFor(budget * recordEntries);

        // The box the density is measured over: the model's, or this mesh's
        // own. An attachment replaces by id, so a mesh converted in slices
        // sees its box on every run.
        if (perMesh_ && at < meshBounds_.size()) {
            const std::array<float, 6>& own = meshBounds_[pieces_[at].mesh];
            streams_[at]->attach("bounds", {own[0], own[1], own[2], own[3], own[4], own[5]});
        } else {
            streams_[at]->attach("bounds", {boundsMin_[0], boundsMin_[1], boundsMin_[2], boundsMax_[0],
                                            boundsMax_[1], boundsMax_[2]});
        }
        aofx_host::EffectJob job;
        job.bounds = bounds;
        job.instance = "athenea/mesh2splat/" + std::to_string(at);
        job.inputs.push_back({"Mesh", streams_[at]});
        if (*albedo) job.inputs.push_back({"Albedo", *albedo});
        if (*normal) job.inputs.push_back({"Normal", *normal});
        if (*mr) job.inputs.push_back({"MetallicRoughness", *mr});
        if (cutMap) job.inputs.push_back({"Opacity", cutMap});
        if (carried) job.inputs.push_back({"Influences", skins_[at]});
        if (uv2s_[at]) job.inputs.push_back({"Texcoord2", uv2s_[at]});
        auto edgePicture = edgeClip(at);
        if (!edgePicture) return std::move(edgePicture).error();
        if (*edgePicture) job.inputs.push_back({"Edges", *edgePicture});
        if (heightMap) job.inputs.push_back({"Displacement", heightMap});
        if (emissionMap) job.inputs.push_back({"Emission", emissionMap});
        // The maps on the layers, Layer0..2, each for the input it stands for.
        std::array<image::ImagePtr, 3> layerPictures{};
        if (layered_ && !options_->noTextures) {
            for (size_t k = 0; k < material.layerMaps.size() && k < 3; ++k) {
                layerPictures[k] = mapOrNone(material.layerMaps[k].texture.file, {}, false);
                if (layerPictures[k]) {
                    job.inputs.push_back({"Layer" + std::to_string(k), layerPictures[k]});
                }
            }
        }

        const auto number = [&job](const char* name, double value) {
            job.params.push_back(aofx::ParamValue{name, {value}, {}});
        };
        number("triangles", static_cast<double>(triangles_[at]));
        // The piece's own: its share of the budget may coarsen it, and a
        // camera may decide its cell (`mesh2splat_cells`).
        number("resolution", static_cast<double>(cellValues_[3 + 2 * pieces_.size() + at]));
        number("maxSplats", static_cast<double>(budget));
        number("firstTriangle", static_cast<double>(firstTriangle));
        number("flatness", options_->flatness);
        // EVERY OPACITY HERE IS COVERAGE: how much of what stands behind the
        // surface it covers. The effect multiplies them -- `--opacity`, the
        // material's constant, the map's value, what a glass keeps -- and
        // only then gives each gaussian what one of the several over a point
        // needs for that (`m2sCoverageAlpha`).
        // Written straight into each gaussian, a mask of 0.5 covered 96% and
        // a glass kept at 0.6 covered 98%.
        number("coverage", 1.0);
        number("opacity", options_->opacity);
        number("materialOpacity", static_cast<double>(material.opacity));
        // A THIN WALL IS ITS OWN TRANSPARENCY: it covers what the sheet
        // reflects head on at its index, which the effect works out
        // (`m2sGlassCovers`). A SOLID's near face covers fully where the
        // stage is lit by domes alone: a TX transfer's lens answers what is
        // behind it from them, and at 0.6 the light let past the near face
        // met the far face's gaussians, which face away and send nothing --
        // a clear ball read 23 % dark against the path traced one, at any
        // resolution (research, proto/pawn). Under a lamp the lens does not
        // see the lamp's light, and at 1 a glass ball lost the lit ground it
        // shows (0.217 against 0.092 at 0.6): there it stays 0.6.
        // `--glass-opacity` overrides both.
        number("glassOpacity", options_->minOpacity >= 0.0 ? options_->minOpacity : (stageHasLamps() ? 0.6 : 1.0));
        number("thinWall", thinGlassOf(at) ? 1.0 : 0.0);
        number("ior", static_cast<double>(material.ior));
        number("maxCells", static_cast<double>(options_->maxCells));
        number("cellMin", static_cast<double>(cellValues_[3 + 3 * pieces_.size() + at]));
        number("cellMax", static_cast<double>(cellValues_[3 + 4 * pieces_.size() + at]));
        number("cellByLongest", perMesh_ || camera_ ? 1.0 : 0.0);
        number("useNormalMap", options_->normalMapTurns ? 1.0 : 0.0);
        number("normalSpread", options_->specularFilter >= 0.0 ? options_->specularFilter
                                                               : (options_->transfer ? 1.0 : 0.0));
        number("simplify", options_->simplify);
        number("edgeReach", options_->edgeReach);
        number("floorKeep", at < floorKeep_.size() ? static_cast<double>(floorKeep_[at]) : 1.0);
        if (mesh.fibres) {
            number("fibre", 1.0);
            number("fibrePerSegment", static_cast<double>(options_->fibrePerSegment));
            number("fibreAxial", options_->fibreAxial >= 0.0 ? options_->fibreAxial
                                 : options_->fibrePerSegment > 1 ? 0.75 : 0.5);
            number("fibreOpacity", options_->fibreOpacity);
            number("fibreScale", static_cast<double>(mesh.displacementUnit));
        }
        number("simplifyLevels", static_cast<double>(options_->simplifyLevels));
        if (cutMap) {
            const char channel = material.opacityMap.channel;
            const double which = channel == 'r'   ? 1.0
                                 : channel == 'g' ? 2.0
                                 : channel == 'b' ? 3.0
                                                  : 4.0;
            number("opacityChannel", which);
            // A threshold the material names is its own cut, and what it
            // keeps is whole; without one the map is coverage, cut where it
            // is too faint to be worth a gaussian.
            const bool threshold = material.opacityThreshold > 0.0F;
            number("opacityCut", threshold ? static_cast<double>(material.opacityThreshold) : options_->opacityCut);
            number("opacityBinary", threshold ? 1.0 : 0.0);
        }
        // Six entries a splat: the four a gaussian is, and the two that say
        // what it reflects with.
        number("writePbr", 1.0);
        number("writeInfluences", carried ? 1.0 : 0.0);
        if (displaced) {
            // The height in the world's units: authored in the mesh's own.
            const char channel = material.displacementMap.channel;
            number("displace", 1.0);
            number("displaceChannel", channel == 'g' ? 2.0 : channel == 'b' ? 3.0 : channel == 'a' ? 4.0 : 1.0);
            number("displaceScale", static_cast<double>(material.displacementScale) * mesh.displacementUnit);
            number("displaceBias", static_cast<double>(material.displacementBias) * mesh.displacementUnit);
            number("displaceRefine", static_cast<double>(options_->displaceRefine));
        }
        if (uv2s_[at]) {
            // Which maps the material reads by the second set of coordinates.
            const auto bySecond = [&mesh](const usd::StageTexture& texture) {
                return !texture.empty() && texture.uvSet == mesh.uv2 ? 1.0 : 0.0;
            };
            number("albedoUv2", bySecond(material.albedo));
            number("normalUv2", bySecond(material.normal));
            number("mrUv2", bySecond(material.metallicMap.empty() ? material.roughnessMap : material.metallicMap));
            number("opacityUv2", bySecond(material.opacityMap));
            number("displaceUv2", bySecond(material.displacementMap));
            number("emissionUv2", bySecond(material.emissionMap));
        }
        number("transmission", static_cast<double>(material.transmission));
        number("metallic", static_cast<double>(material.metallic));
        number("roughness", static_cast<double>(material.roughness));
        job.params.push_back(aofx::ParamValue{"sigma", {options_->sigma, options_->sigma}, {}});
        const auto colour = [&job](const char* name, const std::array<float, 3>& rgb) {
            job.params.push_back(aofx::ParamValue{name,
                                                 {static_cast<double>(rgb[0]), static_cast<double>(rgb[1]),
                                                  static_cast<double>(rgb[2])},
                                                 {}});
        };
        colour("materialColour", material.baseColour);
        colour("transmissionColour", material.transmissionColour);
        // OpenPBR's and standard_surface's transmission is tinted by its own
        // colour alone: their base colour times it made the lobes test's
        // glass 0.787 x 0.8871 a crossing where the mesh's is 0.8871, and the
        // relit ball 10% under the mesh path traced.
        number("transmissionTintsBase", material.ownTransmissionColour ? 0.0 : 1.0);
        if (emits_) {
            number("writeEmission", 1.0);
            colour("emissionColour", material.emission);
            const char channel = material.emissionMap.channel;
            number("emissionChannel", channel == 'r'   ? 1.0
                                      : channel == 'g' ? 2.0
                                      : channel == 'b' ? 3.0
                                      : channel == 'a' ? 4.0
                                                       : 0.0);
        }

        number("writeCurvature", curved_ ? 1.0 : 0.0);
        number("writeSource", 1.0);
        number("measure", measure ? 1.0 : 0.0);
        number("detailFloor", kDetailFloor);
        if (layered_) {
            // Every piece writes them once one does, so the records stay one
            // layout; a material that names none writes the plain ones.
            number("writeLobes", 1.0);
            number("specularWeight", static_cast<double>(material.specularWeight));
            colour("specularColour", material.specularColour);
            number("specularIor", static_cast<double>(material.ior));
            number("coatWeight", static_cast<double>(material.coatWeight));
            number("coatRoughness", static_cast<double>(material.coatRoughness));
            number("coatIor", static_cast<double>(material.coatIor));
            colour("sheenColour", material.sheenColour);
            number("sheenRoughness", static_cast<double>(material.sheenRoughness));
            number("coatDarkening", static_cast<double>(material.coatDarkening));
            number("sheenWeight", static_cast<double>(material.sheenWeight));
            const float weight = material.sheenWeight;
            colour("sheenColourAlone",
                   weight > 0.0F ? std::array<float, 3>{material.sheenColour[0] / weight,
                                                        material.sheenColour[1] / weight,
                                                        material.sheenColour[2] / weight}
                                 : std::array<float, 3>{1.0F, 1.0F, 1.0F});
            for (size_t k = 0; k < material.layerMaps.size() && k < 3; ++k) {
                if (!layerPictures[k]) {
                    continue;
                }
                const usd::StageMaterial::LayerMap& map = material.layerMaps[k];
                const std::string n = std::to_string(k);
                const char channel = map.texture.channel;
                number(("layer" + n + "Target").c_str(), static_cast<double>(static_cast<uint32_t>(map.target)));
                number(("layer" + n + "Channel").c_str(), channel == 'r'   ? 1.0
                                                          : channel == 'g' ? 2.0
                                                          : channel == 'b' ? 3.0
                                                          : channel == 'a' ? 4.0
                                                                           : 0.0);
                number(("layer" + n + "Uv2").c_str(),
                       uv2s_[at] && !map.texture.empty() && map.texture.uvSet == mesh.uv2 ? 1.0 : 0.0);
            }
        }

        auto rendered = aofx_host::renderEffect(*context_, effect, job);
        if (!rendered) return std::move(rendered).error();
        const image::Image& out = **rendered;
        const std::vector<float>* counted = out.attached("splats");
        if (counted == nullptr || counted->size() < 4) {
            return Error(ErrorCode::DeviceFailure, "the effect did not say how many splats it wrote");
        }
        OneMesh answer;
        answer.written = static_cast<uint64_t>(std::max((*counted)[0], 0.0F));
        answer.wanted = static_cast<uint64_t>(std::max((*counted)[1], 0.0F));
        answer.degenerate = static_cast<uint64_t>(std::max((*counted)[2], 0.0F));
        answer.beyond = static_cast<uint64_t>(std::max((*counted)[3], 0.0F));
        answer.done = counted->size() >= 6 ? static_cast<uint64_t>(std::max((*counted)[5], 0.0F))
                                           : uint64_t{triangles_[at]};
        answer.written = std::min(answer.written, budget);
        answer.capped = counted->size() >= 7 ? static_cast<uint64_t>(std::max((*counted)[6], 0.0F)) : 0;
        if (measure) {
            if (const std::vector<float>* measured = out.attached("measures"); measured != nullptr) {
                answer.measures = *measured;
            }
        }

        answer.picture = *rendered;
        answer.recordEntries = recordEntries;
        answer.ownEntries = ownEntries;
        answer.displaced = displaced;
        answer.carried = carried;
        return answer;
    }

    /// Room on the device for `splats` gaussians, what is there kept. The
    /// buffers grow by doubling, so a conversion of many runs copies each
    /// record a few times at most, on the device.
    [[nodiscard]] Result<void> reserve(uint64_t splats) {
        if (splats <= capacity_) {
            return ok();
        }
        gpu::Device& device = library_->device();
        const uint64_t room = std::max<uint64_t>({splats, capacity_ * 2, uint64_t{1} << 16});
        const uint32_t perRecord = recordFloats();
        const auto grown = [&](gpu::Buffer& held, uint64_t perSplat, uint32_t element,
                               const char* label) -> Result<void> {
            gpu::BufferDesc desc;
            desc.bytes = room * perSplat;
            desc.elementBytes = element;
            desc.label = label;
            auto made = gpu::Buffer::create(device, desc);
            if (!made) return std::move(made).error();
            if (held.valid() && used_ > 0) {
                gpu::CommandBatch batch(device);
                batch.encoder()->copyBuffer(made->rhi(), 0, held.rhi(), 0, used_ * perSplat);
                batch.markDirty();
                ATHENEA_TRY(batch.submit(true));
            }
            held = std::move(*made);
            return ok();
        };
        ATHENEA_TRY(grown(records_, uint64_t{perRecord} * 4, 4, "mesh2splat.records"));
        ATHENEA_TRY(grown(rays_, 48, 16, "mesh2splat.rays"));
        ATHENEA_TRY(grown(samplings_, 16, 16, "mesh2splat.samplings"));
        if (curved_) {
            ATHENEA_TRY(grown(curvatures_, 12, 4, "mesh2splat.curvatures"));
        }
        ATHENEA_TRY(grown(sources_, 16, 16, "mesh2splat.sources"));
        ATHENEA_TRY(grown(sourceUv_, 8, 8, "mesh2splat.sourceUv"));
        if (options_->skinned) {
            ATHENEA_TRY(grown(influences_, 32, 16, "mesh2splat.influences"));
            ATHENEA_TRY(grown(gradients_, 12, 4, "mesh2splat.weightGradients"));
        }
        capacity_ = room;
        return ok();
    }

    /// One run's gaussians into the cloud's buffers, from `destFirst` on: the
    /// records, where each one's bake starts, and the joints that carry it.
    [[nodiscard]] Result<void> keep(const OneMesh& run, uint64_t destFirst, const usd::StageMaterial& material,
                                    const Piece& piece, const usd::StageMesh& mesh) {
        if (run.written == 0) {
            return ok();
        }
        ATHENEA_TRY(reserve(destFirst + run.written));
        auto view = viewOf(*context_, run.picture, "mesh2splat.records");
        if (!view) return std::move(view).error();
        const bool carried = run.carried && options_->skinned;
        gpu::CommandBatch batch(library_->device());
        const auto bind = [&](rhi::ShaderCursor cursor) {
            cursor["picture"].setBinding(view->rhi());
            cursor["records"].setBinding(records_.rhi());
            cursor["rays"].setBinding(rays_.rhi());
            // Bound whether or not there is a skeleton: a kernel's buffers
            // are all bound, and `carried` is what stops it being written.
            cursor["influences"].setBinding(influences_.valid() ? influences_.rhi() : rays_.rhi());
            cursor["gradients"].setBinding(gradients_.valid() ? gradients_.rhi() : rays_.rhi());
            cursor["gather"]["count"].setData(static_cast<uint32_t>(run.written));
            cursor["gather"]["destFirst"].setData(static_cast<uint32_t>(destFirst));
            cursor["gather"]["recordEntries"].setData(run.recordEntries);
            cursor["gather"]["ownEntries"].setData(run.ownEntries);
            cursor["gather"]["width"].setData(static_cast<uint32_t>(run.picture->bounds().width()));
            cursor["gather"]["stride"].setData(static_cast<uint32_t>(run.picture->stride()));
            cursor["gather"]["perRecord"].setData(recordFloats());
            cursor["gather"]["displaced"].setData(run.displaced ? 1u : 0u);
            cursor["gather"]["carried"].setData(carried ? 1u : 0u);
            cursor["gather"]["overArea"].setData(options_->simplify > 0.0 ? 1u : 0u);
            cursor["gather"]["emits"].setData(emits_ ? 1u : 0u);
            cursor["gather"]["lobes"].setData(layered_ ? 1u : 0u);
            cursor["gather"]["curved"].setData(curved_ ? 1u : 0u);
            cursor["curvatures"].setBinding(curved_ ? curvatures_.rhi() : records_.rhi());
            cursor["samplings"].setBinding(samplings_.rhi());
            // What a TX bake reads back of this run's material, and what the
            // effect was handed for it: only a transfer reads it.
            cursor["gather"]["sampled"].setData(options_->transfer ? material.sampled : 0u);
            cursor["gather"]["baseWeight"].setData(material.baseWeight);
            cursor["gather"]["roughness"].setData(material.roughness);
            cursor["gather"]["coatRoughness"].setData(material.coatRoughness);
            // Where on its source each gaussian stands: the mesh's rank, the
            // subset's triangles in the mesh's numbering, and whether it has st.
            cursor["gather"]["sourced"].setData(1u);
            cursor["gather"]["meshRank"].setData(piece.mesh < meshRank_.size() ? meshRank_[piece.mesh] : 0u);
            cursor["gather"]["listed"].setData(piece.list.valid() ? 1u : 0u);
            cursor["gather"]["hasUv"].setData(mesh.mesh.primvar("st") != nullptr ? 1u : 0u);
            cursor["pieceTriangles"].setBinding(piece.list.valid() ? piece.list.rhi() : samplings_.rhi());
            cursor["sources"].setBinding(sources_.rhi());
            cursor["sourceUv"].setBinding(sourceUv_.rhi());
            cursor["gather"]["fibreBake"].setData(options_->fibrePlainBake ? 0u : 1u);
        };
        const uint32_t threads = static_cast<uint32_t>(run.written);
        gather_.dispatch(batch, {threads, 1, 1}, bind);
        // A MESH NOTHING CARRIES STILL TAKES ITS PLACE IN THE RIG. A stage's
        // skinned meshes are rarely all of them -- the sparrow comes with a
        // cylinder and a plane beside the bird -- and the influences have to
        // stay one to one with the gaussians or the cloud and its rig
        // disagree about who is who: four joints of no weight, which the
        // skinner reads as "leave this one where the bind pose put it".
        if (options_->skinned && !carried) {
            noInfluence_.dispatch(batch, {threads, 1, 1}, bind);
        }
        ATHENEA_TRY(batch.submit(true));
        used_ = std::max<uint64_t>(used_, destFirst + run.written);
        return ok();
    }

    /// THE CLOUD IN THE ORDER OF ITS SURFACE (common/source_order.slang):
    /// each gaussian keyed by its mesh's rank and its st on a Hilbert curve
    /// (or, without st, its triangle and the Morton index of its cell), the
    /// keys sorted stably on the device, and every buffer a gaussian long --
    /// the records, the rays, the joints, the samplings, the source
    /// coordinates, and the per-gaussian lists the host keeps -- laid out in
    /// that order. Index i is then the same point of the surface in every
    /// run, and a coarser conversion's order is the finer's restricted to it.
    [[nodiscard]] Result<void> orderBySource(uint32_t n) {
        if (n == 0) {
            return ok();
        }
        gpu::Device& device = library_->device();
        const auto words = [&](uint64_t count, const char* label, const void* data = nullptr) {
            gpu::BufferDesc desc;
            desc.bytes = std::max<uint64_t>(count, 1) * 4;
            desc.elementBytes = 4;
            desc.label = label;
            return gpu::Buffer::create(device, desc, data);
        };
        // The meshes' paths hashed, by rank: names, the host's.
        std::vector<uint32_t> hashes;
        for (const std::string& path : sourceMeshes_) {
            hashes.push_back(core::murmurHash3x86_32(path, 0));
            hashes.push_back(core::murmurHash3x86_32(path, 0x9747B28Cu));
        }
        auto meshHashes = words(hashes.size(), "mesh2splat.meshHashes", hashes.data());
        if (!meshHashes) return std::move(meshHashes).error();
        gpu::SortBuffers sorting;
        for (gpu::Buffer* b : {&sorting.keysLo, &sorting.keysHi, &sorting.values, &sorting.scratchKeysLo,
                               &sorting.scratchKeysHi, &sorting.scratchValues}) {
            auto made = words(n, "mesh2splat.order");
            if (!made) return std::move(made).error();
            *b = std::move(*made);
        }
        {
            gpu::BufferDesc desc;
            desc.bytes = uint64_t{n} * 8;
            desc.elementBytes = 8;
            desc.label = "mesh2splat.sourceIds";
            auto made = gpu::Buffer::create(device, desc);
            if (!made) return std::move(made).error();
            sourceIds_ = std::move(*made);
        }
        gpu::CommandBatch batch(device);
        sourceKey_.dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["records"].setBinding(records_.rhi());
            cursor["sources"].setBinding(sources_.rhi());
            cursor["sourceUv"].setBinding(sourceUv_.rhi());
            cursor["meshHashes"].setBinding(meshHashes->rhi());
            cursor["keysLo"].setBinding(sorting.keysLo.rhi());
            cursor["keysHi"].setBinding(sorting.keysHi.rhi());
            cursor["values"].setBinding(sorting.values.rhi());
            cursor["ids"].setBinding(sourceIds_.rhi());
            cursor["order"]["count"].setData(n);
            cursor["order"]["perRecord"].setData(recordFloats());
        });
        ATHENEA_TRY(sort_.sort(batch, sorting, n, 64));
        ATHENEA_TRY(batch.submit(true));
        // Each buffer through a scratch of its size and back.
        const auto permuted = [&](gpu::Buffer& held, uint32_t perGaussian) -> Result<void> {
            auto scratch = words(uint64_t{n} * perGaussian, "mesh2splat.permute");
            if (!scratch) return std::move(scratch).error();
            gpu::CommandBatch pass(device);
            permute_.dispatch(pass, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["from"].setBinding(held.rhi());
                cursor["to"].setBinding(scratch->rhi());
                cursor["sorted"].setBinding(sorting.values.rhi());
                cursor["order"]["count"].setData(n);
                cursor["order"]["words"].setData(perGaussian);
            });
            pass.encoder()->copyBuffer(held.rhi(), 0, scratch->rhi(), 0, uint64_t{n} * perGaussian * 4);
            pass.markDirty();
            return pass.submit(true);
        };
        ATHENEA_TRY(permuted(records_, recordFloats()));
        ATHENEA_TRY(permuted(rays_, 12));
        ATHENEA_TRY(permuted(samplings_, 4));
        ATHENEA_TRY(permuted(sources_, 4));
        ATHENEA_TRY(permuted(sourceUv_, 2));
        ATHENEA_TRY(permuted(sourceIds_, 2));
        if (curved_ && curvatures_.valid()) {
            ATHENEA_TRY(permuted(curvatures_, 3));
        }
        if (influences_.valid()) {
            ATHENEA_TRY(permuted(influences_, 8));
            ATHENEA_TRY(permuted(gradients_, 3));
        }
        // The lists the host keeps a gaussian long: through the device, as
        // words, and back.
        const auto listed = [&](auto& list) -> Result<void> {
            if (list.size() != n) {
                return Error::make(ErrorCode::InternalError, "mesh2splat: a list of {} for {} gaussians", list.size(), n);
            }
            auto held = words(n, "mesh2splat.list", list.data());
            if (!held) return std::move(held).error();
            ATHENEA_TRY(permuted(*held, 1));
            return held->read(device, 0, uint64_t{n} * 4, list.data());
        };
        ATHENEA_TRY(listed(cryptoIds_));
        ATHENEA_TRY(listed(thinWalled_));
        ATHENEA_TRY(listed(closedOf_));
        ATHENEA_TRY(listed(schlickMetal_));
        ATHENEA_TRY(listed(materialRoughness_));
        ATHENEA_TRY(listed(sssPartOf_));
        return ok();
    }

    /// THE RAYS' OFFSET, ON THE DEVICE: the cloud's box folded from its
    /// records (a low and a high corner a chunk, then the lot), and a
    /// ten-thousandth of its diagonal written into every ray
    /// (`athenea/usd/mesh2splat_span` says why that and not the scene's unit).
    [[nodiscard]] Result<void> spanRays() {
        if (count_ == 0) {
            return Error(ErrorCode::InternalError, "bake: no gaussians to start rays from");
        }
        gpu::Device& device = library_->device();
        const uint32_t chunks = (count_ + kChunkEntries - 1) / kChunkEntries;
        gpu::BufferDesc desc;
        desc.bytes = uint64_t{chunks} * 2 * 16;
        desc.elementBytes = 16;
        desc.label = "mesh2splat.recordExtents";
        auto extents = gpu::Buffer::create(device, desc);
        if (!extents) return std::move(extents).error();
        desc.bytes = 2 * 16;
        desc.label = "mesh2splat.cloudBox";
        auto box = gpu::Buffer::create(device, desc);
        if (!box) return std::move(box).error();
        const auto bind = [&](rhi::ShaderCursor cursor) {
            cursor["records"].setBinding(records_.rhi());
            cursor["extents"].setBinding(extents->rhi());
            cursor["box"].setBinding(box->rhi());
            cursor["rays"].setBinding(rays_.rhi());
            cursor["span"]["count"].setData(count_);
            cursor["span"]["perRecord"].setData(recordFloats());
            cursor["span"]["chunkSize"].setData(kChunkEntries);
            cursor["span"]["chunkCount"].setData(chunks);
        };
        gpu::CommandBatch batch(device);
        recordChunks_.dispatch(batch, {chunks, 1, 1}, bind);
        reduce_.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["extents"].setBinding(extents->rhi());
            cursor["result"].setBinding(box->rhi());
            cursor["params"]["count"].setData(count_);
            cursor["params"]["chunkSize"].setData(kChunkEntries);
            cursor["params"]["chunkCount"].setData(chunks);
        });
        raySpan_.dispatch(batch, {count_, 1, 1}, bind);
        return batch.submit(true);
    }

    /// One counter, cleared.
    [[nodiscard]] Result<gpu::Buffer> counter() {
        const uint32_t zero[4] = {0, 0, 0, 0};
        gpu::BufferDesc desc;
        desc.bytes = sizeof(zero);
        desc.elementBytes = 4;
        desc.label = "mesh2splat.counter";
        return gpu::Buffer::create(library_->device(), desc, zero);
    }

public:
    /// The path tracer's answer at every gaussian, written into its colour
    /// (below, beside the free functions it replaced).
    [[nodiscard]] Result<void> bake(const std::string& stage, double time, const usd::BakeOptions& bake,
                                    bool defaultLights, aofx::Effect* filter);
    /// THE SPLAT BAKE FILTER over the indirect half (plugins/splatbakefilter):
    /// the half packed into the two pictures the effect reads, and its answer
    /// unpacked back over it (`athenea/usd/bake_filter_io`).
    [[nodiscard]] Result<void> filterIndirect(aofx::Effect& filter, usd::BakeSplit& split);
    /// THE SAME FILTER OVER A TX TRANSFER'S BOUNCED HALVES: the indirect
    /// half's rgb and the reflected field, in the answer the bake laid out
    /// (`athenea/usd/transfer_filter_io`).
    /// `base` and `count`: the gaussians the answer holds, a slice of the
    /// cloud's (Converter::transfer bakes a large one in slices).
    [[nodiscard]] Result<void> filterTransfer(aofx::Effect& filter, gpu::Buffer& answer, uint32_t coefficients,
                                              uint32_t entries, uint32_t fieldFirst, uint32_t base,
                                              uint32_t count);
    [[nodiscard]] Result<void> filterTransferPart(aofx::Effect& filter, gpu::Buffer& answer, uint32_t coefficients,
                                                  uint32_t entries, uint32_t fieldFirst, uint32_t part,
                                                  uint32_t first, uint32_t chunk, uint32_t base, uint32_t count);
    /// THE EMISSION GROUPS' INDIRECT LIGHT AT EVERY GAUSSIAN, all groups in
    /// one bake (StageRenderer::bakeGroupsOnDevice): `out` a layer a group, in
    /// the order named, three floats a gaussian.
    [[nodiscard]] Result<void> bakeGroups(const std::string& stage, double time,
                                          const std::vector<std::string>& groups, uint32_t samples,
                                          uint32_t bounces, std::vector<std::vector<float>>& out);
    /// How much of an environment reaches each gaussian, instead of the light.
    /// With `zonal`, the cloud is posed where its skeleton stands at `time`
    /// before the bake traces it, and what the file keeps is `zonalOut` --
    /// ten floats a gaussian -- and the bits in each gaussian's frame, in
    /// place of `direct` and `bounced`.
    [[nodiscard]] Result<void> subsurfaceTransfer(usd::TransferArrays& out, uint32_t coefficients);
    [[nodiscard]] Result<void> transfer(const std::string& stage, double time, uint32_t samples,
                                        uint32_t bounces, bool indirect, uint32_t cells, uint32_t degree,
                                        aofx::Effect* filter, const ZonalTransfer* zonal,
                                        usd::TransferArrays& out);
private:
    /// The frame each gaussian has at the bake, a record each (its `shape`'s
    /// four words; word 0 the rotation): the rest one, or for a cloud a
    /// skeleton carries the posed one -- and then the bake's rays are moved
    /// with their gaussians onto the posed stage.
    [[nodiscard]] Result<gpu::Buffer> framesForBake(const ZonalTransfer& zonal);
    /// The bake's nine harmonics and bits through the splat transfer zonal
    /// fit (plugins/splattransferzonal), and its answer back as the file's.
    [[nodiscard]] Result<void> fitZonal(const ZonalTransfer& zonal, const gpu::Buffer& frames,
                                        const gpu::Buffer& directs, const gpu::Buffer& bits,
                                        std::vector<float>& zonalOut, std::vector<int32_t>& shadowBits);

public:

private:
    /// Whether any material of the stage gives off light: the records then
    /// carry it (`io::SplatEncoding::emission`).
    bool                                     emits_ = false;
    /// Whether any material of the stage layers anything over its base
    /// (`usd::StageMaterial::layered`): the records then carry the thirteen
    /// floats of `io::SplatEncoding::lobes`, last.
    bool                                     layered_ = false;
    /// Whether the effect writes each gaussian's shape operator, gathered
    /// into `curvatures_` (three floats a gaussian).
    bool                                     curved_ = false;
    /// Whether the stage holds a light other than a dome (stageHasLamps),
    /// read once.
    std::optional<bool>                      lamps_;

    /// WHETHER ANY LIGHT ON THE STAGE IS NOT A DOME: a lamp or a sun, which a
    /// TX transfer's lens does not answer for (the glass coverage above).
    bool stageHasLamps() {
        if (!lamps_) {
            auto lights = usd::stageLights(options_->stage);
            lamps_ = lights && std::any_of(lights->begin(), lights->end(), [](const auto& l) { return !l.second; });
        }
        return *lamps_;
    }
    /// A material of the stage has a field the bake reads back (StageMaterial::sampled).
    bool                                     sampling_ = false;
    /// Four words a gaussian: what its material's bake reads back, and what
    /// the conversion was handed (mesh2splat_gather's `samplings`).
    gpu::Buffer                              samplings_;
    /// Two float4 a gaussian, where a part's subsurface is read back from
    /// its material (StageMaterial::kSampleSubsurface): the colour and the
    /// mean free path the bake found there (mesh2splat_bake's `sssSampled`),
    /// averaged over the part by subsurfaceTransfer. Empty otherwise.
    std::optional<gpu::Buffer>               sssSampled_;
    gpu::Buffer                              curvatures_;
    /// WHERE ON ITS SOURCE EACH GAUSSIAN STANDS (mesh2splat_gather): (mesh
    /// rank, triangle, cell i | j << 16, rank in its triangle), its st (NaN
    /// without), and its 64-bit id (mesh2splat_order).
    gpu::Buffer                              sources_;
    gpu::Buffer                              sourceUv_;
    gpu::Buffer                              sourceIds_;
    /// Each mesh's rank among the stage's by prim path, by its index; and the
    /// paths in rank order.
    std::vector<uint32_t>                    meshRank_;
    std::vector<std::string>                 sourceMeshes_;
    /// The Cryptomatte id of the prim each splat came from, in the same order,
    /// and what those ids are called.
    std::vector<uint32_t>                    cryptoIds_;
    /// 1 where the splat came from a thin-walled glass, in the same order.
    std::vector<int32_t>                     thinWalled_;
    std::vector<int32_t>                     closedOf_;   // a gaussian's: its mesh has no open edge
    std::vector<uint8_t>                     closed_;     // a piece's (markEdges)
    /// One a gaussian, 1 where its metal is a Schlick (StageMaterial::schlickMetal).
    std::vector<int32_t>                     schlickMetal_;
    /// One a gaussian, its material's own roughness (-1 under a map).
    std::vector<float>                       materialRoughness_;
    /// The index the cloud's transmitting gaussians bend by: the first glass
    /// met's. 0 while there is none.
    float                                    glassIor_ = 0.0F;
    std::map<std::string, uint32_t>          cryptoManifest_;
    std::set<std::string>                    refused_;   ///< maps the device would not hold
    /// THE CLOUD, ON THE DEVICE, every run's gaussians at their place:
    /// `recordFloats()` floats a record, three float4 a ray, two float4 of
    /// joints where a skeleton carries it.
    gpu::Buffer                              records_;
    gpu::Buffer                              rays_;
    gpu::Buffer                              influences_;
    /// How those joints' weights change across each gaussian: three words of
    /// two halves a gaussian (`jointWeightGradients`), beside the joints.
    gpu::Buffer                              gradients_;
    uint64_t                                 capacity_ = 0;   ///< gaussians the buffers hold
    uint64_t                                 used_ = 0;       ///< gaussians written into them
    uint32_t                                 count_ = 0;      ///< gaussians the conversion kept
    bool                                     displaced_ = false;   ///< a ray faces as its relief does

public:
    [[nodiscard]] bool coversNothing(const usd::StageMaterial& material) const noexcept {
        return material.opacity <= 0.0F || options_->opacity <= 0.0;
    }
    [[nodiscard]] bool displaces(const usd::StageMaterial& material) const noexcept {
        return !options_->noDisplacement && material.displaces();
    }
    [[nodiscard]] const std::vector<uint32_t>& cryptoIds() const noexcept { return cryptoIds_; }
    [[nodiscard]] double modelCell() const noexcept { return modelCell_; }
    [[nodiscard]] const std::vector<int32_t>& thinWalled() const noexcept { return thinWalled_; }
    [[nodiscard]] const std::vector<int32_t>& closed() const noexcept { return closedOf_; }
    [[nodiscard]] const std::vector<int32_t>& schlickMetal() const noexcept { return schlickMetal_; }
    [[nodiscard]] const std::vector<float>& materialRoughness() const noexcept { return materialRoughness_; }
    /// Each gaussian's shape operator (uu, uv, vv), read back for the file;
    /// empty where the conversion did not write it.
    [[nodiscard]] Result<std::vector<float>> curvature() {
        std::vector<float> out;
        if (!curved_ || !curvatures_.valid() || used_ == 0) {
            return out;
        }
        out.resize(size_t{used_} * 3);
        ATHENEA_TRY(curvatures_.read(library_->device(), 0, out.size() * sizeof(float), out.data()));
        return out;
    }
    [[nodiscard]] float glassIor() const noexcept { return glassIor_; }
    /// The source coordinates, read back for the file (usd::SplatSources).
    [[nodiscard]] Result<usd::SplatSources> sources() const {
        usd::SplatSources out;
        if (count_ == 0 || !sources_.valid()) {
            return out;
        }
        gpu::Device& device = library_->device();
        std::vector<uint32_t> four(size_t{count_} * 4);
        ATHENEA_TRY(sources_.read(device, 0, four.size() * 4, four.data()));
        out.uv.resize(size_t{count_} * 2);
        ATHENEA_TRY(sourceUv_.read(device, 0, out.uv.size() * 4, out.uv.data()));
        out.id.resize(size_t{count_} * 2);
        ATHENEA_TRY(sourceIds_.read(device, 0, out.id.size() * 4, out.id.data()));
        out.mesh.resize(count_);
        out.triangle.resize(count_);
        out.cell.resize(size_t{count_} * 2);
        for (uint32_t i = 0; i < count_; ++i) {
            // Unpacked, not computed: the words as the device wrote them.
            out.mesh[i] = static_cast<int32_t>(four[size_t{i} * 4]);
            out.triangle[i] = static_cast<int32_t>(four[size_t{i} * 4 + 1]);
            out.cell[size_t{i} * 2] = static_cast<int32_t>(static_cast<int16_t>(four[size_t{i} * 4 + 2] & 0xFFFFu));
            out.cell[size_t{i} * 2 + 1] = static_cast<int32_t>(static_cast<int16_t>(four[size_t{i} * 4 + 2] >> 16));
        }
        out.meshes = sourceMeshes_;
        return out;
    }
    [[nodiscard]] const std::map<std::string, uint32_t>& cryptoManifest() const noexcept {
        return cryptoManifest_;
    }
    /// (Cryptomatte id, subsurface weight) for each prim whose gaussians
    /// scatter inside: the mean of its gaussians' weights, which is its
    /// material's where one material covers it and the dominant one's share
    /// where its subsets mix. Bookkeeping over the per-gaussian lists.
    [[nodiscard]] std::vector<std::pair<uint32_t, float>> subsurfaceTable() const {
        std::map<uint32_t, std::pair<double, size_t>> sums;
        if (sssParts_.empty() || sssPartOf_.size() != cryptoIds_.size()) {
            return {};
        }
        for (size_t i = 0; i < cryptoIds_.size(); ++i) {
            auto& [sum, n] = sums[cryptoIds_[i]];
            const int32_t part = sssPartOf_[i];
            if (part >= 0) {
                const SssPart& p = sssParts_[size_t(part)];
                sum += double(p.weight >= 0.0F ? p.weight : p.material->subsurfaceWeight);
            }
            ++n;
        }
        std::vector<std::pair<uint32_t, float>> out;
        for (const auto& [id, s] : sums) {
            const float w = float(s.first / double(s.second));
            if (w > 0.0F) out.emplace_back(id, std::min(w, 1.0F));
        }
        return out;
    }
    /// (joint, weight) four times a gaussian, empty when nothing carries it:
    /// read back for the file, which wants them as an array.
    [[nodiscard]] Result<std::vector<float>> influences() const {
        if (!influences_.valid() || count_ == 0) {
            return std::vector<float>{};
        }
        std::vector<float> out(size_t{count_} * 8);
        ATHENEA_TRY(influences_.read(library_->device(), 0, out.size() * sizeof(float), out.data()));
        return out;
    }
    /// And how their weights change across each gaussian: three words of
    /// halves a gaussian, read back as the device packed them.
    [[nodiscard]] Result<std::vector<uint32_t>> weightGradients() const {
        if (!gradients_.valid() || count_ == 0) {
            return std::vector<uint32_t>{};
        }
        std::vector<uint32_t> out(size_t{count_} * 3);
        ATHENEA_TRY(gradients_.read(library_->device(), 0, out.size() * sizeof(uint32_t), out.data()));
        return out;
    }

private:
    gpu_host::Context*                       context_ = nullptr;
    gpu::ShaderLibrary*                      library_ = nullptr;
    const Options*                           options_ = nullptr;
    gpu::ComputeKernel                       pack_, chunks_, reduce_, reduceSlices_, rows_;
    gpu::ComputeKernel                       gather_, noInfluence_, recordChunks_, raySpan_, bakeInto_,
                                             transferInto_, subsetFlags_, subsetScatter_;
    gpu::ComputeKernel                       zonalPoseRays_, zonalPack_, zonalUnpack_;
    /// The subsurface solve's kernels (mesh2splat_sss) and, by material,
    /// the runs of gaussians whose material scatters inside.
    struct SssKernels {
        gpu::ComputeKernel zero, boxInit, box, frame, inject, seed, flood, rhs, sweep, residual, out, exit, balance,
            mediumSum, medium;
    } sss_;
    struct SssPart {
        const usd::StageMaterial* material = nullptr;
        /// The weight the solve took: the material's, or the part's mean the
        /// device read back (StageMaterial::kSampleSubsurfaceWeight); what the
        /// cloud's subsurface table says of the prims it covers.
        float weight = -1.0F;
    };
    std::vector<SssPart>                     sssParts_;
    std::vector<int32_t>                     sssPartOf_;   ///< a gaussian: its index in sssParts_, or -1
    gpu::ComputeKernel                       sourceKey_, permute_;
    gpu::PrefixSum                           prefix_;
    gpu::RadixSort                           sort_;
    gpu::ComputeKernel                       sheetEdges_, sheetRuns_, sheetSum_;
    gpu::ComputeKernel                       edgeKeys_, edgeRuns_, edgeWrite_, edgeCopy_;
    /// Each piece's hard edges, six entries a triangle (markEdges, edgeClip).
    std::vector<gpu::Buffer>                 edges_;
    /// A piece each: its glass is a sheet by its mesh (`classifySheets`).
    std::vector<bool>                        sheet_;
    std::vector<Piece>                       pieces_;
    gpu::ComputeKernel                       cells_;
    gpu::Buffer                              boxes_;        ///< the model's box, then each mesh's
    std::vector<float>                       measures_;     ///< kMeasureWords a piece (m2sMeasure)
    std::vector<uint32_t>                    wantedBy_;     ///< what each piece wants, counted
    std::vector<uint32_t>                    shareOf_;      ///< what the budget gives it
    std::vector<float>                       floorKeep_;    ///< the share of its sub-cell triangles kept
    std::vector<float>                       cellValues_;   ///< mesh2splat_cells' answer
    std::optional<usd::StageCamera>          camera_;
    uint32_t                                 cameraPixels_ = 1920;
    std::unique_ptr<material::TextureStore>  textures_;
    std::map<std::string, uint32_t>          ids_;
    std::map<MapKey, image::ImagePtr>        maps_;
    std::vector<image::ImagePtr>             streams_;
    std::vector<image::ImagePtr>             skins_;
    std::vector<image::ImagePtr>             uv2s_;
    std::vector<uint32_t>                    triangles_;
    uint32_t                                 sampler_ = 0;
    std::array<float, 3>                     boundsMin_{0.0F, 0.0F, 0.0F};
    std::array<float, 3>                     boundsMax_{1.0F, 1.0F, 1.0F};
    /// Each mesh's own world-space box (min xyz, max xyz), folded on the device.
    std::vector<std::array<float, 6>>        meshBounds_;
    bool                                     perMesh_ = false;
    double                                   cellMin_ = 0.0;   ///< the cell's bounds sent to the effect (0: none)
    double                                   cellMax_ = 0.0;
    double                                   modelCell_ = 0.0;   ///< the model's longest side over the resolution
};

/// The path tracer's answer at every gaussian, written into its colour.
///
/// One ray a gaussian: from a little way along its normal, back down onto the
/// surface it came from. What the tracer finds there is the same surface the
/// mesh had -- the same material, the same texture, the same normal map --
/// and what it answers is the radiance leaving it along that normal, with
/// this stage's lights, its shadows and its bounces in it. That is the
/// conversion this engine can make and a relighting approximation cannot.
///
/// A direction had to be chosen, since one colour cannot be view-dependent,
/// and the surface's own normal is the one that needs no camera. What it
/// costs is the highlight that would only be seen from elsewhere.
///
/// ALL OF IT ON THE DEVICE. The rays are the cloud's own buffer, their offset
/// set from the cloud's box by a kernel; the renderer is opened on the
/// conversion's device, so it traces those rays where they are and answers
/// into a device buffer; and a kernel writes the answer into the records.
/// What crosses back is the count of gaussians the bake found a surface
/// under.
Result<void> Converter::bake(const std::string& stage, double time, const usd::BakeOptions& options,
                             bool defaultLights, aofx::Effect* filter) {
    const auto started = std::chrono::steady_clock::now();
    const uint32_t samples = options.samples;
    const uint32_t bounces = options.bounces;
    const uint32_t degree = options.degree;
    {
        const PhaseTime phase("bake.spanRays");
        ATHENEA_TRY(spanRays());
    }
    auto renderer = usd::StageRenderer::open(stage, context_->deviceShared());
    if (!renderer) return std::move(renderer).error();
    const double opened =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (defaultLights) {
        ATHENEA_TRY((*renderer)->setDefaultLights(true));
    }
    // THE BAKE IN TWO HALVES (StageRenderer::bakeSplitOnDevice): direct and
    // indirect as sums, more paths where they are worth most, the indirect
    // half filtered between neighbours, then the two added and fitted.
    auto split = (*renderer)->bakeSplitOnDevice(rays_, count_, time, options);
    if (!split) return std::move(split).error();
    const double traced =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    double filtered = 0.0;
    if (filter != nullptr && options_->bakeFilter > 0) {
        const auto from = std::chrono::steady_clock::now();
        ATHENEA_TRY(filterIndirect(*filter, *split));
        filtered = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    }
    std::optional<PhaseTime> combining(std::in_place, "bake.combine");
    auto baked = (*renderer)->combineBake(*split, rays_);
    if (!baked) return std::move(baked).error();
    combining.reset();
    auto lit = counter();
    if (!lit) return std::move(lit).error();
    const uint32_t coefficients = (degree + 1) * (degree + 1);
    gpu::Buffer& none = *lit;   // what the radiance bake has no use for, bound all the same
    gpu::CommandBatch batch(library_->device());
    bakeInto_.dispatch(batch, {count_, 1, 1}, [&](rhi::ShaderCursor cursor) {
        cursor["baked"].setBinding(baked->rhi());
        cursor["records"].setBinding(records_.rhi());
        cursor["direct"].setBinding(none.rhi());
        cursor["bounced"].setBinding(none.rhi());
        cursor["shadowBits"].setBinding(none.rhi());
        cursor["reflected"].setBinding(none.rhi());
        cursor["counts"].setBinding(lit->rhi());
        cursor["bake"]["count"].setData(count_);
        cursor["bake"]["first"].setData(uint32_t{0});
        cursor["bake"]["coefficients"].setData(coefficients);
        cursor["bake"]["perRecord"].setData(recordFloats());
        cursor["bake"]["opacity"].setData(uint32_t{3});
        cursor["bake"]["dc0"].setData(uint32_t{11});
        cursor["bake"]["restBase"].setData(uint32_t{23});
        cursor["bake"]["indirect"].setData(uint32_t{0});
        cursor["samplings"].setBinding(samplings_.rhi());
    });
    ATHENEA_TRY(batch.submit(true));
    uint32_t found = 0;
    ATHENEA_TRY(lit->read(library_->device(), 0, sizeof(found), &found));
    const double took =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    cli::out("mesh2splat: baked %u of %u gaussians (%u paths each, %u bounces, degree %u) in %.0f ms\n", found,
                count_, samples, bounces, degree, took);
    if (split->extraPasses > 0) {
        cli::out("mesh2splat: %llu more paths in %u adaptive passes of %u (%.1f a gaussian on average)\n",
                    static_cast<unsigned long long>(split->extraPoints) * options.passSamples, split->extraPasses,
                    options.passSamples,
                    static_cast<double>(split->extraPoints) * options.passSamples / std::max(count_, 1u));
    }
    cli::out("mesh2splat: traced in %.0f ms, filtered in %.0f ms (%u passes)\n", traced, filtered,
                filter != nullptr ? options_->bakeFilter : 0u);
    cli::out("mesh2splat: the bake's time: stage opened %.0f ms, put on the device %.0f ms, first pass %.0f ms, "
             "adaptive passes %.0f ms, fit %.0f ms\n",
             opened, split->prepareMs, split->firstMs, split->extraMs, split->fitMs);
    if (split->cacheSide > 0) {
        cli::out("mesh2splat: the extra passes' bounces ended in a cache of %u cells a side, gathered in %.0f ms\n",
                 split->cacheSide, split->cacheMs);
    }
    if (found * 2 < count_) {
        cli::err(
                     "mesh2splat: more than half the gaussians found no surface under them; the bake "
                     "is unlikely to be what you want\n");
    }
    const PhaseTime closing("bake.close");
    renderer->reset();
    return ok();
}

/// The groups' light where the gaussians stand, through the same rays as the
/// bake: one pass for every group, its answer repacked into a layer a group
/// on the device, and only the layers cross, to be written.
Result<void> Converter::bakeGroups(const std::string& stage, double time, const std::vector<std::string>& groups,
                                   uint32_t samples, uint32_t bounces, std::vector<std::vector<float>>& out) {
    const auto started = std::chrono::steady_clock::now();
    ATHENEA_TRY(spanRays());
    auto renderer = usd::StageRenderer::open(stage, context_->deviceShared());
    if (!renderer) return std::move(renderer).error();
    auto answer = (*renderer)->bakeGroupsOnDevice(rays_, count_, time, groups, samples, bounces, true);
    if (!answer) return std::move(answer).error();
    gpu::Device& device = library_->device();
    auto kernel = gpu::ComputeKernel::create(*library_, "athenea/usd/mesh2splat_layers", "m2sLayersInto");
    if (!kernel) return std::move(kernel).error();
    const auto n = static_cast<uint32_t>(groups.size());
    gpu::BufferDesc desc;
    desc.bytes = uint64_t{count_} * n * 3 * sizeof(float);
    desc.elementBytes = 4;
    desc.label = "mesh2splat.groupLayers";
    auto layers = gpu::Buffer::create(device, desc);
    if (!layers) return std::move(layers).error();
    {
        gpu::CommandBatch batch(device);
        kernel->dispatch(batch, {count_, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["answer"].setBinding(answer->rhi());
            cursor["layers"].setBinding(layers->rhi());
            cursor["params"]["count"].setData(count_);
            cursor["params"]["groups"].setData(n);
        });
        ATHENEA_TRY(batch.submit(true));
    }
    out.assign(n, {});
    for (uint32_t g = 0; g < n; ++g) {
        out[g].resize(size_t{count_} * 3);
        ATHENEA_TRY(layers->read(device, uint64_t{g} * count_ * 3 * sizeof(float), out[g].size() * sizeof(float),
                                 out[g].data()));
    }
    const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    cli::out("mesh2splat: the indirect light of %u emission groups baked in one pass at %u gaussians "
             "(%u paths each, %u bounces) in %.0f ms\n",
             n, count_, samples, bounces, took);
    return ok();
}

/// THE INDIRECT HALF, FILTERED BETWEEN NEIGHBOURS, as an AOFX effect: what
/// it is handed is pictures in the host's own storage, written and read back
/// by kernels through views of the same memory.
Result<void> Converter::filterIndirect(aofx::Effect& filter, usd::BakeSplit& split) {
    gpu::Device& device = library_->device();
    const uint32_t count = split.count;
    const uint32_t coefficients = split.coefficients;
    auto points = image::Image::create(pictureFor(uint64_t{count} * 3));
    if (!points) return std::move(points).error();
    auto light = image::Image::create(pictureFor(uint64_t{count} * coefficients));
    if (!light) return std::move(light).error();
    auto pointsView = viewOf(*context_, *points, "mesh2splat.filterPoints");
    if (!pointsView) return std::move(pointsView).error();
    auto lightView = viewOf(*context_, *light, "mesh2splat.filterIndirect");
    if (!lightView) return std::move(lightView).error();
    // The prim each gaussian came from: the matte's ids, which the filter
    // does not average across. A cloud whose ids do not line up with its
    // gaussians is filtered as one prim, and says so.
    std::vector<uint32_t> ids(count, 0);
    if (cryptoIds_.size() == count) {
        ids = cryptoIds_;
    } else {
        cli::err("mesh2splat: %zu ids for %u gaussians; the filter takes them as one prim\n",
                     cryptoIds_.size(), count);
    }
    auto idBuffer = gpu::Buffer::fromSpan<uint32_t>(device, ids, "mesh2splat.filterIds");
    if (!idBuffer) return std::move(idBuffer).error();
    const auto kernel = [&](const char* entry) {
        return gpu::ComputeKernel::create(*library_, "athenea/usd/bake_filter_io", entry);
    };
    auto pack = kernel("bakeFilterPoints");
    if (!pack) return std::move(pack).error();
    auto in = kernel("bakeFilterIn");
    if (!in) return std::move(in).error();
    auto out = kernel("bakeFilterOut");
    if (!out) return std::move(out).error();
    const auto bind = [&](rhi::ShaderCursor cursor, const gpu::Buffer& picture, const image::ImagePtr& image) {
        cursor["rays"].setBinding(rays_.rhi());
        cursor["records"].setBinding(records_.rhi());
        cursor["io"]["perRecord"].setData(recordFloats());
        cursor["io"]["size"].setData(uint32_t{4});
        cursor["ids"].setBinding(idBuffer->rhi());
        cursor["guides"].setBinding(split.guides.rhi());
        cursor["indirect"].setBinding(split.indirect.rhi());
        cursor["direct"].setBinding(split.direct.rhi());
        cursor["io"]["withDirect"].setData(options_->bakeFilterIndirectOnly ? 0u : 1u);
        cursor["picture"].setBinding(picture.rhi());
        cursor["io"]["count"].setData(count);
        cursor["io"]["coefficients"].setData(coefficients);
        cursor["io"]["width"].setData(static_cast<uint32_t>(image->bounds().width()));
        cursor["io"]["stride"].setData(static_cast<uint32_t>(image->stride()));
    };
    const uint32_t entries = count * coefficients;
    {
        gpu::CommandBatch batch(device);
        pack->dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *pointsView, *points); });
        in->dispatch(batch, {entries, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *lightView, *light); });
        ATHENEA_TRY(batch.submit(true));
        // Written on the device: the host must not hand the effect the
        // copy it holds.
        (*points)->deviceWrote();
        (*light)->deviceWrote();
    }
    aofx_host::EffectJob job;
    job.bounds = pictureFor(uint64_t{count} * coefficients);
    job.instance = "athenea/mesh2splat/bakefilter";
    job.inputs.push_back({"Points", *points});
    job.inputs.push_back({"Indirect", *light});
    const auto number = [&job](const char* name, double value) {
        job.params.push_back(aofx::ParamValue{name, {value}, {}});
    };
    number("count", static_cast<double>(count));
    number("coefficients", static_cast<double>(coefficients));
    number("iterations", static_cast<double>(options_->bakeFilter));
    number("sigmaLuminance", options_->bakeFilterLuminance);
    auto rendered = aofx_host::renderEffect(*context_, filter, job);
    if (!rendered) return std::move(rendered).error();
    const std::vector<float>* said = (*rendered)->attached("filtered");
    if (said == nullptr || said->size() < 3) {
        return Error(ErrorCode::DeviceFailure, "the splat bake filter did not say what it filtered");
    }
    cli::out("mesh2splat: the bake filtered over a %.3g cell (%.0f gaussians left out of a full one)\n",
                static_cast<double>((*said)[2]), static_cast<double>((*said)[1]));
    auto answer = viewOf(*context_, *rendered, "mesh2splat.filtered");
    if (!answer) return std::move(answer).error();
    gpu::CommandBatch batch(device);
    out->dispatch(batch, {entries, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *answer, *rendered); });
    return batch.submit(true);
}

/// HOW MUCH OF AN ENVIRONMENT REACHES EACH GAUSSIAN, baked instead of the
/// light itself.
///
/// The radiance bake above keeps the light of the dome that was there, so
/// under another sky it is wrong. This keeps the geometry instead --
/// visibility times the cosine, the surface's own albedo taken as one --
/// which is the same rays, the same stratification and the same ray offset,
/// with the projection done where the path escapes rather than where it
/// gathers. The frame then reads `albedo * dot(transfer, sky)` under whatever
/// sky the cloud is put in. On the device as the bake is; the three arrays
/// the file keeps come back as bytes.
Result<void> Converter::filterTransfer(aofx::Effect& filter, gpu::Buffer& answer, uint32_t coefficients,
                                       uint32_t entries, uint32_t fieldFirst, uint32_t base, uint32_t count) {
    // The indirect half, then the field: apart, since the filter takes at
    // most sixteen entries a gaussian.
    // And a few values at a time: a picture of a whole half of a car (2.3
    // million gaussians, sixteen values) is more than the device pool serves.
    constexpr uint32_t kChunk = 4;
    for (uint32_t part = 0; part < (fieldFirst != 0 ? 2u : 1u); ++part) {
        const uint32_t values = part == 0 ? coefficients : 16u;
        for (uint32_t first = 0; first < values; first += kChunk) {
            ATHENEA_TRY(filterTransferPart(filter, answer, coefficients, entries, fieldFirst, part, first,
                                           std::min(kChunk, values - first), base, count));
        }
    }
    return ok();
}

Result<void> Converter::filterTransferPart(aofx::Effect& filter, gpu::Buffer& answer, uint32_t coefficients,
                                           uint32_t entries, uint32_t fieldFirst, uint32_t part, uint32_t first,
                                           uint32_t chunk, uint32_t base, uint32_t count) {
    gpu::Device& device = library_->device();
    const uint32_t perGaussian = chunk;
    auto points = image::Image::create(pictureFor(uint64_t{count} * 3));
    if (!points) return std::move(points).error();
    auto light = image::Image::create(pictureFor(uint64_t{count} * perGaussian));
    if (!light) return std::move(light).error();
    auto pointsView = viewOf(*context_, *points, "mesh2splat.transferFilterPoints");
    if (!pointsView) return std::move(pointsView).error();
    auto lightView = viewOf(*context_, *light, "mesh2splat.transferFilterIn");
    if (!lightView) return std::move(lightView).error();
    std::vector<uint32_t> ids(count, 0);
    if (cryptoIds_.size() == count_) {
        std::copy_n(cryptoIds_.begin() + base, count, ids.begin());
    }
    auto idBuffer = gpu::Buffer::fromSpan<uint32_t>(device, ids, "mesh2splat.transferFilterIds");
    if (!idBuffer) return std::move(idBuffer).error();
    const auto kernel = [&](const char* entry) {
        return gpu::ComputeKernel::create(*library_, "athenea/usd/transfer_filter_io", entry);
    };
    auto pack = kernel("transferFilterPoints");
    if (!pack) return std::move(pack).error();
    auto in = kernel("transferFilterIn");
    if (!in) return std::move(in).error();
    auto out = kernel("transferFilterOut");
    if (!out) return std::move(out).error();
    const auto bind = [&](rhi::ShaderCursor cursor, const gpu::Buffer& picture, const image::ImagePtr& image) {
        cursor["rays"].setBinding(rays_.rhi());
        cursor["records"].setBinding(records_.rhi());
        cursor["ids"].setBinding(idBuffer->rhi());
        cursor["answer"].setBinding(answer.rhi());
        cursor["picture"].setBinding(picture.rhi());
        cursor["io"]["count"].setData(count);
        cursor["io"]["base"].setData(base);
        cursor["io"]["coefficients"].setData(coefficients);
        cursor["io"]["entries"].setData(entries);
        cursor["io"]["fieldFirst"].setData(fieldFirst);
        cursor["io"]["width"].setData(static_cast<uint32_t>(image->bounds().width()));
        cursor["io"]["stride"].setData(static_cast<uint32_t>(image->stride()));
        cursor["io"]["perRecord"].setData(recordFloats());
        cursor["io"]["size"].setData(uint32_t{4});
        cursor["io"]["part"].setData(part);
        cursor["io"]["first"].setData(first);
        cursor["io"]["chunk"].setData(chunk);
    };
    const uint32_t values = count * perGaussian;
    {
        gpu::CommandBatch batch(device);
        pack->dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *pointsView, *points); });
        in->dispatch(batch, {values, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *lightView, *light); });
        ATHENEA_TRY(batch.submit(true));
        (*points)->deviceWrote();
        (*light)->deviceWrote();
    }
    aofx_host::EffectJob job;
    job.bounds = pictureFor(uint64_t{count} * perGaussian);
    job.instance = "athenea/mesh2splat/transferfilter";
    job.inputs.push_back({"Points", *points});
    job.inputs.push_back({"Indirect", *light});
    const auto number = [&job](const char* name, double value) {
        job.params.push_back(aofx::ParamValue{name, {value}, {}});
    };
    number("count", static_cast<double>(count));
    number("coefficients", static_cast<double>(perGaussian));
    number("iterations", static_cast<double>(options_->bakeFilter));
    number("sigmaLuminance", options_->bakeFilterLuminance);
    auto rendered = aofx_host::renderEffect(*context_, filter, job);
    if (!rendered) return std::move(rendered).error();
    const std::vector<float>* said = (*rendered)->attached("filtered");
    if (said != nullptr && said->size() >= 3) {
        cli::out("mesh2splat: the transfer's bounced halves filtered over a %.3g cell\n",
                    static_cast<double>((*said)[2]));
    }
    auto filtered = viewOf(*context_, *rendered, "mesh2splat.transferFiltered");
    if (!filtered) return std::move(filtered).error();
    gpu::CommandBatch batch(device);
    out->dispatch(batch, {values, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *filtered, *rendered); });
    return batch.submit(true);
}

Result<void> Converter::transfer(const std::string& stage, double time, uint32_t samples, uint32_t bounces,
                                 bool indirect, uint32_t cells, uint32_t degree, aofx::Effect* filter,
                                 const ZonalTransfer* zonal, usd::TransferArrays& out) {
    ATHENEA_TRY(spanRays());
    // Zonal: each gaussian's frame at the bake, and -- carried by a skeleton
    // -- the rays posed where the stage the bake traces stands.
    gpu::Buffer frames;
    if (zonal != nullptr) {
        auto made = framesForBake(*zonal);
        if (!made) return std::move(made).error();
        frames = std::move(*made);
        // The lobes are fitted to the first transfer's nine harmonics and its
        // 64 bits, with no indirect half: a TX transfer's cells, degree 3 and
        // field are in the world and do not turn with a limb.
        indirect = false;
        cells = 0;
        degree = 2;
    }
    auto renderer = usd::StageRenderer::open(stage, context_->deviceShared());
    if (!renderer) return std::move(renderer).error();
    if (zonal != nullptr && !zonal->xforms.empty()) {
        ATHENEA_TRY((*renderer)->holdBindPose());
    }
    // Degree 2: nine coefficients hold the irradiance of any environment to
    // about a percent, and a transfer is exactly that shape.
    // Degree 3 for a TX transfer (--transfer-degree): sixteen and forty-eight.
    const uint32_t side = technique::transferCellSide(cells);
    const uint32_t bakeDegree = degree >= 3 ? 3u : 2u;
    const uint32_t coefficients = (bakeDegree + 1) * (bakeDegree + 1);
    // The reflected field is kept only with the cells and the indirect half.
    const bool field = side > 0 && indirect;
    gpu::Device& device = library_->device();
    // The material read back where a material has a field the stage could not
    // say (StageMaterial::sampled): six entries after the rest. Not for a
    // zonal transfer, whose bake is of the bind pose's frames.
    const bool material = sampling_ && zonal == nullptr;
    const uint32_t transferEntries = coefficients + technique::transferPlanes(true, side);
    const uint32_t entries = transferEntries + technique::bakeMaterialPlanes(true, material);
    const uint32_t fieldFirst = field ? transferEntries - technique::kTransferFieldPlanes : 0u;
    // Two words of open directions a gaussian, or eight or thirty-two with
    // the cells.
    const uint32_t words = technique::transferCellWords(side);
    // IN SLICES, WHERE THE CLOUD IS LARGE. The answer is `entries` float4 a
    // gaussian, and the whole Corvette with the cells and the field asked
    // for 7.8 GB of it at once where the machine had 5 free. A slice of the
    // gaussians is baked, filtered, written and read back before the next,
    // so what the device holds is one slice's answer and arrays; the filter
    // then sees the neighbours within the slice, which the mesh's order keeps
    // together. A zonal transfer is fitted on the device from the whole
    // cloud's arrays, and stays in one piece (a skinned cloud is small).
    // And the filter's pictures are the device pool's, which would not serve
    // one of 176 MB (a slice of 2.8 million gaussians, four values each):
    // a million gaussians a slice where the filter runs keeps them under 64.
    constexpr uint64_t kSliceAnswerBytes = uint64_t{1536} << 20;
    constexpr uint64_t kSliceFiltered = uint64_t{1} << 20;
    uint32_t slice = count_;
    if (zonal == nullptr) {
        uint64_t fits = std::max<uint64_t>(kSliceAnswerBytes / (uint64_t{entries} * 16),
                                           usd::StageRenderer::kBakeBatch);
        if (filter != nullptr && indirect && side > 0 && options_->bakeFilter > 0) {
            fits = std::min(fits, kSliceFiltered);
        }
        if (options_->transferSlice > 0) {
            fits = options_->transferSlice;
        }
        slice = static_cast<uint32_t>(std::min<uint64_t>(fits, count_));
    }
    if (slice < count_) {
        cli::out("mesh2splat: transfer baked in slices of %u gaussians\n", slice);
    }
    const auto made = [&](uint64_t words, const char* label) {
        gpu::BufferDesc desc;
        desc.bytes = std::max<uint64_t>(words, 1) * 4;
        desc.elementBytes = 4;
        desc.label = label;
        return gpu::Buffer::create(device, desc);
    };
    if (zonal == nullptr) {
        // What a USD array holds, as bytes, filled a slice at a time.
        out.coefficients = coefficients;
        out.shadowWords = words;
        out.direct.resize(size_t{count_} * coefficients);
        out.shadowBits.resize(size_t{count_} * words);
        out.bounced.resize(indirect ? size_t{count_} * coefficients * 3 : 0);
        out.reflected.resize(field ? size_t{count_} * 48 : 0);
    }
    // THE SUBSURFACE'S MEDIUM read back, where a part's colour or radius is a
    // graph's or a map's (StageMaterial::kSampleSubsurface).
    sssSampled_.reset();
    const bool sssRead = material && options_->subsurfaceGrid > 0 &&
                         std::any_of(sssParts_.begin(), sssParts_.end(), [](const SssPart& part) {
                             return (part.material->sampled & usd::StageMaterial::kSampleSubsurface) != 0;
                         });
    if (sssRead) {
        gpu::BufferDesc desc;
        desc.bytes = uint64_t{count_} * 2 * 16;
        desc.elementBytes = 16;
        desc.label = "mesh2splat.sssSampled";
        auto made16 = gpu::Buffer::create(device, desc);
        if (!made16) return std::move(made16).error();
        sssSampled_.emplace(std::move(*made16));
    }
    auto sssNone = made(4, "mesh2splat.sssSampledNone");
    if (!sssNone) return std::move(sssNone).error();
    uint32_t reached = 0;
    uint32_t readBack = 0;   // gaussians the material was read back into
    double traced = 0.0;
    // The last slice's -- the whole cloud's, where a zonal fit reads them.
    std::optional<gpu::Buffer> directs;
    std::optional<gpu::Buffer> bits;
    for (uint32_t base = 0; base < count_; base += slice) {
        // A host's stop (Blender's Esc), between slices: one slice late at most.
        if (cli::cancelRequested()) {
            return Error(ErrorCode::Cancelled, "mesh2splat: cancelled");
        }
        const uint32_t n = std::min(slice, count_ - base);
        const auto started = std::chrono::steady_clock::now();
        // The slice's rays are copied out by the bake itself, a pass at a
        // time, as it copies a large cloud's passes.
        auto baked = (*renderer)->bakePointsOnDevice(rays_, n, time, samples, bounces, bakeDegree,
                                                     /*transfer=*/true, /*batch=*/0, side, base, material);
        if (!baked) return std::move(baked).error();
        // The rays are the same rays whether the indirect half is kept or
        // not, so this number is what says the second half costs no bake:
        // only the copy below and the file differ.
        traced += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        // THE BOUNCED HALVES FILTERED between neighbours, where the splat
        // bake filter is on the search path and --bake-filter asks for it:
        // what a path saw after meeting the scene is the noisiest thing a
        // transfer keeps.
        if (filter != nullptr && indirect && side > 0 && options_->bakeFilter > 0) {
            ATHENEA_TRY(filterTransfer(*filter, *baked, coefficients, entries, fieldFirst, base, n));
        }
        auto sliceDirects = made(uint64_t{n} * coefficients, "mesh2splat.transferDirect");
        auto bounceds = made(indirect ? uint64_t{n} * coefficients * 3 : 1, "mesh2splat.transferIndirect");
        auto fields = made(field ? uint64_t{n} * 48 : 1, "mesh2splat.transferReflected");
        auto sliceBits = made(uint64_t{n} * words, "mesh2splat.shadowBits");
        auto found = counter();
        if (!sliceDirects || !bounceds || !fields || !sliceBits || !found) {
            return Error(ErrorCode::OutOfMemory, "transfer: cannot allocate what the file keeps");
        }
        gpu::CommandBatch batch(device);
        transferInto_.dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["baked"].setBinding(baked->rhi());
            cursor["records"].setBinding(records_.rhi());
            cursor["direct"].setBinding(sliceDirects->rhi());
            cursor["bounced"].setBinding(bounceds->rhi());
            cursor["shadowBits"].setBinding(sliceBits->rhi());
            cursor["reflected"].setBinding(fields->rhi());
            cursor["counts"].setBinding(found->rhi());
            cursor["bake"]["count"].setData(n);
            cursor["bake"]["first"].setData(base);
            cursor["bake"]["coefficients"].setData(coefficients);
            cursor["bake"]["perRecord"].setData(recordFloats());
            cursor["bake"]["opacity"].setData(uint32_t{3});
            cursor["bake"]["dc0"].setData(uint32_t{11});
            cursor["bake"]["restBase"].setData(uint32_t{23});
            cursor["bake"]["indirect"].setData(indirect ? 1u : 0u);
            cursor["bake"]["cells"].setData(side == 0 ? 0u : words);
            cursor["bake"]["material"].setData(material ? 1u : 0u);
            cursor["bake"]["layered"].setData(layered_ ? 1u : 0u);
            cursor["bake"]["subsurface"].setData(sssSampled_ ? 1u : 0u);
            cursor["samplings"].setBinding(samplings_.rhi());
            cursor["sssSampled"].setBinding(sssSampled_ ? sssSampled_->rhi() : sssNone->rhi());
        });
        ATHENEA_TRY(batch.submit(true));
        uint32_t here[2] = {0, 0};
        ATHENEA_TRY(found->read(device, 0, sizeof(here), here));
        reached += here[0];
        readBack += here[1];
        if (zonal == nullptr) {
            ATHENEA_TRY(sliceDirects->read(device, 0, size_t{n} * coefficients * sizeof(float),
                                           out.direct.data() + size_t{base} * coefficients));
            ATHENEA_TRY(sliceBits->read(device, 0, size_t{n} * words * sizeof(int32_t),
                                        out.shadowBits.data() + size_t{base} * words));
            if (indirect) {
                ATHENEA_TRY(bounceds->read(device, 0, size_t{n} * coefficients * 3 * sizeof(float),
                                           out.bounced.data() + size_t{base} * coefficients * 3));
            }
            if (field) {
                ATHENEA_TRY(fields->read(device, 0, size_t{n} * 48 * sizeof(float),
                                         out.reflected.data() + size_t{base} * 48));
            }
        }
        directs = std::move(*sliceDirects);
        bits = std::move(*sliceBits);
        // How far the transfer is, for a host's progress bar (the add-on
        // reads the share in brackets).
        if (count_ > slice) {
            cli::out("mesh2splat: transfer %u of %u gaussians (%.1f%%)\n", base + n, count_,
                100.0 * static_cast<double>(base + n) / static_cast<double>(count_));
        }
    }
    cli::out("mesh2splat: transfer baked for %u of %u gaussians (%u paths each, %u bounces%s) in %.0f ms\n",
                reached, count_, samples, bounces, indirect ? ", with the indirect half" : "", traced);
    if (material) {
        cli::out("mesh2splat: the material read back on the device into %u gaussians (fields the stage "
                    "could not say)\n", readBack);
    }
    if (reached * 2 < count_) {
        cli::err(
                     "mesh2splat: more than half the gaussians found no surface under them; the "
                     "transfer is unlikely to be what you want\n");
    }
    if (zonal != nullptr) {
        out.direct.clear();
        out.bounced.clear();
        out.reflected.clear();
        out.shadowWords = 2;
        return fitZonal(*zonal, frames, *directs, *bits, out.zonal, out.shadowBits);
    }
    if (!sssParts_.empty()) {
        if (!indirect) {
            cli::err("mesh2splat: a material scatters inside, but without the indirect half the transfer "
                     "has nowhere to keep its colour; no subsurface\n");
        } else if (options_->subsurfaceGrid > 0) {
            ATHENEA_TRY(subsurfaceTransfer(out, coefficients));
        }
    }
    return ok();
}

/// SUBSURFACE BY DIFFUSION ON A GRID (mesh2splat_sss.slang): each part whose
/// material scatters inside has its transfer redone from the light its
/// gaussians received. The host gathers and scatters the part's arrays and
/// reads back counters; every number is the kernels'.
Result<void> Converter::subsurfaceTransfer(usd::TransferArrays& out, uint32_t coefficients) {
    gpu::Device& device = library_->device();
    const uint32_t grid = std::clamp(options_->subsurfaceGrid, 8u, 256u);
    const uint32_t cellCount = grid * grid * grid;
    const uint32_t k3 = coefficients * 3;
    const auto buffer = [&](uint64_t words, const char* label, const void* data = nullptr) {
        gpu::BufferDesc desc;
        desc.bytes = std::max<uint64_t>(words, 1) * 4;
        desc.elementBytes = 4;
        desc.label = label;
        return gpu::Buffer::create(device, desc, data);
    };
    for (size_t partIndex = 0; partIndex < sssParts_.size(); ++partIndex) {
        const auto started = std::chrono::steady_clock::now();
        const usd::StageMaterial& m = *sssParts_[partIndex].material;
        const std::string& path = m.path;
        std::vector<uint32_t> ids;
        for (size_t i = 0; i < sssPartOf_.size() && i < count_; ++i) {
            if (sssPartOf_[i] == static_cast<int32_t>(partIndex)) ids.push_back(static_cast<uint32_t>(i));
        }
        if (ids.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(ids.size());
        std::vector<float> direct(size_t{n} * coefficients);
        std::vector<float> bounced(size_t{n} * k3);
        for (uint32_t i = 0; i < n; ++i) {
            std::copy_n(out.direct.data() + size_t{ids[i]} * coefficients, coefficients,
                        direct.data() + size_t{i} * coefficients);
            std::copy_n(out.bounced.data() + size_t{ids[i]} * k3, k3, bounced.data() + size_t{i} * k3);
        }
        auto idsB = buffer(n, "sss.ids", ids.data());
        auto directB = buffer(direct.size(), "sss.direct", direct.data());
        auto bouncedB = buffer(bounced.size(), "sss.bounced", bounced.data());
        auto boxB = buffer(6, "sss.box");
        auto frameB = buffer(4, "sss.frame");
        auto stateB = buffer(cellCount, "sss.state");
        auto sourceB = buffer(uint64_t{cellCount} * k3, "sss.source");
        auto hitsB = buffer(cellCount, "sss.hits");
        auto slantB = buffer(cellCount, "sss.slant");
        auto rhsB = buffer(uint64_t{cellCount} * k3, "sss.rhs");
        auto fluenceB = buffer(uint64_t{cellCount} * k3, "sss.fluence");
        auto countersB = buffer(4, "sss.counters");
        const uint32_t groups = (std::max(n, cellCount) + 63) / 64;
        // Six floats a group for what sssOut and sssExit sum, eight for sssMediumSum.
        auto partialB = buffer(uint64_t{groups} * 8, "sss.partial");
        auto sumsB = buffer(24, "sss.sums");
        if (!idsB || !directB || !bouncedB || !boxB || !frameB || !stateB || !sourceB || !hitsB || !slantB || !rhsB ||
            !fluenceB || !countersB || !partialB || !sumsB) {
            return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot allocate the subsurface grid");
        }
        // THE MEDIUM, per channel: Chiang, Kutz and Burley's inversion of the
        // colour that comes back out (Cycles' random walk), isotropic -- of
        // the stage's constants here, which sssMedium replaces with the
        // part's mean of what the material gave where a graph or a map gives
        // them (StageMaterial::kSampleSubsurface).
        float mediumInit[20] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
        mediumInit[16] = std::clamp(m.subsurfaceWeight, 0.0F, 1.0F);
        for (int c = 0; c < 3; ++c) {
            const float a = std::clamp(m.subsurfaceColour[c], 0.001F, 0.999F);
            const float alpha = 1.0F - std::exp(a * (-5.09406F + a * (2.61188F - a * 4.31805F)));
            const float s = 1.9F - a + 3.5F * (a - 0.8F) * (a - 0.8F);
            const float sigmaT = 1.0F / std::max(m.subsurfaceRadius[c] * s, 1e-9F);
            mediumInit[c] = (1.0F - alpha) * sigmaT;
            mediumInit[4 + c] = 1.0F / (3.0F * sigmaT);
            mediumInit[8 + c] = a;
            mediumInit[12 + c] = m.subsurfaceRadius[c];
        }
        const bool readMedium = sssSampled_ && (m.sampled & usd::StageMaterial::kSampleSubsurface) != 0;
        const bool readWeight = readMedium && (m.sampled & usd::StageMaterial::kSampleSubsurfaceWeight) != 0;
        gpu::BufferDesc mediumDesc;
        mediumDesc.bytes = sizeof(mediumInit);
        mediumDesc.elementBytes = 16;
        mediumDesc.label = "sss.medium";
        auto mediumB = gpu::Buffer::create(device, mediumDesc, mediumInit);
        gpu::BufferDesc noneDesc;
        noneDesc.bytes = 32;
        noneDesc.elementBytes = 16;
        noneDesc.label = "sss.sampledNone";
        auto sampledNone = gpu::Buffer::create(device, noneDesc);
        if (!mediumB || !sampledNone) {
            return Error(ErrorCode::OutOfMemory, "mesh2splat: cannot allocate the subsurface medium");
        }
        const float eta = std::max(m.ior, 1.01F);
        const float fdr = -1.440F / (eta * eta) + 0.710F / eta + 0.668F + 0.0636F * eta;
        const float boundary = (1.0F + fdr) / (1.0F - fdr);
        const auto params = [&](rhi::ShaderCursor cursor, uint32_t parity = 0, uint32_t zeroCount = 0,
                                uint32_t phase = 0, uint32_t partials = 0) {
            cursor["partial"].setBinding(partialB->rhi());
            cursor["sums"].setBinding(sumsB->rhi());
            cursor["sss"]["phase"].setData(phase);
            cursor["sss"]["partials"].setData(partials);
            cursor["records"].setBinding(records_.rhi());
            cursor["ids"].setBinding(idsB->rhi());
            cursor["direct"].setBinding(directB->rhi());
            cursor["bounced"].setBinding(bouncedB->rhi());
            cursor["box"].setBinding(boxB->rhi());
            cursor["frame"].setBinding(frameB->rhi());
            cursor["state"].setBinding(stateB->rhi());
            cursor["source"].setBinding(sourceB->rhi());
            cursor["hits"].setBinding(hitsB->rhi());
            cursor["slant"].setBinding(slantB->rhi());
            cursor["rhs"].setBinding(rhsB->rhi());
            cursor["fluence"].setBinding(fluenceB->rhi());
            cursor["counters"].setBinding(countersB->rhi());
            cursor["sss"]["count"].setData(n);
            cursor["sss"]["perRecord"].setData(recordFloats());
            cursor["sss"]["coefficients"].setData(coefficients);
            cursor["sss"]["grid"].setData(grid);
            cursor["medium"].setBinding(mediumB->rhi());
            cursor["sssSampled"].setBinding(readMedium ? sssSampled_->rhi() : sampledNone->rhi());
            cursor["sss"]["weight"].setData(std::clamp(m.subsurfaceWeight, 0.0F, 1.0F));
            cursor["sss"]["weightRead"].setData(readWeight ? 1u : 0u);
            cursor["sss"]["boundary"].setData(boundary);
            cursor["sss"]["omega"].setData(1.9F);
            cursor["sss"]["parity"].setData(parity);
            cursor["sss"]["zeroCount"].setData(zeroCount);
        };
        const auto zero = [&](gpu::CommandBatch& batch, gpu::Buffer& target, uint32_t words) {
            sss_.zero.dispatch(batch, {words, 1, 1}, [&](rhi::ShaderCursor cursor) {
                params(cursor, 0, words);
                cursor["zeroed"].setBinding(target.rhi());
            });
        };
        {
            gpu::CommandBatch batch(device);
            if (readMedium) {
                const uint32_t gaussianGroups = (n + 63) / 64;
                sss_.mediumSum.dispatch(batch, {gaussianGroups * 64, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
                sss_.medium.dispatch(batch, {1, 1, 1},
                                     [&](rhi::ShaderCursor c) { params(c, 0, 0, 0, gaussianGroups); });
            }
            zero(batch, *stateB, cellCount);
            zero(batch, *sourceB, cellCount * k3);
            zero(batch, *hitsB, cellCount);
            zero(batch, *slantB, cellCount);
            zero(batch, *fluenceB, cellCount * k3);
            zero(batch, *countersB, 4);
            sss_.boxInit.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            sss_.box.dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            sss_.frame.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            sss_.inject.dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            sss_.seed.dispatch(batch, {cellCount, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            ATHENEA_TRY(batch.submit(true));
        }
        // OUTSIDE spreads until a pass changes nothing (sixteen passes a read).
        uint32_t floods = 0;
        for (;;) {
            gpu::CommandBatch batch(device);
            zero(batch, *countersB, 4);
            for (int pass = 0; pass < 16; ++pass) {
                sss_.flood.dispatch(batch, {cellCount, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            }
            ATHENEA_TRY(batch.submit(true));
            floods += 16;
            uint32_t changed = 0;
            ATHENEA_TRY(countersB->read(device, 0, sizeof(changed), &changed));
            if (changed == 0 || floods > 4 * grid) break;
        }
        {
            gpu::CommandBatch batch(device);
            sss_.rhs.dispatch(batch, {cellCount * k3, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            ATHENEA_TRY(batch.submit(true));
        }
        const uint32_t sweeps = options_->subsurfaceSweeps;
        for (uint32_t done = 0; done < sweeps; done += 50) {
            gpu::CommandBatch batch(device);
            for (uint32_t s = 0; s < 50 && done + s < sweeps; ++s) {
                for (uint32_t parity = 0; parity < 2; ++parity) {
                    sss_.sweep.dispatch(batch, {cellCount * k3, 1, 1},
                                        [&](rhi::ShaderCursor c) { params(c, parity); });
                }
            }
            ATHENEA_TRY(batch.submit(true));
        }
        {
            gpu::CommandBatch batch(device);
            zero(batch, *countersB, 4);
            sss_.residual.dispatch(batch, {cellCount * k3, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            // The hand-back scaled to keep the energy (sssBalance).
            const uint32_t gaussianGroups = (n + 63) / 64;
            const uint32_t cellGroups = (cellCount + 63) / 64;
            // The part's mean base colour first (phase 2, into sums 16-19): what leaves is divided by it.
            sss_.out.dispatch(batch, {gaussianGroups * 64, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 0, 2); });
            sss_.balance.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 16, 0, gaussianGroups); });
            sss_.out.dispatch(batch, {gaussianGroups * 64, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 0, 0); });
            sss_.balance.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 0, 0, gaussianGroups); });
            sss_.exit.dispatch(batch, {cellGroups * 64, 1, 1}, [&](rhi::ShaderCursor c) { params(c); });
            sss_.balance.dispatch(batch, {1, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 6, 0, cellGroups); });
            sss_.out.dispatch(batch, {n, 1, 1}, [&](rhi::ShaderCursor c) { params(c, 0, 0, 1); });
            ATHENEA_TRY(batch.submit(true));
        }
        uint32_t counts[4] = {0, 0, 0, 0};
        ATHENEA_TRY(countersB->read(device, 0, sizeof(counts), counts));
        float cell[4] = {0, 0, 0, 0};
        ATHENEA_TRY(frameB->read(device, 0, sizeof(cell), cell));
        float balance[16] = {};
        ATHENEA_TRY(sumsB->read(device, 0, sizeof(balance), balance));
        float medium[20] = {};
        ATHENEA_TRY(mediumB->read(device, 0, sizeof(medium), medium));
        sssParts_[partIndex].weight = medium[16];
        ATHENEA_TRY(directB->read(device, 0, direct.size() * sizeof(float), direct.data()));
        ATHENEA_TRY(bouncedB->read(device, 0, bounced.size() * sizeof(float), bounced.data()));
        for (uint32_t i = 0; i < n; ++i) {
            std::copy_n(direct.data() + size_t{i} * coefficients, coefficients,
                        out.direct.data() + size_t{ids[i]} * coefficients);
            std::copy_n(bounced.data() + size_t{i} * k3, k3, out.bounced.data() + size_t{ids[i]} * k3);
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        cli::out("mesh2splat: subsurface %s: %u gaussians, grid %u (cell %.4g), weight %.3g%s, mean free path %.4g %.4g %.4g "
                 "and colour %.3g %.3g %.3g %s, %u flood passes, %u sweeps, residual %.3g of the source, out of in %.3f %.3f %.3f, hand-back "
                 "scaled by %.3f %.3f %.3f, %.0f ms\n",
                 path.c_str(), n, grid, static_cast<double>(cell[3]), static_cast<double>(medium[16]),
                 medium[17] > 0.0F ? " (read back)" : "",
                 static_cast<double>(medium[12]), static_cast<double>(medium[13]), static_cast<double>(medium[14]),
                 static_cast<double>(medium[8]), static_cast<double>(medium[9]), static_cast<double>(medium[10]),
                 medium[15] > 0.0F ? "(read back from the material)" : "(the stage's)", floods, sweeps,
                 counts[2] > 0 ? static_cast<double>(counts[1]) / static_cast<double>(counts[2]) : 0.0,
                 static_cast<double>(balance[6] != 0 ? balance[9] / balance[6] : 0),
                 static_cast<double>(balance[7] != 0 ? balance[10] / balance[7] : 0),
                 static_cast<double>(balance[8] != 0 ? balance[11] / balance[8] : 0),
                 static_cast<double>(balance[12]), static_cast<double>(balance[13]),
                 static_cast<double>(balance[14]), ms);
    }
    return ok();
}

/// EACH GAUSSIAN'S FRAME AT THE BAKE, AND FOR A SKINNED CLOUD THE POSE.
///
/// The records are decoded as a frame decodes them (`CloudLoader`), so the
/// frame the fit writes the lobes against is the one the renderer turns them
/// with -- the packed quaternion, not the conversion's floats. A cloud a
/// skeleton carries was built in the bind pose while the bake traces the
/// stage posed at `--time`: the skinner poses the cloud there exactly as a
/// frame will (`SplatSkinner`, the blend's whole Jacobian), each ray is
/// carried by its gaussian's own motion, and the frames are the posed ones.
/// The lobes then hold, in the gaussian's own frame, what the pose that was
/// traced let through; every other pose turns them with the gaussian.
Result<gpu::Buffer> Converter::framesForBake(const ZonalTransfer& zonal) {
    gpu::Device& device = library_->device();
    auto loader = scene::CloudLoader::create(*library_);
    if (!loader) return std::move(loader).error();
    auto rest = loader->upload(records_, count_, zonal.encoding, options_->stage, 0);
    if (!rest) return std::move(rest).error();
    auto restShape = loader->toRecords(*rest, rest->shape, 4, 0u, "mesh2splat.zonalRestShape");
    if (!restShape) return std::move(restShape).error();
    const bool carried = !zonal.xforms.empty() && influences_.valid();
    if (!carried) {
        return std::move(*restShape);
    }
    auto skinner = scene::SplatSkinner::create(*library_);
    if (!skinner) return std::move(skinner).error();
    auto influences = loader->keptOnly(*rest, influences_, 8, "mesh2splat.zonalInfluences");
    if (!influences) return std::move(influences).error();
    std::optional<gpu::Buffer> gradients;
    if (gradients_.valid()) {
        auto kept = loader->keptOnly(*rest, gradients_, 3, "mesh2splat.zonalGradients");
        if (!kept) return std::move(kept).error();
        gradients = std::move(*kept);
    }
    auto xforms = gpu::Buffer::fromSpan<float>(device, zonal.xforms, "mesh2splat.zonalXforms");
    if (!xforms) return std::move(xforms).error();
    gpu::BufferDesc desc;
    desc.bytes = uint64_t{rest->count} * 16;
    desc.elementBytes = 16;
    desc.label = "mesh2splat.zonalPosedPositions";
    auto positions = gpu::Buffer::create(device, desc);
    if (!positions) return std::move(positions).error();
    desc.elementBytes = 4;
    desc.label = "mesh2splat.zonalPosedShape";
    auto shape = gpu::Buffer::create(device, desc);
    if (!shape) return std::move(shape).error();
    {
        scene::SplatSkinInput input;
        input.rest = &*rest;
        input.influences = &*influences;
        input.perSplat = 4;
        input.weightGradients = gradients ? &*gradients : nullptr;
        input.skinningXforms = &*xforms;
        input.geomBindTransform = zonal.geomBind;
        gpu::CommandBatch batch(device);
        ATHENEA_TRY(skinner->skin(batch, input, *positions, *shape));
        ATHENEA_TRY(batch.submit(true));
    }
    // A record each again; a record validation dropped reads as a NaN.
    constexpr uint32_t kDropped = 0x7FC00000u;
    auto restPositions = loader->toRecords(*rest, rest->positions, 4, kDropped, "mesh2splat.zonalRestPositions");
    if (!restPositions) return std::move(restPositions).error();
    auto posedPositions = loader->toRecords(*rest, *positions, 4, kDropped, "mesh2splat.zonalPosedPositions");
    if (!posedPositions) return std::move(posedPositions).error();
    auto posedShape = loader->toRecords(*rest, *shape, 4, 0u, "mesh2splat.zonalPosedShape");
    if (!posedShape) return std::move(posedShape).error();
    auto none = counter();
    if (!none) return std::move(none).error();
    gpu::CommandBatch batch(device);
    zonalPoseRays_.dispatch(batch, {count_, 1, 1}, [&](rhi::ShaderCursor cursor) {
        cursor["restPositions"].setBinding(restPositions->rhi());
        cursor["posedPositions"].setBinding(posedPositions->rhi());
        cursor["restShape"].setBinding(restShape->rhi());
        cursor["frames"].setBinding(posedShape->rhi());
        cursor["rays"].setBinding(rays_.rhi());
        // Declared by the module and not read here.
        cursor["direct"].setBinding(none->rhi());
        cursor["bitsIn"].setBinding(none->rhi());
        cursor["picture"].setBinding(none->rhi());
        cursor["zonal"].setBinding(none->rhi());
        cursor["bitsOut"].setBinding(none->rhi());
        cursor["io"]["count"].setData(count_);
        cursor["io"]["width"].setData(uint32_t{1});
        cursor["io"]["stride"].setData(uint32_t{1});
    });
    ATHENEA_TRY(batch.submit(true));
    cli::out("mesh2splat: the cloud and the stage's skeletons held at the bind pose (%u gaussians, %zu joints) "
                "for the transfer's bake\n",
                rest->count, zonal.xforms.size() / 16);
    return std::move(*posedShape);
}

/// THE FIT, AS AN AOFX EFFECT: the bake packed into the picture the effect
/// reads, its answer unpacked into the ten floats and two words a gaussian
/// the file keeps, and the error it measured said.
Result<void> Converter::fitZonal(const ZonalTransfer& zonal, const gpu::Buffer& frames, const gpu::Buffer& directs,
                                 const gpu::Buffer& bits, std::vector<float>& zonalOut,
                                 std::vector<int32_t>& shadowBits) {
    gpu::Device& device = library_->device();
    const auto started = std::chrono::steady_clock::now();
    auto picture = image::Image::create(pictureFor(uint64_t{count_} * 4));
    if (!picture) return std::move(picture).error();
    auto view = viewOf(*context_, *picture, "mesh2splat.zonalTransfer");
    if (!view) return std::move(view).error();
    gpu::BufferDesc desc;
    desc.bytes = uint64_t{count_} * 10 * 4;
    desc.elementBytes = 4;
    desc.label = "mesh2splat.transferZonal";
    auto values = gpu::Buffer::create(device, desc);
    if (!values) return std::move(values).error();
    desc.bytes = uint64_t{count_} * 2 * 4;
    desc.label = "mesh2splat.zonalBits";
    auto localBits = gpu::Buffer::create(device, desc);
    if (!localBits) return std::move(localBits).error();
    auto none = counter();
    if (!none) return std::move(none).error();
    const auto bind = [&](rhi::ShaderCursor cursor, const gpu::Buffer& into, const image::ImagePtr& image) {
        cursor["direct"].setBinding(directs.rhi());
        cursor["bitsIn"].setBinding(bits.rhi());
        cursor["frames"].setBinding(frames.rhi());
        cursor["restPositions"].setBinding(none->rhi());
        cursor["posedPositions"].setBinding(none->rhi());
        cursor["restShape"].setBinding(none->rhi());
        cursor["rays"].setBinding(none->rhi());
        cursor["picture"].setBinding(into.rhi());
        cursor["zonal"].setBinding(values->rhi());
        cursor["bitsOut"].setBinding(localBits->rhi());
        cursor["io"]["count"].setData(count_);
        cursor["io"]["width"].setData(static_cast<uint32_t>(image->bounds().width()));
        cursor["io"]["stride"].setData(static_cast<uint32_t>(image->stride()));
    };
    {
        gpu::CommandBatch batch(device);
        zonalPack_.dispatch(batch, {count_, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *view, *picture); });
        ATHENEA_TRY(batch.submit(true));
        // Written on the device: the host must not hand the effect the copy
        // it holds.
        (*picture)->deviceWrote();
    }
    aofx_host::EffectJob job;
    job.bounds = pictureFor(uint64_t{count_} * 3);
    job.instance = "athenea/mesh2splat/transferzonal";
    job.inputs.push_back({"Transfer", *picture});
    job.params.push_back(aofx::ParamValue{"count", {static_cast<double>(count_)}, {}});
    job.params.push_back(aofx::ParamValue{"lobes", {static_cast<double>(zonal.lobes)}, {}});
    job.params.push_back(aofx::ParamValue{"rebin", {1.0}, {}});
    auto rendered = aofx_host::renderEffect(*context_, *zonal.effect, job);
    if (!rendered) return std::move(rendered).error();
    const std::vector<float>* said = (*rendered)->attached("fitted");
    if (said == nullptr || said->size() < 49) {
        return Error(ErrorCode::DeviceFailure, "the splat transfer zonal fit did not say what it fitted");
    }
    auto answer = viewOf(*context_, *rendered, "mesh2splat.zonalFitted");
    if (!answer) return std::move(answer).error();
    {
        gpu::CommandBatch batch(device);
        zonalUnpack_.dispatch(batch, {count_, 1, 1}, [&](rhi::ShaderCursor c) { bind(c, *answer, *rendered); });
        ATHENEA_TRY(batch.submit(true));
    }
    zonalOut.resize(size_t{count_} * 10);
    shadowBits.resize(size_t{count_} * 2);
    ATHENEA_TRY(values->read(device, 0, zonalOut.size() * sizeof(float), zonalOut.data()));
    ATHENEA_TRY(localBits->read(device, 0, shadowBits.size() * sizeof(int32_t), shadowBits.data()));
    // THE ERROR AGAINST THE NINE HARMONICS, from the effect's histogram: the
    // relative L2 distance between the lobes and the bake's own nine (over
    // the sphere, which is the distance of the coefficients), by quarter
    // octave from 2^-10. A percentile is the upper edge of its bucket.
    const auto fitted = static_cast<uint64_t>((*said)[0]);
    const auto percentile = [&](double fraction) {
        uint64_t seen = 0;
        for (uint32_t b = 0; b < 48; ++b) {
            seen += static_cast<uint64_t>((*said)[1 + b]);
            if (fitted > 0 && static_cast<double>(seen) >= fraction * static_cast<double>(fitted)) {
                return std::exp2((static_cast<double>(b) - 40.0 + 1.0) / 4.0);
            }
        }
        return std::exp2((47.0 - 40.0 + 1.0) / 4.0);
    };
    const double took =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    cli::out("mesh2splat: transfer kept as %u zonal lobe%s in each gaussian's frame for %llu gaussians in %.0f ms; "
                "relative error against the nine harmonics: median %.3g, p90 %.3g, p99 %.3g\n",
                zonal.lobes, zonal.lobes == 1 ? "" : "s", static_cast<unsigned long long>(fitted), took,
                percentile(0.5), percentile(0.9), percentile(0.99));
    return ok();
}

}   // namespace

void addMesh2Splat(CLI::App& app) {
    auto o = std::make_shared<Options>();
    auto* cmd = app.add_subcommand(
        "mesh2splat",
        "convert a USD stage of meshes into gaussian splats; based on mesh2splat "
        "(Electronic Arts, BSD-3-Clause+)");
    cmd->add_option("stage", o->stage, ".usd / .usda / .usdc holding meshes")->required();
    cmd->add_option("-o,--output", o->output,
                    "the ParticleField stage to write (.usda, .usdc, .usd), or a .athc with levels of detail");
    cmd->add_option("--prim", o->prim, "only meshes at or under this prim path");
    cmd->add_option("--hide", o->hidden, "a prim to leave out with all beneath it, as if invisible (repeatable)");
    cmd->add_option("--thin-glass", o->thinGlass,
                    "a material (prim path or name) whose glass is one sheet though it does not say so -- a "
                    "windscreen modelled as a single surface with a solid glass on it: converted thin-walled, "
                    "so what stands behind it shows through (repeatable; the conversion already reads a sheet "
                    "or a slab from the mesh, so this overrides)");
    cmd->add_option("--solid-glass", o->solidGlass,
                    "a material (prim path or name) whose glass is solid whatever its mesh looks like: the "
                    "override the other way (repeatable)");
    cmd->add_option("--lod-levels", o->lodLevels,
                    "levels of detail: the conversion again at half the resolution each time, each level a "
                    "stage beside the output and the output one that draws them as one cloud (1: none)");
    cmd->add_option("--resolution", o->resolution,
                    "cells across the longest side of the box the density is measured over: the whole "
                    "model's, or each mesh's own with --density per-mesh");
    cmd->add_option("--density", o->density,
                    "per-model: one grid over the converted set, so a small part beside a large one is "
                    "sparse; per-mesh: each mesh's own box, the cell held between --cell-min and --cell-max");
    cmd->add_option("--cell-min", o->cellMin,
                    "no cell finer than this many world units (per-mesh: 0 is an eighth of the model's "
                    "cell; per-model: 0 is no bound)");
    cmd->add_option("--cell-max", o->cellMax,
                    "no cell coarser than this many world units (per-mesh: 0 is the model's cell, so "
                    "nothing is coarser than per-model; per-model: 0 is no bound). The same number "
                    "for both is one cell for the whole stage");
    cmd->add_option("--max-splats", o->maxSplats,
                    "the budget, over the whole stage, shared in proportion to what each mesh wants");
    cmd->add_option("--cell-from-camera", o->cellFromCamera,
                    "a camera prim: each mesh's cell is what one pixel of it covers where the mesh is "
                    "nearest to it, bounded by --cell-min and --cell-max (replaces --density)");
    cmd->add_option("--camera-pixels", o->cameraPixels, "--cell-from-camera: pixels across the camera's image")
        ->check(CLI::Range(1u, 65536u));
    cmd->add_option("--refine-metal", o->refineMetal,
                    "a finer cell for a sharp reflector whose normal turns under one (metallic or specular, "
                    "base roughness under 0.2, no glass): auto (4), off, or the most it is made finer");
    cmd->add_option("--refine-glass", o->refineGlass,
                    "the same for a clear glass (transmitting, base roughness under 0.2) whose normal turns under "
                    "a cell: auto (4), off, or the most it is made finer");
    cmd->add_option("--refine-texture", o->refineTexture,
                    "a finer cell, down to two texels, where the albedo map moves across one: auto (4), off, "
                    "or the most it is made finer");
    cmd->add_option("--sigma", o->sigma,
                    "how wide a gaussian is against its cell; mesh2splat's own number is 0.65, which "
                    "leaves a traced surface 30% transparent");
    cmd->add_option("--flatness", o->flatness,
                    "the third size, as a fraction of the smaller of the other two; 0 makes every "
                    "gaussian a surfel, the disc of the other two (2D gaussian splatting)");
    cmd->add_option("--opacity", o->opacity,
                    "how much of what stands behind it the converted surface covers, multiplied into "
                    "the material's own opacity");
    cmd->add_option("--glass-opacity", o->minOpacity,
                    "how much of what stands behind it a fully transmitting solid still covers. Low is "
                    "a window -- you see what stands behind it -- and translucency is not that: the "
                    "light comes through scattered, so the body stays mostly there (default: 1 on a stage "
                    "lit by domes alone, 0.6 where a lamp or a sun stands)");
    cmd->add_option("--opacity-cut", o->opacityCut,
                    "a material whose opacity is a map with no threshold of its own: below this the "
                    "surface is not there and no gaussian is written, so the budget goes where the "
                    "surface is; above it the surface covers what the map reads. It is what makes a "
                    "feather a feather and not the card it is drawn on");
    cmd->add_option("--max-cells", o->maxCells, "most cells one triangle may walk");
    cmd->add_option("--texture-size", o->textureSize,
                    "read maps no larger than this (0: their own size). A map is a float4 picture "
                    "on the device, so a 4k one is 268 MB and a stage with a few does not fit");
    cmd->add_flag("--no-textures", o->noTextures, "ignore the maps; materials keep their constant values");
    cmd->add_flag("--normal-map-turns", o->normalMapTurns,
                  "orient each gaussian by the normal map rather than the surface");
    cmd->add_flag("--fibres", o->fibres,
                  "read linear BasisCurves as strands: each segment a chain of gaussians along it, with a "
                  "budget of its own (the surfaces share what --max-splats leaves)");
    cmd->add_option("--fibre-per-segment", o->fibrePerSegment, "--fibres: gaussians a segment (2)")
        ->check(CLI::Range(1, 8));
    cmd->add_option("--fibre-axial", o->fibreAxial,
                    "--fibres: a gaussian's deviation along the strand over the spacing between them "
                    "(default 0.5 for one a segment, 0.75 for more)")
        ->check(CLI::Range(0.05, 4.0));
    cmd->add_flag("--fibre-plain-bake", o->fibrePlainBake,
                  "--fibres: bake each fibre as a surface facing its own normal, from its centre, rather than "
                  "turning that normal about the tangent (for comparison)");
    cmd->add_option("--fibre-opacity", o->fibreOpacity,
                    "--fibres: a gaussian's peak opacity; its deviation across is width / (this sqrt(2 pi)), "
                    "so what it covers is the strand's width (1)")
        ->check(CLI::Range(0.01, 1.0));
    cmd->add_flag("--budget-in-order", o->budgetInOrder,
                  "where no cell fits --max-splats (the triangles smaller than a cell alone are over it), a "
                  "part keeps its first gaussians in mesh order instead of thinning its sub-cell triangles "
                  "across the whole part");
    cmd->add_option("--edge-reach", o->edgeReach,
                    "how far a gaussian may reach across an edge where its surface stops or folds, in its "
                    "sizes: held to its distance from the edge over this (0: not held)")
        ->check(CLI::Range(0.0, 8.0));
    cmd->add_flag("--no-displacement", o->noDisplacement,
                  "ignore the materials' displacement: every gaussian stands on the flat mesh");
    cmd->add_option("--displace-refine", o->displaceRefine,
                    "where the relief stretches a cell, split it into at most this many gaussians "
                    "along each axis")
        ->check(CLI::Range(1u, 64u));
    cmd->add_option("--simplify", o->simplify,
                    "where the surface is the same across a block of cells -- colour, metallic, roughness, "
                    "cut-out and normal each moving by no more than this -- make the block one gaussian of "
                    "its size (0: a gaussian a cell)")
        ->check(CLI::Range(0.0, 1.0));
    cmd->add_option("--simplify-levels", o->simplifyLevels,
                    "the largest block --simplify may merge is 2^this cells a side")
        ->check(CLI::Range(1u, 5u));
    cmd->add_flag("!--no-camera", o->addCamera, "do not add a camera framing the cloud");
    cmd->add_flag("!--no-bake", o->bake,
                  "do not bake: carry the material instead and let the scene's lights relight the "
                  "cloud every frame. Cheaper to convert, and the cloud can then be put under other "
                  "light; what it loses is the bounce, the shadows and the exactness");
    cmd->add_flag("--transfer", o->transfer,
                  "bake how much of an environment reaches each gaussian instead of the light itself, "
                  "so the cloud can be lit by any sky (excludes the radiance bake)");
    cmd->add_flag("--shadow-catcher", o->shadowCatcher,
                  "convert the shadow --prim casts on its ground instead of --prim itself: a layer of gaussians "
                  "on the ground under and around it, baked as a transfer (the object and the ground are what "
                  "its rays meet) and drawn black, covering what the object takes of the light");
    cmd->add_flag("--light-catcher", o->lightCatcher,
                  "convert the light the stage's lamps throw on --prim's ground instead of --prim itself: the "
                  "same patch, reaching --light-reach ahead and behind, baked as the radiance it sends out and "
                  "drawn added over whatever is behind it");
    cmd->add_option("--light-reach", o->lightReach,
                    "--light-catcher: how far past the object's ends, along its longer axis, the patch reaches, in "
                    "its lengths");
    cmd->add_option("--catcher-ground", o->catcherGround,
                    "--shadow-catcher, --light-catcher: the ground prim (found by itself: the largest flat mesh outside --prim "
                    "whose top is at its bottom)");
    cmd->add_option("--catcher-margin", o->catcherMargin,
                    "--shadow-catcher, --light-catcher: how far past the object's footprint the catcher reaches, in its heights");
    cmd->add_option("--catcher-reach", o->catcherReach,
                    "--shadow-catcher: how far past the object's footprint a ring of cells twice the catcher's "
                    "reaches, in its heights, for a low light's long shadow (0, or no more than "
                    "--catcher-margin: none)");
    cmd->add_option("--catcher-cell", o->catcherCell,
                    "--shadow-catcher, --light-catcher: the catcher's cell, world units (0: a hundredth of the "
                    "object's height; a thirtieth for a light catcher)");
    cmd->add_option("--validate", o->validate,
                    "measure the conversion material by material against the stage path traced, into this "
                    "directory: a table (validate.json) and GT, mesh and cloud side by side for each");
    cmd->add_option("--validate-camera", o->validateCamera,
                    "--validate: the camera (default: --cell-from-camera, else the stage's first)");
    cmd->add_option("--validate-size", o->validateSize, "--validate: W H of the frames")->expected(2);
    cmd->add_option("--validate-paths", o->validatePaths, "--validate: paths a pixel the GT holds");
    cmd->add_option("--validate-bounces", o->validateBounces, "--validate: bounces of the GT's paths");
    cmd->add_option("--validate-sky", o->validateSky,
                    "--validate: draw every frame under another sky, 'white' or an image file, with the stage's "
                    "other lights off");
    cmd->add_option("--validate-material", o->validateMaterials,
                    "--validate: only this material, by prim path or name (repeatable)");
    cmd->add_option("--transfer-degree", o->transferDegree,
                    "--transfer: the harmonics' degree, 3 (16 coefficients direct, 48 indirect) or 2 (9 and 27, "
                    "the first transfer's)")
        ->check(CLI::IsMember({2u, 3u}));
    CLI::Option* cellsAsked = cmd->add_option("--transfer-cells", o->transferCells,
                    "--transfer: cells a side of the grid of open directions over the whole sphere, 16 or 32; "
                    "0 keeps the first transfer's 8 x 8 over the half a gaussian faces")
        ->check(CLI::IsMember({0u, 16u, 32u}));
    cmd->add_option("--transfer-slice", o->transferSlice,
                    "--transfer: gaussians baked at a time (0: as memory allows; a million where the bounced "
                    "halves are filtered)");
    cmd->add_option("--subsurface-grid", o->subsurfaceGrid,
                    "--transfer: cells a side of the grid a part whose material scatters inside (subsurface) is "
                    "diffused on; 0 leaves its transfer a diffuse one");
    cmd->add_option("--subsurface-sweeps", o->subsurfaceSweeps,
                    "--transfer: red-black sweeps of the subsurface solve");
    cmd->add_option("--specular-filter", o->specularFilter,
                    "how much the turn of the surface under a gaussian widens its roughness and its coat's, "
                    "so a reflection off a curved strip is the mean over the gaussian rather than a bead as "
                    "wide as it (0 off; default 1 with --transfer, 0 otherwise)")
        ->check(CLI::Range(-1.0, 4.0));
    cmd->add_option("--transfer-lobes", o->transferLobes,
                    "--transfer: keep it as this many zonal lobes in each gaussian's own frame, which turn "
                    "with the gaussian, rather than nine harmonics in the world (0: two for --skinned, "
                    "nine harmonics otherwise)")
        ->check(CLI::Range(0u, 2u));
    cmd->add_flag("!--no-indirect", o->indirect,
                  "--transfer: leave out the interreflection, which costs no bake time and 27 floats a "
                  "gaussian to keep");
    cmd->add_option("--bake-samples", o->bakeSamples, "paths a gaussian the bake traces");
    cmd->add_option("--bake-bounces", o->bakeBounces, "bounces after the first hit, in the bake");
    cmd->add_option("--bake-extra", o->bakeExtra,
                    "adaptive: paths a gaussian on average added after the first pass, shared out by "
                    "sqrt(relative variance / cost)");
    cmd->add_option("--bake-bounce-cache", o->bakeBounceCache,
                    "adaptive passes end a bounce in what the first pass found: cells a side of the cube that "
                    "holds it (0: every bounce traced)")
        ->check(CLI::Range(0u, 256u));
    cmd->add_flag("--bake-trace-first-pass", o->bakeTraceFirstPass,
                  "--bake-bounce-cache: trace every bounce of the whole first pass; without it only its first "
                  "sixteenth is (four paths at least), and the rest end in the cache gathered from that");
    cmd->add_option("--bake-band-shrink", o->bakeBandShrink,
                    "the harmonics above the first are shrunk where the paths do not tell them from their noise: "
                    "how many times that noise a band is held against (0: every band kept as fitted)")
        ->check(CLI::Range(0.0, 16.0));
    cmd->add_option("--bake-pass-samples", o->bakePassSamples, "paths a gaussian in each adaptive pass")
        ->check(CLI::Range(1u, 4096u));
    cmd->add_option("--bake-filter", o->bakeFilter,
                    "a-trous passes of the splat bake filter over the bake's indirect light (0: none); "
                    "the direct light, which holds the shadows, is never filtered")
        ->check(CLI::Range(0u, 8u));
    cmd->add_option("--bake-filter-luminance", o->bakeFilterLuminance,
                    "the filter's edge: a neighbour whose indirect light differs by this many standard "
                    "deviations counts e^-1 as much");
    cmd->add_flag("--bake-filter-indirect-only", o->bakeFilterIndirectOnly,
                  "filter the indirect light alone and leave the direct as traced (by default the whole "
                  "light is filtered, weighed by its own noise, which keeps a shadow's edge)");
    cmd->add_option("--bake-degree", o->bakeDegree,
                    "harmonics the bake fits, 0 to 3: 0 is one colour a gaussian and cannot hold a "
                    "reflection, and each degree costs a pass over the paths");
    cmd->add_option("--device-mb", o->deviceMb,
                    "the device pool's ceiling in MB on unified memory; the maps and the conversion's other "
                    "pictures take half of it (a discrete card takes three quarters of what is free when that is "
                    "more)");
    cmd->add_option("--skip", o->skip,
                    "a prim not converted, with all beneath it, though the bake still sees it (unlike --hide) "
                    "(repeatable)");
    cmd->add_option("--detail", o->detail,
                    "PRIM=FACTOR: the meshes at or under PRIM take a cell FACTOR times finer than the rest when "
                    "the budget is shared (repeatable)");
    cmd->add_option("--bake-toward", o->bakeToward,
                    "X Y Z in the stage's world: bake what a camera standing there sees -- reflections too -- "
                    "as one colour a gaussian (degree 0), for a camera that only turns about that point")
        ->expected(3);
    cmd->add_option("--light-groups", o->lightGroups,
                    "emission groups (primvars:athenea:lightGroup) whose indirect light is baked, all in one pass, "
                    "as a layer each that a frame adds at the group's level (at most 8; comma-separated or "
                    "repeated)")
        ->delimiter(',');
    cmd->add_option("--bake-toward-radius", o->bakeTowardRadius,
                    "--bake-toward: the ball about the point the camera may stand in, world units");
    cmd->add_flag("--skinned", o->skinned,
                  "carry the skeleton: the gaussians are built in the bind pose and each keeps the "
                  "four joints that move it, so the cloud deforms with the rig instead of being one "
                  "pose. Forces --no-bake: a baked radiance does not turn with a limb (a --transfer does, "
                  "kept as zonal lobes in each gaussian's frame)");
    cmd->add_option("--range", o->range,
                    "START:END[:STEP] in time codes: the instants a skinned cloud keeps its "
                    "skeleton's transforms at. The stage's own range by default, a code a step");
    cmd->add_flag("--default-lights", o->defaultLights,
                  "bake under a dome and a sun in the session layer, for a stage that brings no "
                  "lights of its own (what athenea view offers)");
    cmd->add_option("--time", o->time,
                    "the USD time code the stage is read at: the pose that becomes gaussians, "
                    "and the instant the bake traces; a skinned transfer is traced at the bind pose");
    cmd->add_option("--path", o->paths, "extra AOFX bundle directories");
    cmd->callback([o, cellsAsked] {
        // A BAKE'S KERNEL, held to 128 registers a thread on CUDA unless
        // ATHENEA_CUDA_MAX_REGISTERS says otherwise: it bakes 5 to 14 % faster
        // so, where a frame's path tracing is the same or 5 % slower, so only
        // a conversion asks for it (docs/decisions.md, 30 Nov). Before the
        // device exists, which reads it once.
        if (platform::env("ATHENEA_CUDA_MAX_REGISTERS").empty()) {
            platform::setEnv("ATHENEA_CUDA_MAX_REGISTERS", "128");
        }
        if (o->density != "per-model" && o->density != "per-mesh") {
            cli::err("--density wants per-model or per-mesh, not '%s'\n", o->density.c_str());
            throw CLI::RuntimeError(1);
        }
        // FINER WHERE THE SURFACE ASKS: auto is at most four times finer,
        // off is not at all, a number is the most.
        const auto most = [](const std::string& said, const char* flag) {
            if (said == "auto") return 4.0;
            if (said == "off") return 1.0;
            char* end = nullptr;
            const double value = std::strtod(said.c_str(), &end);
            if (end == said.c_str() || *end != '\0' || !(value >= 1.0) || value > 16.0) {
                cli::err("%s wants auto, off, or how much finer at most (1 to 16), not '%s'\n", flag, said.c_str());
                throw CLI::RuntimeError(1);
            }
            return value;
        };
        o->refineMetalMost = most(o->refineMetal, "--refine-metal");
        o->refineTextureMost = most(o->refineTexture, "--refine-texture");
        o->refineGlassMost = most(o->refineGlass, "--refine-glass");
        // WHAT A .ATHC CAN CARRY: the gaussians -- position, opacity, sizes,
        // rotation, harmonics -- and the shading normal. It has no room for
        // a rig, a transfer, the material a relit cloud reflects with, the
        // matte's ids, a glass's index or the stage's up axis and unit, so a
        // conversion that needs one of the first two is refused rather than
        // written without it, and the rest is said.
        if (lod::isAthc(o->output)) {
            if (o->lodLevels > 1) {
                cli::err("a .athc builds its own levels of detail: drop --lod-levels\n");
                throw CLI::RuntimeError(1);
            }
            if (o->skinned || o->transfer) {
                cli::err("a .athc cannot carry %s: write a USD stage (.usda, .usdc, .usd)\n",
                             o->skinned ? "a skeleton (--skinned)" : "a transfer (--transfer)");
                throw CLI::RuntimeError(1);
            }
            cli::out("mesh2splat: a .athc keeps the gaussians and their shading normals; the metallic, "
                        "roughness and transmission a relit cloud reflects with, the Cryptomatte ids, the glass "
                        "index and the stage's up axis and unit stay out\n");
        }
        // THE SHADOW CATCHER: the stage again with a patch on the ground, and
        // that patch is what is converted -- as a transfer, at a cell of its
        // own -- the object staying in the stage as what the rays meet.
        // THE LIGHT CATCHER: the same patch, further along the object, baked
        // as the light it sends out rather than as a transfer -- the lamps'
        // light on the ground, which the frame adds.
        if (o->shadowCatcher && o->lightCatcher) {
            cli::err("--shadow-catcher and --light-catcher are two conversions: ask for one\n");
            throw CLI::RuntimeError(1);
        }
        if (o->shadowCatcher || o->lightCatcher) {
            if (o->prim.empty()) {
                cli::err("%s needs --prim: the object whose %s is caught\n",
                             o->lightCatcher ? "--light-catcher" : "--shadow-catcher",
                             o->lightCatcher ? "lamps' light" : "shadow");
                throw CLI::RuntimeError(1);
            }
            if (o->lightCatcher && o->transfer) {
                cli::err("--light-catcher bakes the light the ground sends out: drop --transfer\n");
                throw CLI::RuntimeError(1);
            }
            usd::ShadowCatcherOptions catcher;
            catcher.object = o->prim;
            catcher.ground = o->catcherGround;
            catcher.margin = o->catcherMargin;
            catcher.cell = o->catcherCell;
            if (o->shadowCatcher) {
                catcher.reach = o->catcherReach;
            }
            if (o->lightCatcher) {
                catcher.reachLong = o->lightReach;
                catcher.cellsPerHeight = 30.0;
                catcher.root = "AtheneaLightCatcher";
            }
            const std::filesystem::path out(o->output);
            const std::filesystem::path catcherStage =
                out.parent_path() / (out.stem().string() + "_catcher_stage.usda");
            auto made = usd::writeShadowCatcherStage(o->stage, catcher, catcherStage);
            if (!made) {
                cli::fail(made.error());
            }
            o->stage = made->stage.string();
            o->prim = made->prim;
            // A shadow is a transfer -- what the object takes of any sky --
            // and the lamps' light is light, baked as it stands.
            o->transfer = o->shadowCatcher;
            o->bake = o->bake || o->lightCatcher;
            // A sun's shadow edge under a bumper is narrower than 16 x 16
            // cells (11 degrees): a shadow catcher takes 32 x 32 unless told.
            if (o->shadowCatcher && cellsAsked->count() == 0) {
                o->transferCells = 32;
            }
            o->density = "per-mesh";
            o->cellFromCamera.clear();
            const double cell = made->cell;
            o->cellMin = cell;
            o->cellMax = cell;
            // A ring: each mesh's cell is its longest side over the
            // resolution, held between the two -- the ring's own, and the
            // patch's held up to its cell.
            if (made->ringCell > 0.0) {
                o->cellMax = made->ringCell;
                o->resolution = static_cast<uint32_t>(std::ceil(made->ringAcross / made->ringCell));
            }
            cli::out("mesh2splat: the %s catcher of %s on %s, a cell of %.4g\n",
                        o->lightCatcher ? "light" : "shadow", catcher.object.c_str(), made->ground.c_str(), cell);
        }
        gpu_host::ContextDesc desc;
        desc.budgetBytes = size_t{o->deviceMb} << 20;
        gpu_host::Context* context = gpu_host::installProcessContext(desc);
        if (context == nullptr || context->compute() == nullptr) {
            cli::err("no GPU compute device for AOFX kernels (gpe has no backend here)\n");
            throw CLI::RuntimeError(1);
        }
        gpu::ShaderLibrary library(context->deviceShared());

        aofx_host::EffectRegistry registry;
        for (const std::string& path : o->paths) {
            registry.addSearchPath(path);
        }
        // Beside the executable, as a release lays it out, before the build tree's.
        registry.addSearchPath(athenea::platform::executableDir() / ".." / "aofx");
#ifdef ATHENEA_AOFX_BUNDLE_DIR
        registry.addSearchPath(ATHENEA_AOFX_BUNDLE_DIR);
#endif
        registry.scan(context);
        aofx::Effect* effect = registry.find("rt.sparrow.aofx.mesh2splat");
        if (effect == nullptr) {
            cli::err("no Mesh2Splat bundle on the AOFX search path (try `athenea aofx list`)\n");
            throw CLI::RuntimeError(1);
        }
        // The filter a bake's indirect light goes through, where it is asked
        // for: missing, it is a conversion that cannot be what was asked.
        aofx::Effect* filter = nullptr;
        // A TX transfer's bounced halves go through it too (a first transfer,
        // --transfer-cells 0, is kept as it was).
        if (((o->bake && !o->transfer) || (o->transfer && o->transferCells > 0)) && o->bakeFilter > 0) {
            filter = registry.find("rt.sparrow.aofx.splatbakefilter");
            if (filter == nullptr) {
                cli::err("no SplatBakeFilter bundle on the AOFX search path (try `athenea aofx "
                                     "list`), and --bake-filter asks for it\n");
                throw CLI::RuntimeError(1);
            }
        }

        // THE ZONAL FIT a transfer goes through where it is kept as lobes in
        // each gaussian's frame: asked for, or a skeleton carries the cloud.
        const uint32_t lobes = !o->transfer ? 0u : o->transferLobes > 0 ? o->transferLobes : o->skinned ? 2u : 0u;
        aofx::Effect* zonalFit = nullptr;
        if (lobes > 0) {
            zonalFit = registry.find("rt.sparrow.aofx.splattransferzonal");
            if (zonalFit == nullptr) {
                cli::err("no SplatTransferZonal bundle on the AOFX search path (try `athenea aofx "
                                     "list`), and a transfer kept as zonal lobes needs it\n");
                throw CLI::RuntimeError(1);
            }
            if (o->indirect) {
                cli::out("mesh2splat: a zonal transfer keeps the direct half alone; the indirect one stays in "
                            "the world and would not turn with the gaussian\n");
            }
        }

        // The groups' layers are light in the world, at the gaussians where
        // the bake found them: a cloud a skeleton moves would carry them off.
        if (!o->lightGroups.empty()) {
            if (o->skinned) {
                cli::err("mesh2splat: --light-groups bakes light where the gaussians stand, which a skeleton "
                         "would move them out of; not with --skinned\n");
                throw CLI::RuntimeError(1);
            }
            if (o->lightGroups.size() > 8) {
                cli::err("mesh2splat: --light-groups: %zu groups; at most 8 in one pass\n", o->lightGroups.size());
                throw CLI::RuntimeError(1);
            }
        }

        // Everything that touches the device happens on the host's own GPU
        // thread, because that is the thread the AOFX host renders on and a
        // device with two callers is the one bug this whole interface exists
        // to prevent. `run` is re-entrant from that thread, so `renderEffect`
        // asking for it again inside this costs nothing.
        // LEVELS OF DETAIL: the same conversion at the resolution asked for,
        // then at half of it, and so on, each level a stage of its own beside
        // the output, and the output a stage that draws them as one cloud
        // (usd::writeLodAssembly). A cloud a skeleton carries cannot be
        // merged into coarser cells -- a cell that took wing and body would
        // not know which to move with -- but it can be converted again.
        // THE CONVERSION, as asked: once, or (--validate) once a material.
        uint32_t written = 0;
        const auto runConversion = [&]() {
        const uint32_t lodLevels = std::max(o->lodLevels, 1u);
        const std::string assemblyPath = o->output;
        const uint32_t baseResolution = o->resolution;
        std::vector<usd::LodLevelFile> levelFiles;
        for (uint32_t level = 0; level < lodLevels; ++level) {
            if (cli::cancelRequested()) {
                cli::fail(Error(ErrorCode::Cancelled, "mesh2splat: cancelled"));
            }
            if (lodLevels > 1) {
                const std::filesystem::path out(assemblyPath);
                o->output = (out.parent_path() / (out.stem().string() + "_lod" + std::to_string(level) + ".usdc"))
                                .string();
                o->resolution = std::max(baseResolution >> level, 1u);
                // From a camera the resolution says nothing (mesh2splat_cells
                // takes the pixel), so a level's cell is the pixel this many
                // times wider: every level was the first before.
                o->lodCoarsen = static_cast<double>(uint64_t{1} << level);
            }
            double levelCell = 0.0;
            uint32_t count = 0;
            Result<void> inside = ok();
            const auto work = [&]() -> Result<void> {
                auto builder = geom::MeshBuilder::create(library);
                if (!builder) return std::move(builder).error();
                std::optional<PhaseTime> openPhase(std::in_place, "m2s.open");
                auto stage = usd::MeshStage::open(o->stage);
                if (!stage) return std::move(stage).error();
                usd::MeshStageOptions read;
                read.prim = o->prim;
            // THE SAME INSTANT FOR BOTH. The gaussians come from the mesh at this
            // time and the bake traces the scene at this time, so the rays stand
            // on the surface they were built from. They did not: the conversion
            // read the stage at its default time whatever `--time` said, and a
            // bake at any other instant put its rays where the mesh used to be.
            read.time = o->time;
            read.skinned = o->skinned;
            read.hidden = o->hidden;
            read.thinGlass = o->thinGlass;
            read.fibres = o->fibres;
            if (o->transfer) {
                // The two are different answers to the same question and the file
                // has room for one: a transfer keeps the geometry, a radiance
                // bake keeps one sky's light.
                o->bake = false;
            }
            if (o->bakeToward.size() == 3 && o->bakeDegree != 0) {
                // SEEN FROM ONE PLACE, ONE DIRECTION A GAUSSIAN: harmonics of
                // a direction that never changes are a colour.
                cli::out("mesh2splat: --bake-toward bakes one colour a gaussian (degree 0)\n");
                o->bakeDegree = 0;
            }
            if (o->skinned && o->transfer) {
                // A TRANSFER IN THE WORLD DOES NOT TURN WITH A LIMB, but one
                // kept as zonal lobes in each gaussian's own frame does: the
                // frame the skeleton gives the gaussian every frame takes the
                // lobes with it (proposal 014 B). What it holds is what the
                // pose at `--time` let through around each gaussian; what other
                // limbs cast on it in another pose it does not know.
                cli::out("mesh2splat: --skinned keeps its transfer as zonal lobes in each gaussian's frame\n");
            }
            if (o->skinned && o->bake) {
                // A BAKED RADIANCE DOES NOT TURN WITH A LIMB. What the harmonics
                // hold is the environment and the bounce -- the ground under a
                // paw is in them -- and carrying that up with the leg is the
                // mistake of rotating a lightmap. A cloud a skeleton moves is
                // relit every frame instead, which is right by construction.
                cli::out("mesh2splat: --skinned carries the material, not a bake\n");
                o->bake = false;
            }
                openPhase.reset();
                std::optional<PhaseTime> readPhase(std::in_place, "m2s.read");
                auto meshes = stage->read(*builder, read);
                readPhase.reset();
                if (!meshes) return std::move(meshes).error();

                Converter converter(*context, library, *o);
                { const PhaseTime phase("m2s.prepare");
                ATHENEA_TRY(converter.prepare());
                }
                { const PhaseTime phase("m2s.packMeshes");
                ATHENEA_TRY(converter.packMeshes(*meshes));
                }
                if (!o->cellFromCamera.empty()) {
                    auto camera = (*stage).camera(o->cellFromCamera, o->time);
                    if (!camera) return std::move(camera).error();
                    converter.setCamera(*camera, o->cameraPixels);
                    cli::out("mesh2splat: the cell is a pixel of %s, %u across%s\n", o->cellFromCamera.c_str(),
                                o->cameraPixels,
                                o->lodCoarsen > 1.0
                                    ? (", " + std::to_string(static_cast<int>(o->lodCoarsen)) +
                                       " pixels wide for this level of detail")
                                          .c_str()
                                    : "");
                }
                { const PhaseTime phase("m2s.loadTextures");
                ATHENEA_TRY(converter.loadTextures());
                }
                std::optional<PhaseTime> convertPhase(std::in_place, "m2s.convert");
                auto raw = converter.convert(*effect, *meshes);
                convertPhase.reset();
                if (!raw) return std::move(raw).error();
                count = raw->count;
                levelCell = converter.modelCell();

                // THE LIGHT THE MESH HAD, baked into the gaussians.
                //
                // A relit cloud carries the material and is lit again every
                // frame, which is an approximation: one sample a light, no
                // bounce, and a normal a splat never had. A bake asks the path
                // tracer instead -- the same stage, the same lights, the same
                // integrator -- and stores what it answers. What that costs is
                // the light: a baked cloud carries this scene's, and cannot be
                // put under another.
                usd::TransferArrays transferred;
                if (o->transfer) {
                    // WHAT AN ENVIRONMENT PUTS ON EACH GAUSSIAN, rather than what
                    // this one did. The colours stay the material's albedo and
                    // the frame lights them with whatever sky it has, so the same
                    // file is right under every HDRI rather than under one.
                    //
                    // As zonal lobes in each gaussian's own frame where they are
                    // asked for or where a skeleton turns the gaussians; then
                    // a skinned cloud is traced at its bind pose, the stage's
                    // skeletons held there for the bake.
                    std::optional<ZonalTransfer> zonal;
                    if (lobes > 0) {
                        zonal.emplace();
                        zonal->effect = zonalFit;
                        zonal->lobes = lobes;
                        zonal->encoding = raw->encoding;
                        if (o->skinned) {
                            for (const usd::StageMesh& one : *meshes) {
                                if (!one.skinning.bound) {
                                    continue;
                                }
                                // Traced at the bind pose (StageRenderer::holdBindPose),
                                // where every joint's skinning transform is the
                                // identity.
                                auto joints = (*stage).joints(one.skinning.skeleton);
                                if (!joints) return std::move(joints).error();
                                zonal->xforms.assign(joints->size() * 16, 0.0F);
                                for (size_t j = 0; j < joints->size(); ++j) {
                                    for (size_t d = 0; d < 4; ++d) {
                                        zonal->xforms[j * 16 + d * 5] = 1.0F;
                                    }
                                }
                                zonal->geomBind = one.skinning.geomBindTransform;
                                break;
                            }
                        }
                    }
                    ATHENEA_TRY(converter.transfer(o->stage, o->time, o->bakeSamples + o->bakeExtra, o->bakeBounces,
                                                   o->indirect, o->transferCells, o->transferDegree, filter,
                                                   zonal ? &*zonal : nullptr, transferred));
                } else if (o->bake) {
                    usd::BakeOptions bake;
                    bake.samples = o->bakeSamples;
                    bake.bounces = o->bakeBounces;
                    bake.degree = std::min(o->bakeDegree, 3u);
                    bake.extraSamples = o->bakeExtra;
                    bake.passSamples = o->bakePassSamples;
                    bake.bounceCache = o->bakeBounceCache;
                    bake.bounceLead = !o->bakeTraceFirstPass;
                    bake.allotByCells = true;
                    bake.bandShrink = static_cast<float>(o->bakeBandShrink);
                    if (o->bakeToward.size() == 3) {
                        bake.toward = true;
                        bake.towardPoint = {o->bakeToward[0], o->bakeToward[1], o->bakeToward[2]};
                        bake.towardRadius = std::max(o->bakeTowardRadius, 0.0F);
                    }
                    { const PhaseTime phase("m2s.bake");
                    ATHENEA_TRY(converter.bake(o->stage, o->time, bake, o->defaultLights, filter));
                    }
                }

                // THE EMISSION GROUPS' INDIRECT LIGHT, a layer a group: what
                // the frame does not compute itself of a mesh light's, added
                // at the group's level (docs/decisions.md, stage E).
                std::vector<std::vector<float>> groupLayers;
                if (!o->lightGroups.empty()) {
                    ATHENEA_TRY(converter.bakeGroups(o->stage, o->time, o->lightGroups, o->bakeSamples + o->bakeExtra,
                                                     o->bakeBounces, groupLayers));
                }

                // THE RIG, WHEN THE CLOUD KEEPS ONE. Four joints a gaussian came
                // back with the records; what is gathered here is the joints'
                // own transforms at each instant of the range, which is the only
                // thing about an animated cloud that changes from frame to frame.
                usd::SplatSkinning rig;
                auto carriedBy = o->skinned ? converter.influences() : Result<std::vector<float>>(std::vector<float>{});
                if (!carriedBy) return std::move(carriedBy).error();
                if (o->skinned && !carriedBy->empty()) {
                    for (const usd::StageMesh& one : *meshes) {
                        if (one.skinning.bound) {
                            rig.skeleton = one.skinning.skeleton;
                            rig.jointNames = one.skinning.joints;
                            rig.geomBindTransform = one.skinning.geomBindTransform;
                            rig.joints = static_cast<uint32_t>(one.skinning.joints.size());
                            break;
                        }
                    }
                    rig.influences = std::move(*carriedBy);
                    auto slopes = converter.weightGradients();
                    if (!slopes) return std::move(slopes).error();
                    rig.weightGradients = std::move(*slopes);
                    const auto [begin, end] = (*stage).timeRange();
                    double from = begin;
                    double to = end;
                    double step = 1.0;
                    if (!o->range.empty()) {
                        if (std::sscanf(o->range.c_str(), "%lf:%lf:%lf", &from, &to, &step) < 2) {
                            return Error::make(ErrorCode::InvalidArgument,
                                               "'{}': --range wants START:END[:STEP]", o->range);
                        }
                    }
                    if (!(step > 0.0)) step = 1.0;
                    if (to < from) to = from;
                    for (double at = from; at <= to + 1e-9; at += step) {
                        rig.times.push_back(at);
                    }
                    auto moved = (*stage).skeletonTransforms(rig.skeleton, rig.times);
                    if (!moved) return std::move(moved).error();
                    rig.xforms = std::move(*moved);
                    rig.timeCodesPerSecond = (*stage).timeCodesPerSecond();
                    cli::out("mesh2splat: carried by %s, %u joints over %zu instants at %g fps\n",
                                rig.skeleton.c_str(), rig.joints, rig.times.size(),
                                rig.timeCodesPerSecond);
                }

                // A .ATHC: the cloud with its levels of detail, straight from
                // the device -- decoded into a cloud there (`CloudLoader`),
                // built into levels there (`LodBuilder`), and written as the
                // bytes they are. What it keeps is what a .athc has room
                // for: positions, shape, harmonics and shading normals.
                if (lod::isAthc(o->output)) {
                    auto loader = scene::CloudLoader::create(library);
                    if (!loader) return std::move(loader).error();
                    auto splats = loader->upload(raw->records, raw->count, raw->encoding, raw->source,
                                                 o->bake ? std::min(o->bakeDegree, 3u) : 0u);
                    if (!splats) return std::move(splats).error();
                    auto builder = lod::LodBuilder::create(library);
                    if (!builder) return std::move(builder).error();
                    auto built = builder->build(*splats);
                    if (!built) return std::move(built).error();
                    return platform::writeAtomically(o->output, [&](const std::filesystem::path& partial) {
                        return lod::writeAthc(library.device(), *built, partial);
                    });
                }

                usd::ExportOptions options;
                options.skinning = rig.valid() ? &rig : nullptr;
                options.maxDegree = o->bake ? std::min(o->bakeDegree, 3u) : 0;
                options.addCamera = o->addCamera;
                options.upAxis = (*stage).upAxis();
                options.metersPerUnit = (*stage).metersPerUnit();
                // Both baked and not, the cloud is relit -- what differs is what
                // its colours are. Baked, they are the light on the material's
                // body and the frame adds the polish; not baked, they are an
                // albedo and the frame lights them whole.
                // A cloud that carries harmonics carries the light whole, and a
                // frame adds nothing to it. One baked to a single colour has no
                // room for a reflection, so it keeps the material's body and the
                // frame puts the polish back. Not baked at all, the colours are an
                // albedo and the frame lights them.
                // What the cloud holds and what the frame adds. Baked, the cloud
                // carries the light on the material's body -- its harmonics say
                // how that light changes with the direction -- and the frame puts
                // the polish back, which is the one thing neither a colour nor
                // sixteen coefficients can hold: a reflection off a surface of
                // roughness 0.1 is far sharper than that. Not baked, the colours
                // are an albedo and the frame lights them whole.
                options.relight = true;
                // A transfer keeps the material's albedo and the geometry, so the
                // frame lights it whole; a radiance bake keeps the light on the
                // body and the frame adds only the polish.
                options.litBody = o->bake && !o->transfer;
                options.catcher = o->shadowCatcher;
                options.lightCatcher = o->lightCatcher;
                // A thickness of nothing: every gaussian a surfel, a disc.
                options.surfel = o->flatness == 0.0;
                // Light, all of it: the albedo, the transfer's and the bake's.
                options.linear = true;
                // The matte's ancestry, gaussian by gaussian, as the conversion
                // inherited it from the prims it read.
                options.cryptoObject = converter.cryptoIds();
                options.cryptoManifest = converter.cryptoManifest();
                // What the frame takes a sun's and a lamp's direct light down
                // by, for the prims whose transfer the subsurface solve redid.
                if (o->transfer && o->subsurfaceGrid > 0) {
                    options.subsurface = converter.subsurfaceTable();
                }
                // Where on its source each gaussian stands, which is the order
                // the cloud is in.
                auto sources = converter.sources();
                if (!sources) return std::move(sources).error();
                options.sources = &*sources;
                options.thinWalled = converter.thinWalled();
                options.closed = converter.closed();
                options.schlickMetal = converter.schlickMetal();
                options.materialRoughness = converter.materialRoughness();
                auto curvature = converter.curvature();
                if (!curvature) return std::move(curvature).error();
                options.curvature = *curvature;
                options.ior = converter.glassIor();
                options.transferDirect = transferred.direct;
                options.transferIndirect = transferred.bounced;
                options.transferReflected = transferred.reflected;
                options.transferCoefficients = transferred.coefficients;
                options.shadowBits = transferred.shadowBits;
                options.shadowWords = transferred.shadowWords;
                options.transferZonal = transferred.zonal;
                for (size_t g = 0; g < groupLayers.size(); ++g) {
                    options.lightLayers.emplace_back("emission:" + o->lightGroups[g], groupLayers[g]);
                }
                // WHOLE OR NOT AT ALL: under another name beside it, and
                // under its own only once it is complete, so a conversion
                // that fails leaves no stage of half a cloud behind.
                return platform::writeAtomically(o->output, [&](const std::filesystem::path& partial) {
                    const PhaseTime phase("m2s.write");
                    return usd::writeParticleFieldStage(library, *raw, partial, options);
                });
            };
            auto ran = context->run([&] {
                const PhaseTime phase("m2s.work");
                inside = work();
            });
            if (!ran) {
                cli::fail(ran.error());
            }
            if (!inside) {
                cli::fail(inside.error());
            }
            cli::out("mesh2splat: wrote %s (%u splats)\n", o->output.c_str(), count);
            levelFiles.push_back({o->output, levelCell});
            written = count;
        }
        if (lodLevels > 1) {
            o->output = assemblyPath;
            o->resolution = baseResolution;
            o->lodCoarsen = 1.0;
            if (auto made = platform::writeAtomically(assemblyPath,
                                                      [&](const std::filesystem::path& partial) {
                                                          return usd::writeLodAssembly(
                                                              partial, levelFiles,
                                                              std::filesystem::path(assemblyPath).stem().string());
                                                      });
                !made) {
                cli::fail(made.error());
            }
            cli::out("mesh2splat: wrote %s, %u levels of detail\n", assemblyPath.c_str(), lodLevels);
        }
        };
        if (o->validate.empty()) {
            runConversion();
            return;
        }
        // --validate: the same conversion once a material, measured against
        // the stage path traced (Mesh2SplatValidate.h).
        aofx::Effect* measure = registry.find("rt.sparrow.aofx.measure");
        if (measure == nullptr) {
            cli::err("no Measure bundle on the AOFX search path (try `athenea aofx list`), and "
                                 "--validate measures with it\n");
            throw CLI::RuntimeError(1);
        }
        ValidateJob job;
        job.stage = o->stage;
        job.directory = o->validate;
        job.camera = !o->validateCamera.empty() ? o->validateCamera : o->cellFromCamera;
        if (o->validateSize.size() == 2) {
            job.width = o->validateSize[0];
            job.height = o->validateSize[1];
        }
        job.gtPaths = o->validatePaths;
        job.gtBounces = o->validateBounces;
        job.time = o->time;
        job.prim = o->prim;
        job.hidden = o->hidden;
        job.materials = o->validateMaterials;
        job.sky = o->validateSky;
        o->lodLevels = 1;
        const std::vector<std::string> askedHidden = o->hidden;
        auto validated = validateConversion(
            job, *context, library, *measure,
            [&](const std::string& stage, const std::vector<std::string>& hidden,
                const std::string& output) -> Result<uint32_t> {
                const std::string askedStage = o->stage;
                o->stage = stage;
                o->hidden = hidden;
                o->output = output;
                runConversion();
                o->hidden = askedHidden;
                o->stage = askedStage;
                return written;
            });
        if (!validated) {
            cli::fail(validated.error());
        }
    });
}

}   // namespace athenea::cli
