// Copyright (c) 2026 jesus luque.
//
// One bounce of path tracing over the same visibility buffer the raster
// shading reads, so the two can be compared: the surface is rebuilt the same
// way (material_surface.slang), its material evaluated into the same lobe
// stack, and its direct light gathered the same way -- and then one indirect
// ray is traced from it, shaded where it lands, and weighed against the light
// it might have hit directly.
//
// What this shares with MaterialShading is deliberate: the difference between
// them is the bounce, so a converged frame of each must agree wherever the
// bounce contributes nothing. What it does not share is the accumulation: a
// path traced frame is a running mean over samples, and it says how many it
// has taken.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "athenea/core/Result.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/RayTracingKernel.h"
#include "athenea/render/Camera.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/technique/MaterialPrograms.h"
#include "athenea/technique/PathLimits.h"
#include "athenea/technique/Visibility.h"

namespace athenea::gpu {
class CommandBatch;
class ShaderLibrary;
}

namespace athenea::technique {

/// How a path traced frame is gathered.
struct PathSettings {
    uint32_t samples = 1;     ///< paths per pixel this call adds to the mean
    uint32_t bounces = 1;     ///< indirect bounces after the first hit
    uint32_t seed = 0;        ///< which samples these are: the frame's index
    bool     accumulate = false;   ///< add to what is there rather than replace it
    /// THE LIGHT GROUPS GATHER THE INDIRECT LIGHT OF THE EMISSION GROUPS ALONE
    /// (a bake's `--light-groups`): an emitter's light goes into its group only
    /// after a bounce -- the direct half is the frame's to draw live -- and no
    /// UsdLux light's goes into any.
    bool     groupsIndirect = false;
    /// Adaptive: a pixel whose mean's relative standard error has fallen
    /// below `errorTarget` after at least `minSamples` paths takes no more.
    /// The estimate is the pixel's own, from its luminance's second moment.
    bool     adaptive = false;
    float    errorTarget = 0.02F;
    uint32_t minSamples = 16;
    /// With no lights, light the first hit from the eye as the raster's
    /// shading does (what a host asks of a stage without lights).
    bool     headlight = false;
    /// Weigh next event estimation and the material's sampling of the lights
    /// by the power heuristic (false: next event estimation alone lights a
    /// surface, as before MIS; a comparison's other half).
    bool     mis = true;
    /// Roulette and the bounce limits by kind.
    PathLimits limits;
    /// Let next event estimation's shadow rays through glass whose
    /// transmission is a delta -- a thin wall, a smooth solid -- tinted by
    /// what each face lets through, and weigh the material's rays that reach
    /// a light through the same glass against them (`athenea:glassShadows`).
    /// False: glass stops a shadow ray, and a lamp behind its lens lights
    /// only what the material's rays find through it.
    bool     glassShadows = true;
    /// A vertex whose lobes include a delta -- a mirror, smooth glass, a thin
    /// wall's way through -- follows each of its delta directions to the first
    /// surface and adds every light but a dome it meets before it (a sphere,
    /// a disk, a rectangle, a cylinder, a distant light), at the lobe's
    /// weight times the chance of drawing that direction; the ray it draws
    /// leaves those lights out. The same mean, without the lamp a glass
    /// reflects drawn one path in twenty-five at twenty-five times its value.
    /// Not in bakes, nor through media.
    bool     smoothLightHits = true;
    /// The light through a solid glass a shadow ray passes (glass shadows on)
    /// is next event estimation's alone: its weight is one, and what the
    /// material's rays meet after leaving a rough vertex and then only
    /// through, in and off solid glass adds nothing. False: both count it, the
    /// shadow ray straight and the material's rays bent, the second weighed
    /// as if the way were straight -- at one, which counted it twice.
    bool     solidGlassOnce = true;
    /// How far a ray that crosses nothing leaves its surface, as a share of
    /// the position's distance from the origin (`athenea:rayMargin`): along the
    /// normal and along the ray, with a TMin as long. A thousandth lets light
    /// through the concave joins of a scene twenty metres across in
    /// centimetres (Sponza: bright lines where a wall meets its floor).
    float    rayMargin = 1.0e-3F;
    /// A path whose ray lands on glass past its first vertex is kept, and
    /// goes on in a dispatch of the kept paths alone (PathTracer.cpp, kKept):
    /// the same paths, a pixel's samples summed in another order. Off, every
    /// path goes on in its pixel's thread.
    bool     keepPaths = true;
    /// WHAT A BOUNCE MEETS, WHERE IT IS KNOWN ALREADY. A cube of `cacheSide`
    /// cells an axis from `cacheMin`, each `cacheCell` across: `sceneCache`
    /// holds a float4 a cell -- the light leaving the surfaces in it, and (a)
    /// over 0 where it holds any -- then `cachePlanes - 1` more planes of the
    /// same cells, the light of light groups 1.. alone. A path that reaches a
    /// surface in a cell that holds light, by a direction drawn from a broad
    /// lobe, takes that light and ends: the surface is not shaded, lit nor
    /// bounced off again. Null: every path goes its bounces. The buffer is
    /// copied into the tracer's own when `cacheRevision` changes.
    const gpu::Buffer*   sceneCache = nullptr;
    uint32_t             cacheSide = 0;
    uint32_t             cachePlanes = 0;
    std::array<float, 3> cacheMin{0.0F, 0.0F, 0.0F};
    float                cacheCell = 0.0F;
    /// The planes are six cubes, one a way a surface faces (a bake's bounce
    /// cache, athenea/usd/bake_cache): `cachePlanes` is then 6 and no group
    /// rides in them.
    bool                 cacheFacings = false;
    uint64_t             cacheRevision = 0;
    /// WHAT THE FRAME'S OWNER HOLDS ALREADY, A PIXEL (`athenea neural-scene
    /// shoot`): `held` is a float4 a pixel in the frame's own order, its w
    /// the view depth at which the owner has a surface there (0: none) and
    /// its rgb that surface's colour. A pixel whose first hit is within
    /// `heldTolerance` of that depth, as a share of it, takes the colour, is
    /// written as covered at the hit's depth, and traces no path: the frame
    /// says there what its owner knew. A first hit anywhere else -- something
    /// moved, came or went -- is traced as ever. Not with a lens, nor a bake.
    /// Copied into the tracer's own buffer when `heldRevision` changes.
    const gpu::Buffer*   held = nullptr;
    float                heldTolerance = 0.0F;
    uint64_t             heldRevision = 0;
    /// Trace through `MaterialFrame::bvh` even where the device has inline
    /// rays: the route a device without them takes, for a check that the two
    /// agree. Without a BVH in the frame it changes nothing.
    bool     computeBvh = false;
};

/// How much of a frame has converged, for the adaptive gate: pixels the
/// visibility buffer covers, and those of them that have stopped.
struct PathProgress {
    uint32_t covered = 0;
    uint32_t converged = 0;
};

/// What the denoiser wants beside the colour: the first hit's albedo and its
/// shading normal, in world space, as the material saw them. Written once a
/// frame, since they do not depend on the sample.
/// One buffer of two planes, the albedo's first, the normal's after it,
/// written by a kernel of their own before the paths.
/// And six planes after them of what the first hit is made of, for whoever
/// makes something of a frame other than a picture (render::Discovery):
/// `material` (the metal's share, the roughness, how much goes through),
/// `materialRow` (the row + 1, whether it is a sheet, its index), and where
/// the eye is let through `throughPosition` (the first surface behind that
/// lets nothing through, world, along the pixel's ray bent at every face;
/// w 0 where there is none), `throughTint` (what the faces crossed let
/// through between them), `transmissionColour` (what this surface lets
/// through one crossing, before Fresnel) and, last, the triangle's own normal
/// (world, facing the eye): where the surface lies, whatever a normal map says.
struct PathAux {
    static constexpr uint32_t kPlanes = 8;
    gpu::Buffer planes;   ///< float4 a pixel, kPlanes times: the lobes' directional albedo at the view direction, then the shading normal, unit, facing the eye, then the four above
    uint32_t    width = 0;
    uint32_t    height = 0;
    [[nodiscard]] bool valid() const noexcept { return planes.valid(); }
    /// Where the normal's plane starts, in float4 entries (and in bytes).
    [[nodiscard]] uint64_t normalOffset() const noexcept { return uint64_t{width} * height; }
    [[nodiscard]] uint64_t normalOffsetBytes() const noexcept { return normalOffset() * 16; }
    /// Where plane `plane` starts, in float4 entries.
    [[nodiscard]] uint64_t planeOffset(uint32_t plane) const noexcept { return uint64_t{plane} * width * height; }
};

/// Where a bake starts from: one ray a point, and the grid they are dispatched
/// over (the kernel indexes them as it indexes pixels).
struct BakePoints {
    const gpu::Buffer* rays = nullptr;   ///< 3 float4 a point: the point + how far off to start, the surface's normal, the gaussian's facing (w 1 where it has one, plus a quarter of the material's metalness: `bakeMetalness`)
    uint32_t           count = 0;
    /// Paths each point took in the passes before this one: its directions
    /// go on along its sequence, so passes add up to one pass of their sum.
    uint32_t           sampleBase = 0;
    uint32_t           width = 0;        ///< the grid; `count` <= width * height
    uint32_t           height = 0;
    /// How many spherical harmonics to fit: 1 is a colour alone, 4, 9 and 16
    /// are degrees 1 to 3. They come back one plane a coefficient, in
    /// `evaluateRest`'s order, the constant term first.
    uint32_t           coefficients = 1;
    /// MEASURE TRANSFER RATHER THAN RADIANCE: how much of an environment
    /// reaches each point -- visibility times the cosine, with the surface's
    /// own albedo taken as one -- so that a cloud can be lit by a sky it was
    /// never baked under. The planes then hold the indirect half in their rgb
    /// and the direct half in their alpha, and one plane more carries the
    /// coverage that a bake puts in every plane's alpha.
    bool               transfer = false;
    /// AND WHICH WAYS OUT ARE OPEN ON A FINER GRID, with `transfer`: 16 or
    /// 32 cells a side of an octahedral grid over the whole sphere, a plane of
    /// four words for every 128 cells after the coverage, where the old
    /// transfer (0) writes 8 x 8 over the half a point faces in one plane of
    /// two (task TX in docs/decisions.md).
    uint32_t           cellSide = 0;
    /// KEEP THE SUMS, THE DIRECT LIGHT APART FROM THE INDIRECT: no fit.
    /// `2 * coefficients + 3` planes come back -- the direct half's sum
    /// against each harmonic, the indirect half's, then (brightest rgb, the
    /// opacity summed), (sum and sum of squares of the direct luminance, the
    /// same of the indirect), (sum of their product, the steps the paths
    /// took, the paths) -- for a caller that adds passes together, filters
    /// the indirect half and fits once (`athenea/usd/bake_resolve`). Not
    /// with `transfer`.
    bool               split = false;
    /// AND READ THE MATERIAL BACK, with `transfer`: what the material is at
    /// each point's first vertex, averaged over its samples, in
    /// `kBakeMaterialPlanes` planes after everything else -- (base colour,
    /// the share of it a diffuse lobe gave), (roughness, metalness, the
    /// coat's roughness, 0), (emission, the samples), (the tint over the
    /// metal's or the specular's reflection, 0), (the subsurface's colour,
    /// the share of samples that met one), (its mean free path, 0) -- with
    /// -1 where the material had no such lobe
    /// (`athenea/material/material_sample`). What a conversion uses where an
    /// input is computed by a graph and a constant or a plain map cannot
    /// carry it.
    bool               material = false;
    /// SEEN FROM ONE PLACE (`mesh2splat --bake-toward`): every path of a
    /// gaussian that faces it looks from a point within `towardRadius` of
    /// `towardPoint` (world units), with the whole material -- its polish
    /// too -- so the colour is what a camera standing there sees, reflections
    /// and all. A gaussian facing away bakes its body over the hemisphere as
    /// usual.
    bool                 toward = false;
    std::array<float, 3> towardPoint{0.0F, 0.0F, 0.0F};
    float                towardRadius = 0.0F;
};

/// The planes a transfer that reads the material back writes after the rest.
inline constexpr uint32_t kBakeMaterialPlanes = 6;
[[nodiscard]] inline uint32_t bakeMaterialPlanes(bool transfer, bool material) noexcept {
    return transfer && material ? kBakeMaterialPlanes : 0u;
}
[[nodiscard]] inline uint32_t bakeMaterialPlanes(const BakePoints& bake) noexcept {
    return bakeMaterialPlanes(bake.transfer, bake.material);
}

/// THE CELLS A SIDE A TX TRANSFER'S GRID MAY HAVE: 16 or 32, or 0 for the
/// first transfer's 8 x 8.
[[nodiscard]] inline uint32_t transferCellSide(uint32_t asked) noexcept {
    return asked >= 32 ? 32u : asked >= 16 ? 16u : 0u;
}
/// Words a gaussian its open directions take: 2, 8 or 32.
[[nodiscard]] inline uint32_t transferCellWords(uint32_t cellSide) noexcept {
    const uint32_t side = transferCellSide(cellSide);
    return side == 0 ? 2u : side * side / 32u;
}
/// The reflected field a TX transfer keeps: sixteen rgb coefficients, a plane
/// each after the cells (docs/decisions.md, task TX, step 2).
inline constexpr uint32_t kTransferFieldPlanes = 16;
/// THE PLANES A TRANSFER WRITES AFTER ITS COEFFICIENTS: the coverage, then the
/// open directions -- one plane of two words, or a plane of four for every
/// 128 cells of a finer grid and then the reflected field's sixteen. None for
/// a bake that is not a transfer.
[[nodiscard]] inline uint32_t transferPlanes(bool transfer, uint32_t cellSide) noexcept {
    const uint32_t side = transferCellSide(cellSide);
    return !transfer ? 0u : side == 0 ? 2u : 1u + side * side / 128u + kTransferFieldPlanes;
}
[[nodiscard]] inline uint32_t transferPlanes(const BakePoints& bake) noexcept {
    return transferPlanes(bake.transfer, bake.cellSide);
}

class PathTracer {
public:
    [[nodiscard]] static Result<PathTracer> create(gpu::ShaderLibrary& library);

    /// The kernel is rebuilt when `programs` dispatches to a different set.
    [[nodiscard]] Result<void> setPrograms(const MaterialPrograms& programs);
    /// The same, for a frame with light groups (their buffers declared) or
    /// without; `trace` switches as the frame asks.
    [[nodiscard]] Result<void> setPrograms(const MaterialPrograms& programs, bool groups, bool volumes,
                                          bool splats = false, bool aux = false);

    /// Traces `settings.samples` paths a pixel into `out`, as a running mean
    /// over everything accumulated so far.
    /// `aux`, when given, receives the first hit's albedo and shading normal.
    [[nodiscard]] Result<void> trace(gpu::CommandBatch& batch, const VisibilityTargets& targets,
                                     const render::Projection& projection, const MaterialFrame& frame,
                                     const PathSettings& settings, render::RenderTargets& out,
                                     PathAux* aux = nullptr, const BakePoints* bake = nullptr);

    /// The same integrator, started from points instead of from a camera:
    /// `points.rays` holds three `float4` per point -- where the ray starts and
    /// how near it may hit, the normal it is sent down to find the surface,
    /// and which way the gaussian faces where that is not the surface's (w 1:
    /// a displaced one) -- and what comes back in
    /// `out.colour` is the radiance leaving that point along the ray it came
    /// from. Everything after the first vertex is the frame's own path: the
    /// same lights, the same shadows, the same bounces.
    ///
    /// What it is for: turning a mesh into gaussians that carry the light the
    /// mesh had (`athenea mesh2splat`), which is a conversion no relighting
    /// approximation can match -- it is the path tracer's own answer.
    [[nodiscard]] Result<void> bake(gpu::CommandBatch& batch, const VisibilityTargets& targets,
                                    const render::Projection& projection, const MaterialFrame& frame,
                                    const PathSettings& settings, const BakePoints& points,
                                    render::RenderTargets& out);

    /// How many paths a pixel the accumulation holds -- the frame's count;
    /// an adaptive pixel that stopped holds fewer.
    [[nodiscard]] uint32_t accumulated() const noexcept { return accumulated_; }

    /// Counts the frame's covered and converged pixels on the device and
    /// reads the two counters back. Meaningful after an adaptive trace.
    [[nodiscard]] Result<PathProgress> progress(const VisibilityTargets& targets);

    /// Forgets them, so the next trace starts the mean again.
    void restart() noexcept { accumulated_ = 0; }

    /// The accumulation as it stands, for a check that reads the moments: the
    /// sum of colour times opacity (float4 a pixel, its w the paths' opacity
    /// summed), and `moments`: the luminance's second moment as float bits, a
    /// pixel, then the adaptive stop flags, a pixel, in one buffer of words.
    [[nodiscard]] const gpu::Buffer& sum() const noexcept { return sum_; }
    [[nodiscard]] const gpu::Buffer& moments() const noexcept { return moments_; }
    [[nodiscard]] uint64_t doneOffset() const noexcept { return uint64_t{width_} * height_; }
    /// With light groups: where group `g`'s mean plane starts in `sum`, in
    /// float4 entries (its sum plane is at 1 + g planes; the means follow
    /// the sums).
    [[nodiscard]] uint64_t lightGroupMeanOffset(uint32_t g) const noexcept {
        const uint32_t groups = (sumPlanes_ - 1) / 2;
        return (uint64_t{1} + groups + g) * width_ * height_;
    }
    [[nodiscard]] uint32_t lightGroups() const noexcept { return (sumPlanes_ - 1) / 2; }

private:
    [[nodiscard]] Result<void> setGuides(const MaterialPrograms& programs);

    gpu::ShaderLibrary*               library_ = nullptr;
    gpu::Device*                      device_ = nullptr;
    std::optional<gpu::ComputeKernel> kernel_;
    /// The same kernel as a ray generation program, where the device traces
    /// only in a pipeline (CUDA: OptiX, and no inline RayQuery).
    std::optional<gpu::RayTracingKernel> rayKernel_;
    std::string                       module_;
    bool                              groups_ = false;
    bool                              volumes_ = false;
    bool                              splats_ = false;
    bool                              aux_ = false;
    bool                              bake_ = false;
    bool                              bakeBuilt_ = false;   ///< the variant the kernel was built with
    /// pathResolve: the kept paths added to their pixels (PathTracer.cpp, kKept),
    /// and how many `moments_` has room for.
    std::optional<gpu::ComputeKernel> resolveKernel_;
    uint32_t                          keptRoom_ = 0;
    /// pathGuides: the denoiser's guides, a kernel apart from the paths'.
    std::optional<gpu::ComputeKernel> guidesKernel_;
    std::string                       guidesModule_;   ///< the materials it was built for
    bool                              bvhRays_ = false;     ///< rays through MaterialFrame::bvh, where none are inline
    bool                              bvhRaysBuilt_ = false;
    bool                              saidNoRoomForSplats_ = false;
    uint32_t                          sumPlanes_ = 1;   ///< 1 + 2 * light groups
    uint64_t                          cacheEntries_ = 0;    ///< float4 after the planes: PathSettings::sceneCache, copied
    uint64_t                          cacheRevision_ = 0;   ///< which copy that is
    uint64_t                          heldEntries_ = 0;     ///< float4 after those: PathSettings::held
    uint64_t                          heldRevision_ = 0;    ///< which copy that is
    std::optional<gpu::ComputeKernel> cacheCopy_;
    uint64_t                          seenWords_ = 0;       ///< words of the counts a pass reads of what was seen of each light (as many again follow), after all else `moments_` holds
    std::optional<gpu::ComputeKernel> seenStep_;            ///< light_seen.slang: those counts between two passes
    gpu::Buffer                       sum_;           ///< float4 a pixel: the paths added so far
    gpu::Buffer                       moments_;       ///< words: the second moment's float bits a pixel, then the done flags a pixel
    gpu::Buffer                       progress_;      ///< [covered, converged]
    std::optional<gpu::ComputeKernel> progressKernel_;   ///< pathDecide: the stop rule and the counters
    float                             lastErrorTarget_ = 0.02F;
    uint32_t                          lastMinSamples_ = 16;
    uint32_t                          accumulated_ = 0;
    uint32_t                          width_ = 0;
    uint32_t                          height_ = 0;
};

}   // namespace athenea::technique
