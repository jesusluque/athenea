// Copyright (c) 2026 jesus luque.
//
// A USD stage through the engine's Hydra delegate: UsdImaging's scene indices
// feed a render index whose delegate is this engine, and a task controller
// asks for colour, depth and whatever outputs are requested. Images come back
// to the host (render), or stay on the device for a viewport (draw).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "athenea/core/Result.h"
#include "athenea/render/Camera.h"
#include "athenea/render/SplatQuery.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/usd/GaussianStats.h"
#include "athenea/usd/LightGroups.h"
#include "athenea/usd/PrimData.h"
#include "athenea/usd/RenderSettings.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/scene/GpuClouds.h"
#include "athenea/technique/DisplayTransform.h"
#include "athenea/technique/PathLimits.h"
#include "athenea/technique/SplatVisibility.h"

namespace athenea::gpu {
class Device;
class ShaderLibrary;
}

namespace athenea::usd {

struct StageImage {
    uint32_t           width = 0;
    uint32_t           height = 0;
    std::vector<float> rgba;    ///< bottom row first, linear, premultiplied
    std::vector<float> depth;   ///< view z (distance along the view axis; 0 where nothing was drawn), bottom row first
};

/// A panorama: equirectangular, width twice its height, bottom row first.
/// Column c is the longitude -180 + (c + 0.5) * 360 / width degrees (0 in the
/// middle, growing to the camera's right), row r the latitude
/// -90 + (r + 0.5) * 180 / height. The direction of a pixel, in the camera's
/// frame (x right, y up, looking down -z): cos(lat) sin(lon) right +
/// sin(lat) up + cos(lat) cos(lon) forward.
struct EquirectImage {
    uint32_t              width = 0;
    uint32_t              height = 0;
    std::vector<float>    rgba;       ///< linear, premultiplied
    std::vector<float>    distance;   ///< along the ray from the camera; 0 where nothing was drawn
    /// The Cryptomatte id of what the pixel sees most of (meshes and clouds
    /// alike), 0 for nothing; `manifest` names them.
    std::vector<uint32_t> ids;
    std::map<std::string, uint32_t> manifest;
    uint32_t              face = 0;   ///< the cube faces' size it was gathered from
};

/// A prim of the stage, for a tree view.
struct StagePrim {
    std::string path;
    std::string name;
    std::string type;
    bool        hasChildren = false;
    bool        instance = false;   ///< a native instance: its children are its prototype's
};

/// The children of `prim` in the stage at `stage`, WITHOUT a renderer: no
/// Hydra, no engine, no device -- what a host's tree view asks for as its rows
/// unfold, on whatever thread draws the tree. The same rows
/// `StageRenderer::children` answers. The stage is kept open between calls,
/// keyed on its path and modification time, so unfolding a big stage one row
/// at a time does not open it once a row.
[[nodiscard]] Result<std::vector<StagePrim>> outline(const std::filesystem::path& stage,
                                                     const std::string& prim);

/// Tells USD where this engine's own plugins are -- the codeless schemas
/// (AtheneaSplatEditAPI and the rest) and hdAthenea -- before any stage is opened.
/// What `PXR_PLUGINPATH_NAME` does for a program that sets it; an embedder
/// calls this once at start-up with the directory its build recorded, so a
/// stage that applies one of the schemas reads it as that schema rather than
/// as an unknown token. Safe to call twice.
void registerPlugins(const std::filesystem::path& directory);

/// The stage's cameras by path, in traversal order, the same way: no renderer.
/// What a host offers when it asks which camera to look through.
[[nodiscard]] Result<std::vector<std::string>> stageCameras(const std::filesystem::path& stage);

/// A variant set of the stage, and what it is set to.
///
/// Variant sets are USD's own answer to "pick one of these": a prim carries a
/// named set, the set carries named variants, and a selection says which one
/// composes. The engine has no idea what any of them mean -- an animation, a
/// level of detail, a shirt -- so a host can offer every set a stage brings
/// without knowing the asset.
struct StageVariantSet {
    std::string              prim;       ///< the prim that carries the set
    std::string              name;       ///< the set's name
    std::vector<std::string> variants;   ///< what it may be set to
    std::string              selected;   ///< what it is set to, empty for none
};

/// A DOME LIGHT AND THE SKY IT CARRIES, so that a host can offer to change it.
///
/// A dome is the one light whose whole character is a file: swap the image and
/// the frame is lit by a different room, with nothing else on the stage
/// touched. A host that lists these can let someone try one sky after another
/// against the same asset, which is the only way to see what a relightable
/// cloud actually buys.
struct StageDome {
    std::string prim;       ///< its path, which is how it is set
    std::string name;       ///< its prim name, for a panel
    std::string texture;    ///< the image it carries, resolved; empty for a dome that is only a colour
    float       rotation = 0.0F;   ///< degrees about the up axis, as `setDomeRotation` writes them
};

/// A LIGHT ON THE STAGE, AND WHETHER IT IS LIGHTING THE FRAME.
///
/// A stage brings its own lights, and a host that swaps the sky needs to be
/// able to take the rest away: a fixed sun left on under every image is a
/// highlight that no sky explains.
struct StageLight {
    std::string prim;       ///< its path, which is how it is switched
    std::string name;       ///< its prim name, for a panel
    std::string type;       ///< its schema, `DistantLight`, `DomeLight_1`, ...
    bool        on = true;  ///< false where the prim is inactive
};

/// What a pixel saw.
struct StagePick {
    std::string rprim;          ///< Hydra's path (a prototype's, under instancing)
    std::string prim;           ///< the USD prim it came from
    int32_t     instance = -1;  ///< which instance of it
    /// WHAT THE MATTE CALLS WHAT IS THERE, where the frame kept one: the id
    /// of the nearest rank at that pixel and, from the frame's manifest, its
    /// name. This is how a cloud is picked at all -- a gaussian writes no
    /// `primId`, so a pixel of splats has nothing else to say who it is.
    uint32_t    cryptoId = 0;
    std::string cryptoName;
    float       cryptoCoverage = 0.0F;
};

/// What `bakeVisibility` hands back (Engine::BakedVisibility, without the
/// delegate's types).
struct BakedVisibilityArrays {
    std::vector<float>   parts;    ///< 12 floats a part
    std::vector<int32_t> texels;   ///< two f16 a word
    std::vector<int32_t> partOf;   ///< the part of each gaussian
    std::vector<int32_t> ambient;  ///< a probe's mean, for domes
    uint32_t             partCount = 0;
};

/// HOW A SPLIT BAKE IS TAKEN (`StageRenderer::bakeSplitOnDevice`).
struct BakeOptions {
    uint32_t samples = 256;   ///< paths a gaussian in the first pass
    uint32_t bounces = 3;     ///< after the first hit
    uint32_t degree = 0;      ///< harmonics fitted, 0 to 3
    uint32_t batch = 0;       ///< points a tracer pass at most (0: kBakeBatch)
    /// ADAPTIVE: paths a gaussian on average to add after the first pass,
    /// shared out in proportion to sqrt(relative variance / cost) (MARS,
    /// arXiv 2410.20429) in passes of `passSamples`; 0 adds none.
    uint32_t extraSamples = 0;
    uint32_t passSamples = 64;
    uint32_t maxPasses = 16;   ///< extra passes a gaussian gets at most
    /// A mean luminance below this is weighed as this: a black gaussian is
    /// not infinitely noisy in relative terms.
    float    meanFloor = 0.01F;
    uint32_t seed = 0;         ///< the first pass's paths; extra passes draw others
    /// THE EXTRA PASSES' BOUNCES END IN WHAT THE FIRST PASS FOUND: cells an
    /// axis of a cube over the stage that holds, where gaussians stand, the
    /// light the first pass gave them (athenea/usd/bake_cache). A bounce
    /// off a broad lobe that lands in such a cell takes it and ends. 0: every
    /// bounce traced, as the first pass's are.
    uint32_t bounceCache = 0;
    /// And the first pass's too, past its first part (bounceLeadShare): that
    /// part is traced whole and the cache gathered from it for the rest,
    /// then gathered again from the whole pass for the extra ones.
    bool     bounceLead = false;
    uint32_t bounceLeadShare = 16;   ///< the part of the first pass traced whole: one in this many, 4 paths at least
    /// THE ADDED PASSES GO WHERE A GAUSSIAN'S NEIGHBOURS ARE NOISY, its own
    /// noise left out (BakeAllotCells): off, each gaussian's own variance
    /// decides, as it did.
    bool     allotByCells = false;
    /// THE BANDS ABOVE THE FIRST SHRUNK WHERE THE PATHS DO NOT TELL THEM FROM
    /// THEIR NOISE (bakeCombine): how many times the noise a band is held
    /// against. 0: every band kept as fitted.
    float    bandShrink = 0.0F;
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

/// A BAKE KEPT AS ITS TWO HALVES (`bakeSplitOnDevice`), on the device:
/// fitted each on its own over every path its gaussian took, so the indirect
/// half can be filtered between neighbours before `combineBake` adds them.
struct BakeSplit {
    gpu::Buffer sums;       ///< `2 * coefficients + 3` float4 a gaussian (athenea/usd/bake_resolve)
    gpu::Buffer direct;     ///< `coefficients` float4 a gaussian: the direct half, fitted (rgb)
    gpu::Buffer indirect;   ///< the same of the indirect half: what a filter may change
    gpu::Buffer guides;     ///< a float4 a gaussian: indirect luminance, its mean's variance, the same of the whole light
    gpu::Buffer allot;      ///< a uint a gaussian: the extra passes it was given (zeros without)
    uint32_t    count = 0;
    uint32_t    coefficients = 1;
    uint64_t    extraPoints = 0;   ///< gaussians traced again, summed over the extra passes
    uint32_t    extraPasses = 0;   ///< passes after the first that traced anything
    /// Where the time went, in ms: the stage put on the device, the first
    /// pass over every point, the adaptive passes, the fit.
    double prepareMs = 0.0;
    double firstMs = 0.0;
    double extraMs = 0.0;
    double fitMs = 0.0;
    float  bandShrink = 0.0F;  ///< BakeOptions::bandShrink, for combineBake
    double cacheMs = 0.0;      ///< the bounce cache gathered (BakeOptions::bounceCache)
    uint32_t cacheSide = 0;    ///< its cells an axis; 0: none
};

/// THE EXTRA PASSES EACH GAUSSIAN IS WORTH, from the sums of a first pass
/// (`BakeSplit::sums`): a uint a gaussian into `allot`, its share of
/// `options.extraSamples * count` paths in passes of `options.passSamples`,
/// in proportion to sqrt(relative variance / cost) and at most
/// `options.maxPasses`. Kernels throughout (`athenea/usd/bake_resolve`).
/// The cells a gaussian's worth is taken from for `allotBakePasses`: its
/// neighbours' in the cell it stands in, its own left out, so the paths it
/// is given do not depend on the paths it took. `rays` are the bake's (three
/// float4 a point); the cubes are athenea/usd/bake_cache's.
struct BakeAllotCells {
    const gpu::Buffer*   rays = nullptr;
    uint32_t             side = 0;
    float                cell = 0.0F;
    std::array<float, 3> min{0.0F, 0.0F, 0.0F};
};

[[nodiscard]] Result<void> allotBakePasses(gpu::ShaderLibrary& library, const gpu::Buffer& sums, uint32_t count,
                                           uint32_t coefficients, const BakeOptions& options, gpu::Buffer& allot,
                                           const struct BakeAllotCells* cells = nullptr);

/// Where a path traced image stands, told after each of its passes.
struct RenderProgress {
    uint32_t paths = 0;   ///< paths a pixel the image holds
    uint32_t total = 0;   ///< paths a pixel it is drawn until it holds
    uint32_t pass = 0;    ///< the pass that was just drawn, from 1
};

class StageRenderer {
public:
    /// `device`: a device the host already drives, shared rather than a
    /// second one opened beside it. Null opens one, as before. Every call on
    /// the renderer then belongs to the one thread that host drives it from.
    [[nodiscard]] static Result<std::unique_ptr<StageRenderer>> open(
        const std::filesystem::path& stage, std::shared_ptr<gpu::Device> device = nullptr);

    /// Hide `prim`, and so everything under it, or give it back the
    /// visibility the stage authored. A session opinion, like a variant
    /// selection or a dome's sky: nothing on disk changes, and "shown" is not
    /// a forced `inherited` but no opinion at all, so a prim the stage itself
    /// made invisible stays so when a host stops hiding it.
    /// `whatever` shows the prim whatever the stage authored for it (a
    /// session `inherited`), where plain `visible` only takes the session's
    /// own hiding away: a twin's baked demo animates the very visibility its
    /// live state sets.
    [[nodiscard]] Result<void> setPrimVisible(const std::string& prim, bool visible, bool whatever = false);
    /// Where a prim's origin stands in the world now, the session's
    /// transforms included (a twin's posed body).
    [[nodiscard]] Result<std::array<double, 3>> primWorldPosition(const std::string& prim) const;

    /// Every light of the stage brighter or dimmer, as session opinions: a
    /// dome's `inputs:intensity` times `domes`, any other light's times
    /// `others`, each from the intensity the stage gave it when this was
    /// first called. 1 and 1 give the stage's own back. A light whose
    /// intensity something else sets in the session afterwards (a twin's
    /// light effect) keeps that.
    [[nodiscard]] Result<void> scaleLights(double domes, double others);

    /// MANY SMALL MESHES AS ONE. `meshes` -- Mesh prims under one parent,
    /// bound to one material, their normals and texture coordinates laid out
    /// alike -- are written as a single Mesh at `merged` in the session
    /// layer, in their parent's space, and switched off themselves: Hydra
    /// then holds one mesh for what was thousands (a twin's display, a prim
    /// a pixel). `setMergedVisible` then shows and hides each by its place
    /// in `meshes`: a hidden one's points are drawn together into one, so
    /// only the points change, never the topology. Fails, changing nothing,
    /// where the meshes cannot be one.
    [[nodiscard]] Result<void> mergeMeshes(const std::vector<std::string>& meshes, const std::string& merged);
    /// What two meshes must share to be merged, as text: the material bound,
    /// the scheme, the winding, and how normals and texture coordinates are
    /// laid out. Empty for a prim that is not a mesh with points.
    [[nodiscard]] std::string meshLayout(const std::string& mesh) const;
    [[nodiscard]] Result<void> setMergedVisible(const std::string& merged, const std::vector<uint8_t>& visible);

    /// Many prims in one resync, each shown whatever the stage authored or
    /// hidden: a twin's display of a prim a pixel. Prims that are not there
    /// or cannot be seen are passed over; their count is returned.
    [[nodiscard]] Result<size_t> setPrimsVisible(const std::vector<std::pair<std::string, bool>>& prims);

    /// Place `prim` by `localToParent` (the engine's convention: column
    /// vectors, translation in the last column) in place of the transform the
    /// stage authored. A session opinion, as setPrimVisible's: the prim's op
    /// stack becomes one `xformOp:transform`, written once, and every call
    /// after that sets that op's value alone -- a matrix a frame, with no
    /// stage reopened and nothing but the transform resynced.
    [[nodiscard]] Result<void> setPrimTransform(const std::string& prim, const render::Mat4& localToParent);
    /// A value on an attribute of the stage (`/prim/path.name`), as a session
    /// opinion: one number for a float or a double, three for a colour or a
    /// vector, four for a float4, sixteen (row by row, as OpenUSD writes a
    /// matrix) for a matrix4d. An attribute the stage does not have is made
    /// by how many numbers there are (float, color3f, float4, matrix4d).
    /// Several in one call are one resync.
    [[nodiscard]] Result<void> setAttributes(
        const std::vector<std::pair<std::string, std::vector<double>>>& values);

    /// The transform the stage authored for `prim` back: the session's op
    /// order and matrix cleared.
    [[nodiscard]] Result<void> clearPrimTransform(const std::string& prim);

    /// Point a shader's asset input -- a UsdUVTexture's or a MaterialX
    /// image's `file` -- at another texture, as a session opinion. Empty
    /// clears the opinion: the texture the stage authored comes back. The
    /// input's other metadata (its colour space) stays the stage's.
    [[nodiscard]] Result<void> setShaderTexture(const std::string& shader, const std::string& input,
                                                const std::string& texture);

    /// Fill the texture a material names `aofx://<name>` from the host's
    /// device buffer: float4 texels, `rowPixels` a row, bottom row first.
    /// `name` is the whole asset path the material names, scheme included
    /// (`"aofx://slot1"`), not the part after it.
    /// Point a shader at it with `setShaderTexture(shader, input,
    /// "aofx://slot1")`; call this every frame the picture changes, before
    /// drawing. The texels are the host's as they are (raw), and a copy on
    /// the device: nothing crosses to the CPU.
    [[nodiscard]] Result<void> updateExternalTexture(const std::string& name, const gpu::Buffer& rgba,
                                                     uint32_t width, uint32_t height, uint32_t rowPixels);

    /// Plugin directories USD is to read, beside the ones it found itself:
    /// its own plugins and the engine's schemas, where a process keeps them
    /// somewhere USD would not look. Returns how many plugins that added.
    ///
    /// PXR_PLUGINPATH_NAME is no substitute inside a process: USD reads it in
    /// a static constructor (Plug_InitConfig, base/plug/initConfig.cpp), when
    /// the library is loaded -- before main, and so before any code of an app
    /// can set it. An iOS app, whose plugins are in its bundle and whose
    /// environment nobody sets before launch, finds none, and the first stage
    /// it opens stops in a fatal error asking for the asset resolver.
    static size_t registerPlugins(const std::vector<std::filesystem::path>& directories);
    ~StageRenderer();

    /// `camera` is a UsdGeomCamera prim path; empty takes the first camera.
    /// `technique` is the delegate's `athenea:technique` setting: "raster" or "rt".
    /// A path traced image is drawn until it holds `setPathTotal` paths.
    [[nodiscard]] Result<StageImage> render(const std::string& camera, double time,
                                            uint32_t width, uint32_t height,
                                            const std::string& technique = "raster");

    /// The same, from a camera that is not on the stage (the engine's
    /// convention: looking down its own -Z, as USD's cameras do).
    [[nodiscard]] Result<StageImage> render(const render::Camera& camera, double time, uint32_t width,
                                            uint32_t height, const std::string& technique = "raster");

    /// The same frames for a viewport: drawn and left on the device, nothing
    /// read back, streamed assets filling in over the frames that follow.
    [[nodiscard]] Result<void> draw(const std::string& camera, double time, uint32_t width, uint32_t height,
                                    const std::string& technique = "raster");
    [[nodiscard]] Result<void> draw(const render::Camera& camera, double time, uint32_t width, uint32_t height,
                                    const std::string& technique = "raster");

    /// An image left on the device: what `render` draws -- the streams
    /// settled, a path traced frame gathered to its total -- with no
    /// readback. For a host that carries the frame on from `displaySource`
    /// itself, a compositor whose every frame must be whole.
    [[nodiscard]] Result<void> drawImage(const std::string& camera, double time, uint32_t width,
                                         uint32_t height, const std::string& technique = "raster");
    [[nodiscard]] Result<void> drawImage(const render::Camera& camera, double time, uint32_t width,
                                         uint32_t height, const std::string& technique = "raster");

    /// The device the engine draws on: a window's surface is made on it.
    [[nodiscard]] gpu::Device& device();
    /// The engine's shader library on that device, for kernels drawn beside it.
    [[nodiscard]] gpu::ShaderLibrary& library();

    /// The last frame's `aov` ("color", "depth", "primId", "instanceId",
    /// "elementId", "Neye", "normal", and a path traced frame's "albedo",
    /// "shadingNormal", "material", "materialRow", "throughPosition",
    /// "throughTint", "transmissionColour": technique::PathAux) as DisplayTransform reads it. An AOV no
    /// mesh drew, or one not requested, has no buffer: it shows as the background.
    [[nodiscard]] Result<technique::DisplaySource> displaySource(const std::string& aov);

    /// Where each pixel of the last frame lies in the world (a compositor's
    /// P pass): its view z put back through `camera`, which must be the
    /// camera that frame was drawn from. A float4 a pixel, bottom row first,
    /// (x, y, z, 1) where something drew and zeros where nothing did. On the
    /// device (athenea/usd/aov_position); a lens's window roll and distortion
    /// are not undone.
    [[nodiscard]] Result<std::vector<float>> worldPosition(const render::Camera& camera);

    /// A camera of the engine's own framing what the stage draws, as athenea view
    /// opens on a stage: a small frame commits the scene (raster, whatever
    /// `technique` is), the bounds of what it drew place an orbit camera of
    /// `focal` mm. For a stage without cameras.
    /// A panorama from `camera`'s position and orientation (its lens is not
    /// used beyond its clipping range): six square faces of 90 degrees drawn
    /// as `render` draws, `face` pixels a side (0: width / 4, which is at
    /// least a face pixel for every panorama pixel), each gathered on the
    /// device into the panorama as it is drawn. `width` is even; the height
    /// is half of it.
    [[nodiscard]] Result<EquirectImage> renderEquirect(const render::Camera& camera, double time,
                                                       uint32_t width, const std::string& technique = "raster",
                                                       uint32_t face = 0);

    /// A stage camera as the engine's own: its world transform at `time`
    /// (scale removed) and its clipping range, focal length and apertures.
    [[nodiscard]] Result<render::Camera> stageCamera(const std::string& camera, double time) const;
    /// What `athenea:projection` says on a stage camera ("equirectangular"), or
    /// UsdGeomCamera's own `projection` where it does not.
    [[nodiscard]] std::string cameraProjection(const std::string& camera) const;

    [[nodiscard]] Result<render::Camera> framingCamera(double time, double focal = 35.0,
                                                       const std::string& technique = "raster");

    /// Where what the last frame drew is, in world space.
    [[nodiscard]] Result<std::optional<scene::Bounds>> bounds();

    /// The prim under pixel (x, y) of the last frame, from the top left; nothing
    /// where no mesh drew. "primId" must be among the requested outputs.
    [[nodiscard]] Result<std::optional<StagePick>> pick(uint32_t x, uint32_t y);

    /// The children of the prim at `path` ("/" for the stage's root).
    [[nodiscard]] std::vector<StagePrim> children(const std::string& path) const;

    /// 'Y' or 'Z'.
    [[nodiscard]] char upAxis() const;
    /// The stage's metersPerUnit, USD's fallback (0.01) included.
    [[nodiscard]] double metersPerUnit() const;
    [[nodiscard]] double endTimeCode() const;

    /// How renders find what meshes a pixel sees: "automatic" (the default:
    /// rays where the device has ray queries, else raster, else compute BVHs),
    /// "raster", "rays" or "bvh". The delegate's `athenea:visibility` setting.
    [[nodiscard]] Result<void> setMeshVisibility(const std::string& route);

    /// Whether the stage authors a UsdLux light of its own.
    [[nodiscard]] bool hasLights() const;
    /// A sky dome and a sun in the stage's session layer, or not. For a stage
    /// that authors no lights: without them the path tracer lights the first
    /// hit from the eye, as the raster does, and has nothing to bounce. The
    /// file is not touched; the lights live at `/atheneaDefaultLights` and reach
    /// the renderer through Hydra as authored ones do.
    [[nodiscard]] Result<void> setDefaultLights(bool on);

    /// Every skeleton of the stage held at its bind pose, in the session
    /// layer: no animation, and rest transforms that are the bind transforms
    /// made local. A skinned cloud is built in the bind pose and keeps only
    /// four influences a gaussian, so a bake that posed it to meet a mesh
    /// skinned by all of its own (ten and twenty-five a vertex on the
    /// sparrow's feathers) missed the surface wherever they disagree; at the
    /// bind pose the two are the same shape. The file is not touched.
    [[nodiscard]] Result<void> holdBindPose();

    /// The light this stage's meshes carry, at points somebody names.
    ///
    /// `rays` holds two `float4` a point -- where its ray starts and how near
    /// it may hit, then which way it goes -- and what comes back, one `float4`
    /// a point, is the radiance leaving the surface that ray finds, path
    /// traced with this stage's own lights, shadows and bounces. The stage is
    /// synced first, by drawing one pixel of it, because the meshes and their
    /// materials have to be on the device before anything can be asked of
    /// them.
    ///
    /// What it is for: `athenea mesh2splat`, which turns a mesh into gaussians
    /// that carry the light the mesh had.
    /// `degree` asks for spherical harmonics rather than a colour: 0 gives one
    /// `float4` a point, and 1, 2 or 3 give (degree + 1)^2 of them, the
    /// constant term first and the rest in `evaluateRest`'s order. What a
    /// single colour cannot hold is the direction the light leaves in, which
    /// is what makes a converted mesh look like polished plastic; the
    /// harmonics are what a trained cloud carries for the same reason.
    /// `transfer` measures how much of an environment reaches each point --
    /// visibility times the cosine, the surface's albedo taken as one --
    /// rather than the light leaving it. What comes back is then one entry a
    /// coefficient whose rgb is the indirect half and whose alpha is the
    /// direct one, and one entry more carrying the coverage.
    /// `cellSide`, with `transfer`, keeps which ways out are open on a 16 x 16
    /// or 32 x 32 grid over the whole sphere (technique::BakePoints::cellSide),
    /// which changes what follows the coverage (technique::transferPlanes).
    /// `facing`, four floats a point where given, is the way a point faces
    /// when that is not the surface's, w 1 where it says so and 0 where the
    /// surface's stands: a displaced gaussian stands off the flat mesh and is
    /// lit, and projected, as the relief faces.
    [[nodiscard]] Result<std::vector<float>> bakePoints(const std::vector<float>& rays, uint32_t count,
                                                        double time, uint32_t samples = 64,
                                                        uint32_t bounces = 3, uint32_t degree = 0,
                                                        bool transfer = false,
                                                        const std::vector<float>* facing = nullptr,
                                                        uint32_t cellSide = 0);

    /// THE SAME BAKE, WITH NOTHING CROSSING TO THE PROCESSOR. `rays` is on
    /// this renderer's device (open it with the device the caller's buffers
    /// live on) in the kernel's own layout, three `float4` a point: where its
    /// ray starts and how near it may hit, which way it goes (and in w how
    /// wide the gaussian is, for a bake spread over its footprint), and the
    /// way the point faces where that is not the surface's (w 1) or zeros.
    /// What comes back is on the device too: `count * entries` `float4`, a
    /// point's entries together in the order `bakePoints` returns them --
    /// `(degree + 1)^2` coefficients, and `technique::transferPlanes` more
    /// for a transfer.
    ///
    /// IN PASSES OF AT MOST `batch` POINTS (0: `kBakeBatch`), so what the
    /// tracer holds at once -- a plane an entry over its grid, and its sums
    /// -- is bounded whatever the cloud: the answer is the only buffer the
    /// size of the cloud. Each pass draws its own paths, so a point's answer
    /// is the same in distribution, not in bits, whatever the batch.
    /// `firstPoint`: the points are `count` of `rays` from that one on (a
    /// caller baking a large cloud in slices); the answer is theirs alone.
    /// `material`, with `transfer`: the material at each point read back too,
    /// `technique::kBakeMaterialPlanes` entries more after the rest
    /// (technique::BakePoints::material).
    [[nodiscard]] Result<gpu::Buffer> bakePointsOnDevice(const gpu::Buffer& rays, uint32_t count, double time,
                                                         uint32_t samples = 64, uint32_t bounces = 3,
                                                         uint32_t degree = 0, bool transfer = false,
                                                         uint32_t batch = 0, uint32_t cellSide = 0,
                                                         uint32_t firstPoint = 0, bool material = false);
    /// THE EMISSION GROUPS' LIGHT AT EACH POINT, ALL GROUPS IN ONE PASS
    /// (`mesh2splat --light-groups`): the same rays as `bakePointsOnDevice`,
    /// and back on the device `count * groups.size()` `float4`, a point's
    /// groups together in the order named, each the mean radiance the paths
    /// brought out of the point from that group's emitters
    /// (`primvars:athenea:lightGroup`) at a level of one. `indirect`: only
    /// what reached the point after a bounce. At most eight groups; a name no
    /// emitter carries is black.
    [[nodiscard]] Result<gpu::Buffer> bakeGroupsOnDevice(const gpu::Buffer& rays, uint32_t count, double time,
                                                         const std::vector<std::string>& groups,
                                                         uint32_t samples = 256, uint32_t bounces = 3,
                                                         bool indirect = true, uint32_t batch = 0);
    /// THE SAME BAKE, ITS DIRECT LIGHT KEPT APART FROM ITS INDIRECT, and
    /// taken adaptively where `options.extraSamples` asks: a first pass of
    /// `samples` paths at every gaussian, then passes of `passSamples` at the
    /// gaussians whose relative variance per cost says they are worth them,
    /// all added as sums and fitted once. Nothing crosses to the processor
    /// but the count of gaussians each extra pass is for.
    [[nodiscard]] Result<BakeSplit> bakeSplitOnDevice(const gpu::Buffer& rays, uint32_t count, double time,
                                                      const BakeOptions& options);
    /// The two halves added, bounded and made whole as `bakePointsOnDevice`
    /// does it, in its layout: `coefficients` float4 a gaussian.
    [[nodiscard]] Result<gpu::Buffer> combineBake(const BakeSplit& split, const gpu::Buffer& rays);

    /// Points a bake pass traces at most: 2^19, which at degree 3 is 150 MB
    /// of planes (sixteen float4 a point) where a 10 M-gaussian cloud in one
    /// pass was 2.6 GB.
    static constexpr uint32_t kBakeBatch = 1u << 19;

    /// The most gaussians a frame's levels of detail draw (athenea:lodBudget):
    /// over it the cut goes coarser until it fits. 0: no limit.
    void setLodBudget(uint32_t gaussians);

    /// Samples per light per pixel: one for an interactive frame, more where
    /// an area light's noise would be read as error.
    void setLightSamples(uint32_t samples);

    /// One light per sample, chosen by power, rather than every light at every
    /// pixel.
    void setChooseLights(bool choose);
    /// `athenea:lightChoice`: what the path tracer chooses its one light a
    /// vertex by -- `power`, `reach` (what each lays at the point) or `seen`
    /// (that, by what the image's paths have seen get through; the default).
    void setLightChoice(const std::string& choice);
    /// `athenea:splatShadows`: a relit cloud shadows itself, one ray a splat.
    void setSplatShadows(bool shadows);
    /// Whether a transferred cloud adds the indirect half it carries.
    void setSplatTransferIndirect(bool indirect);
    /// Splats blended as a standard viewer blends them, their sRGB values
    /// summed and the pixel decoded after (`athenea:splatDisplayBlend`).
    void setSplatDisplayBlend(bool display);
    /// EVERY RELIT TX CLOUD OF THE STAGE, AND EVERY SHADOW CATCHER, FLATTENED
    /// (`athenea flatten`, render/Flatten.h): one rasterised frame under the
    /// stage's lights at `time` that shades each gaussian from
    /// `request.settings.directions` directions and fits degree 3 harmonics,
    /// rather than drawing. The request's fit (FlattenFit) must be prepared on
    /// this renderer's device. Each cloud comes back with its prim.
    struct FlattenedCloud {
        std::string       prim;
        render::FlatCloud cloud;
    };
    [[nodiscard]] Result<std::vector<FlattenedCloud>> flatten(render::SplatFlatten& request, double time);
    /// Whether a gaussian reflects the cloud it belongs to.
    void setSplatReflections(bool reflect);
    /// `athenea:cloudShadows`: the frame's clouds shadow its meshes, measured
    /// from each light into a map and read with no ray. On by default.
    void setCloudShadows(bool shadows);
    /// `athenea:cryptoWholeClouds`: a cloud with no ids of its own is named
    /// in the Cryptomatte by its prim. Before the first frame.
    void setCryptoWholeClouds(bool whole);
    /// `athenea:domePrefiltered`: the raster route lights a mesh by a dome
    /// prefiltered, with no sample and no ray. On by default.
    void setDomePrefiltered(bool prefiltered);
    /// `athenea:cloudShadowResolution`: texels a side of that map, per light.
    void setCloudShadowResolution(uint32_t texels);
    /// `athenea:cloudShadowTerms`: 1 is the total optical depth (exact for a
    /// receiver behind the cloud, a floor); 3, 5, 7 add the Fourier pairs a
    /// receiver inside the cloud needs -- a cloud shadowing itself. 0 is
    /// automatic: 1 for meshes alone, 5 where a relit cloud receives.
    void setCloudShadowTerms(uint32_t terms);
    /// `athenea:cloudShadowDensity`: what the map's optical depth is multiplied
    /// by. 1 is what the cloud's opacity says; less lets light through it.
    void setCloudShadowDensity(float density);
    /// `athenea:antialias`: a path traced frame moves the camera inside the pixel
    /// between the passes it gathers, so its edges are averaged over the
    /// pixel rather than sampled at its middle. On by default; off is what
    /// two frames compared pixel by pixel need.
    void setAntialias(bool on);
    /// The instant, PTP nanoseconds, a clock-synced live stream's frame shows
    /// (athenea:live:sync = clock): a genlocked host's FrameClock. Empty, the
    /// system clock. Applies from the next frame.
    void setLiveClock(std::function<uint64_t()> nowPtpNs);
    /// A FRAME LEFT IN FLIGHT: draw() records and submits the frame and
    /// returns without waiting for the device -- no wait at its end, and
    /// the splat rasteriser reads no count back in its middle
    /// (`athenea:frameInFlight`). For a caller that hands the frame on on
    /// the device (render_subscribe's frames), whose next work is queued
    /// after it. render() and the readbacks still wait for what they read.
    /// The device's caller, between frames.
    void setFrameInFlight(bool inFlight);
    [[nodiscard]] bool frameInFlight() const;
    /// THE LAST FRAME IN FLIGHT'S SPLAT TOTALS on the device -- (visible,
    /// pairs), two uints -- and the pairs the rasteriser's buffers held for
    /// it: pairs past those were not drawn (a frame drawn short, once, as
    /// the buffers grow). Null totals before a frame in flight. The device's
    /// caller, after draw().
    struct SplatFrameTotals {
        const gpu::Buffer* totals = nullptr;
        uint32_t           pairCapacity = 0;
    };
    [[nodiscard]] SplatFrameTotals splatFrameTotals() const;

    /// Bakes the per-part visibility of the ParticleField at `prim` (a cloud
    /// a skeleton carries), commits the stage first so it is on the device,
    /// and hands back the two arrays the file will carry.
    [[nodiscard]] Result<BakedVisibilityArrays> bakeVisibility(const std::string& prim,
                                                               const technique::VisibilityParts& parts,
                                                               const technique::VisibilityBakeOptions& options,
                                                               double time = 0.0);

    /// The path traced technique ("rt" over meshes): paths a pixel each pass
    /// gathers, bounces after the first hit, and the paths a pixel at which
    /// the frame is finished. A total of one -- the default -- never
    /// accumulates, which is what a moving camera wants.
    void setPathSamples(uint32_t samples);
    void setPathBounces(uint32_t bounces);
    /// When a path stops before its total: Russian roulette and the bounce
    /// limits by kind ("athenea:rouletteDepth", "athenea:diffuseBounces" and
    /// the rest; technique::PathLimits says what each does).
    void setPathLimits(const technique::PathLimits& limits);
    /// Motion blur's shutter slices for `rt`, 1 to 8; the shutter itself is
    /// the camera's.
    void setMotionBuckets(uint32_t buckets);
    /// The shutter for a camera that authors none: `athenea stage --eye` and the
    /// viewer's free camera. A stage camera's own is taken when this is not
    /// set. In the raster route it is a cloud's motion blur; in the traced
    /// one it is that and the shutter slices both.
    void setShutter(double open, double close);
    /// Subdivision surfaces refined this many levels (0: the control mesh),
    /// as usdview's complexity sets it.
    void setRefineLevel(uint32_t level);
    void setPathTotal(uint32_t total);
    /// Called after each pass of a path traced image that is drawn until it
    /// holds its total (`render`, `drawImage`), on the thread that renders,
    /// when that total is above one. An empty listener stops it. The counts
    /// are the ones the pass already holds: no wait is added for them.
    void setProgress(std::function<void(const RenderProgress&)> listener);
    /// Denoise a path traced frame once it has gathered its total.
    void setDenoise(bool denoise);
    /// Adaptive sampling, and the relative error a pixel stops at.
    void setPathAdaptive(bool adaptive);
    /// Weigh light sampling and material sampling by the power heuristic
    /// (the default), or light a surface by light sampling alone.
    void setPathMis(bool mis);
    /// Emitting meshes -- a material's emission, a MeshLightAPI -- clustered
    /// into lights the raster and the path tracer sample (`athenea:meshLights`,
    /// on by default). Off: the path tracer samples them from a flat table and
    /// the raster shows their glow alone.
    void setMeshLights(bool on);
    /// Samples a pixel the raster draws from the mesh lights
    /// (`athenea:meshLightSamples`, at most 64); 0, the default, lights by
    /// them in closed form.
    void setMeshLightSamples(uint32_t samples);
    /// Let the path tracer's shadow rays through clear glass, tinted
    /// (`athenea:glassShadows`, on by default): a lamp behind its lens lights
    /// what stands in front by next event estimation. Off: glass stops them.
    void setGlassShadows(bool glass);
    /// Whether the path tracer lights a stage that has no light from the eye
    /// (`athenea:headlight`, on by default). Off, such a stage is dark but for
    /// what glows: what a scene shot with its lamps switched off wants.
    void setHeadlight(bool headlight);
    /// How far the path tracer's rays leave a surface that is no crossing, as a
    /// share of the position's distance from the origin (`athenea:rayMargin`,
    /// 1e-3 by default): smaller for a scene far from its origin or in small units.
    void setRayMargin(float margin);
    /// athenea:domeVisible: false leaves the background transparent.
    void setDomeVisible(bool visible);
    /// athenea:screenSpaceReflections: the meshes that reflect show what the
    /// frame's meshes hold along their reflection (off by default).
    void setScreenSpaceReflections(bool on);
    /// athenea:skyOcclusion: raster, the domes read prefiltered corrected by
    /// a few rays to what stands over a surface. Off by default.
    void setSkyOcclusion(bool on);
    /// athenea:screenSpaceRefraction: on the raster route a transmitting mesh
    /// shows the frame drawn without it, bent at its faces (off by default).
    void setScreenSpaceRefraction(bool on);
    /// athenea:meshAntialias: the raster mesh layer's edges resolved from 4, 8
    /// or 16 sub-samples a pixel (a count between rounds up); 0, the default,
    /// one sample a pixel.
    void setMeshAntialias(uint32_t samples);
    /// athenea:splatView: a parameter of the gaussians drawn in place of
    /// their light -- 1 albedo, 2 roughness, 3 metallic, 4 transmission,
    /// 5 ior, 6 normal, 7 opacity, 8 size, 9 sky visibility, 10 bounce,
    /// 11 open cells, 12 emission, 13 reflected field, 14 the light the cloud
    /// carries, 15 the material's roughness (splat_relight.slang); 0 the light.
    void setSplatView(uint32_t view);
    void setPathError(float error);

    /// How many paths a pixel the frame on the device holds, and whether it
    /// holds all it is going to. A frame that is not path traced has nothing
    /// to gather and reads as finished.
    [[nodiscard]] uint32_t pathAccumulated() const;
    [[nodiscard]] bool pathConverged() const;
    /// The mesh pools' generation and positions revision (Engine's): a
    /// deformation raises the second and not the first.
    [[nodiscard]] uint64_t meshGeneration() const;
    /// The coordinate systems bound to a mesh prim (UsdShadeCoordSysAPI):
    /// names and transforms, as the delegate resolved them.
    [[nodiscard]] std::vector<CoordSysBinding> coordSysBindings(const std::string& prim) const;
    [[nodiscard]] uint64_t meshPositionsRevision() const;

    /// The Hydra outputs renders produce, colour and depth always among them
    /// ("primId", "instanceId", "elementId", "Neye", "normal", "primvars:st"...).
    void requestOutputs(const std::vector<std::string>& aovs);

    /// The last render's Hydra render buffer for `aov` ("color", "depth"), as
    /// a host mapping it reads it: the buffer's own format, bottom row first
    /// (Hydra's layout, Storm's and hdEmbree's).
    [[nodiscard]] Result<std::vector<uint8_t>> mappedOutput(const std::string& aov);

    /// What the ids of the last frame's Cryptomatte are called: path -> id, in
    /// the order a manifest lists them. Empty until a frame kept a matte.
    [[nodiscard]] std::map<std::string, uint32_t> cryptoManifest() const;
    /// How many times a splat cloud's arrays have been uploaded: once a cloud
    /// unless what it holds changes. What a time step is held to.
    [[nodiscard]] uint64_t cloudUploads() const;
    /// The mesh lights' rebuilds, refits and header uploads so far
    /// (technique::MeshLights), for a test to hold a level change to its
    /// header and a move to a refit.
    struct MeshLightCounts {
        uint64_t rebuilds = 0;
        uint64_t refits = 0;
        uint64_t headerWrites = 0;
        uint32_t clusters = 0;
    };
    [[nodiscard]] MeshLightCounts meshLightCounts() const;
    /// The volume grid cache's budget (athenea:volumeCacheMB, in MB).
    void setVolumeCacheMB(double megabytes);
    /// The medium's lookup between voxels (athenea:volumeFilter):
    /// "trilinear" (the default), "nearest" or "stochastic".
    void setVolumeFilter(const std::string& filter);
    /// What the volume grid cache holds -- its grids and their bytes on the
    /// host -- what it has read and evicted so far, and the bytes the
    /// frame's volumes hold on the device. Counts kept, nothing measured.
    struct VolumeCacheCounts {
        uint64_t bytes = 0;
        uint64_t grids = 0;
        uint64_t reads = 0;
        uint64_t evictions = 0;
        uint64_t deviceBytes = 0;
        uint64_t failed = 0;   ///< grids that could not be read, each said once and kept as such
    };
    [[nodiscard]] VolumeCacheCounts volumeCacheCounts() const;
    /// THE LIVE STREAMS THE STAGE NAMES (AtheneaLiveSourceAPI), as the last
    /// frame's commit left them: the prim, the stream, and its pool's state --
    /// the epoch shown and its PTP time, epochs shown, waiting and dropped,
    /// and the chunk bytes the last update placed.
    struct LiveStream {
        std::string prim, stream;
        uint64_t    epoch = 0, ptpTime = 0, epochs = 0, droppedNoRoom = 0, droppedCorrupt = 0, placedBytes = 0;
        uint32_t    pendingEpochs = 0, resident = 0;
    };
    [[nodiscard]] std::vector<LiveStream> liveStreams() const;
    /// What the skinned clouds' joints and weights hold on the device, in
    /// bytes: four an influence, packed (joint u16 | weight unorm16), or eight
    /// for a skeleton past 65536 joints.
    [[nodiscard]] uint64_t skinInfluenceBytes() const;
    /// Influences a file named a joint its skeleton has not, over every
    /// upload: they hold nothing, and are logged.
    [[nodiscard]] uint64_t jointsOutOfRange() const;

    /// WHAT THE LAST FRAME HELD: splats handed over, splats a tile kept, the
    /// pairs the blend walked, the scene's instances and the frame's lights.
    /// Counts the frame already had; nothing is measured to answer this.
    struct Counters {
        uint32_t splats = 0;
        uint32_t visibleSplats = 0;
        uint32_t splatPairs = 0;
        uint32_t meshInstances = 0;
        uint32_t lights = 0;
        bool     cryptomatte = false;
    };
    [[nodiscard]] Counters counters() const;

    /// THE GAUSSIANS ON SCREEN (GaussianStats): the stage's clouds, what the
    /// level of detail kept, what each carries and holds, and what the device
    /// counted of the frame -- a frame or two late, never waited for.
    /// Gathered only while `setGaussianStats(true)`.
    void setGaussianStats(bool on);
    /// Time each rasteriser stage for the panel; each then waits for the device.
    void setTimeSplatStages(bool on);
    [[nodiscard]] GaussianStats gaussianStats() const;

    /// Every camera prim on the stage.
    [[nodiscard]] std::vector<std::string> cameras() const;

    /// Every variant set on the stage, in prim order, with its selection.
    [[nodiscard]] std::vector<StageVariantSet> variantSets() const;
    /// Set one of them, so that the variant's opinions compose from now on.
    ///
    /// The selection is written to the stage's session layer, so the file on
    /// disk is not touched; what is drawn changes on the next frame, because
    /// a selection is a composition change and Hydra is told to resync the
    /// prims under it.
    [[nodiscard]] Result<void> setVariantSelection(const std::string& prim, const std::string& set,
                                                   const std::string& variant);
    /// The same, spelled as USD spells a variant selection inside a path:
    /// `/World{clip=air_fly_A0}`.
    [[nodiscard]] Result<void> setVariantSelection(const std::string& variantPath);

    /// WHAT A PICKED PRIM'S GAUSSIANS ARE MADE OF, counted on the device over
    /// every cloud the scene holds. A `count` of 0 means no gaussian carries
    /// that id.
    [[nodiscard]] Result<render::SplatIdReading> measureSplatId(uint32_t cryptoId);
    /// What the frame says that prim is made of, over what its gaussians
    /// carry. A negative metallic, roughness or transmission leaves the
    /// gaussian's own, so a tint does not flatten a material that came out of
    /// a map. Read by the shading, never baked: nothing on disk is touched.
    void setSplatOverride(const render::SplatOverride& said);
    void clearSplatOverride(uint32_t cryptoId);
    void clearSplatOverrides();
    [[nodiscard]] std::vector<render::SplatOverride> splatOverrides() const;

    /// Every dome light on the stage, in prim order, with the image it carries.
    [[nodiscard]] std::vector<StageDome> domes() const;
    /// Put `texture` on that dome. Empty puts back whatever the stage
    /// authored, since the opinion is written to the session layer and
    /// clearing it is how a session opinion goes away.
    ///
    /// The prepared environment is keyed on the dome's record, so the sky's
    /// harmonics and its prefiltered chain are rebuilt on the next frame and
    /// not before: changing this costs one frame, not every frame.
    [[nodiscard]] Result<void> setDomeTexture(const std::string& prim, const std::string& texture);
    /// Turn that dome `degrees` about the stage's up axis. An environment is
    /// only right once it is turned, and turning it is also the quickest way
    /// to see that a reflection is reading the sky and not a constant.
    [[nodiscard]] Result<void> setDomeRotation(const std::string& prim, float degrees);

    /// Every light the stage authored, in prim order, those switched off
    /// included; the default lights a host adds are not the stage's.
    [[nodiscard]] std::vector<StageLight> lights() const;
    /// Switch that light on or off. Off deactivates the prim in the session
    /// layer, so Hydra removes the light as if it had never been authored;
    /// on clears that opinion, and asserts it only where the stage itself
    /// authored the light inactive. A dome switched off takes its sky with
    /// it, background included.
    [[nodiscard]] Result<void> setLightOn(const std::string& prim, bool on);

    /// WHAT A PATH'S BOUNCE MEETS, WHERE IT IS KNOWN ALREADY (technique::
    /// PathSettings::sceneCache): `cells` holds, a cell of a cube of `side`
    /// an axis from `min` and `cell` across, the light leaving the surfaces
    /// there (float4; a over 0 where it holds any), then `planes - 1` planes
    /// more for the light groups asked for, in their order. A path traced
    /// frame's bounce that lands in a cell holding light takes it and ends.
    /// An invalid buffer: none. Set between frames; each call is read anew.
    void setSceneCache(const gpu::Buffer& cells, uint32_t side, uint32_t planes, const std::array<float, 3>& min,
                       float cell);

    /// WHAT WHOEVER ASKS FOR THE FRAME HOLDS OF IT ALREADY (technique::
    /// PathSettings::held): `held` is a float4 a pixel, bottom row first as the frame's own buffers are, its w
    /// the view depth of the surface held there (0: none) and its rgb the
    /// surface's colour. A path traced frame's pixel whose first hit is
    /// within `tolerance` of that depth, as a share of it, is given the
    /// colour and traces no path. An invalid buffer or a tolerance of 0:
    /// none. Set between frames; each call is read anew and starts the frame.
    void setPathHeld(const gpu::Buffer& held, float tolerance);

    /// The light at `prim` put in the light group `group` (`athenea:lightGroup`),
    /// as a session opinion: what it lights is gathered in the output
    /// `lightGroup:<group>` of a frame that asks for it (requestOutputs), and
    /// `displaySource("lightGroup:<group>")` is that plane.
    /// `displaySource("lightGroupRest")` is what no group asked for holds of
    /// a path traced frame (the lights in none, what glows), from the same
    /// paths: the frame is that and the groups' planes.
    [[nodiscard]] Result<void> setLightGroup(const std::string& prim, const std::string& group);

    /// THE STAGE'S LAMPS (LightGroups.h): its light groups and states, read
    /// from its Scopes when it was opened or a variant recomposed it.
    [[nodiscard]] const LightRig& lightRig() const;
    /// `athenea:lightState`: the state whose levels the groups take; empty
    /// puts each group back at its `initialOn`. A name the stage does not
    /// carry is said so and taken as empty.
    void setLightState(const std::string& state);
    [[nodiscard]] std::string lightState() const;
    /// `athenea:lightLevel:<group>`: a level that stands over the state's
    /// (0 off, 1 the group's radiance, more for a lamp shared between two
    /// functions -- a brake lamp at four times the tail lamp). Nothing puts
    /// the state's back.
    void setLightLevel(const std::string& group, std::optional<float> level);
    /// Every group's level as the next frame takes it: the state's, and the
    /// levels set over it.
    [[nodiscard]] std::map<std::string, float> lightLevels() const;

    /// The interval the stage's animation occupies: the first and last time
    /// code any authored attribute has a sample at, narrowed to the stage's
    /// declared start and end where it declares them. A stage with nothing
    /// animated gets the declared interval, and one that declares nothing
    /// either gets {0, 0}.
    ///
    /// It is what a timeline should show: the declared interval belongs to the
    /// root layer, so a stage that composes one animation of thirty frames out
    /// of seventy in a variant set still declares the longest of them.
    [[nodiscard]] std::pair<double, double> animationRange() const;

    /// A UsdRender settings prim, as Hydra's renderSettings bprim holds it
    /// once it is made the scene's active one and synced: its products and
    /// vars, purposes, colour space and `athenea:` settings.
    [[nodiscard]] Result<RenderSettingsInfo> renderSettings(const std::string& path);
    /// Renders every product of that settings prim -- each at its own
    /// resolution from its own camera, its vars as the layers of one OpenEXR
    /// written where `productName` says (relative to `directory`), 32-bit
    /// floats unless `athenea:exrHalf` is set -- with `includedPurposes` as the
    /// render tags and its `athenea:` settings applied. Returns the files written.
    [[nodiscard]] Result<std::vector<std::filesystem::path>> renderProducts(const std::string& path, double time,
                                                                            const std::filesystem::path& directory = {});
    /// The purposes the next renders draw ("default", "render", "proxy",
    /// "guide"): Hydra's render tags. Empty: default and render.
    void setIncludedPurposes(const std::vector<std::string>& purposes);
    /// The material binding purposes the next renders resolve, in order, as
    /// a settings prim's `materialBindingPurposes` lists them ("full",
    /// "preview", "" for the all-purpose binding). Empty: "full", then "".
    /// The first named purpose is the one looked for, the all-purpose
    /// binding the fallback: a second named purpose is not consulted.
    void setMaterialBindingPurposes(const std::vector<std::string>& purposes);

    /// The stage's timeCodesPerSecond and startTimeCode: how a frame on a
    /// clock maps to a USD time.
    [[nodiscard]] double timeCodesPerSecond() const;
    [[nodiscard]] double startTimeCode() const;

    /// WHAT RUNNING SHORT OF DEVICE MEMORY HAS COST SO FAR
    /// (usd::Engine::relieveMemory, and splat shadows skipped for a budget
    /// they would not fit): how many times, the last, and how many levels of
    /// detail coarser than asked the engine draws now.
    struct MemoryRelief {
        uint32_t    times = 0;
        std::string last;
        uint32_t    lodBias = 0;
    };
    [[nodiscard]] MemoryRelief memoryRelief() const;
    /// What a host does when something of its own ran out of device memory
    /// beside the stage (athenea view's display pass): the engine gives back
    /// what it can and one thing more. What it did, or empty for nothing left.
    [[nodiscard]] std::string relieveMemory();

private:
    [[nodiscard]] Result<void> executeUntilGathered(uint32_t width, uint32_t height);
    StageRenderer();
    [[nodiscard]] Result<void> aim(const std::string& camera, double time, const std::string& technique);
    [[nodiscard]] Result<void> aim(const render::Camera& camera, double time, uint32_t width, uint32_t height,
                                   const std::string& technique);
    [[nodiscard]] Result<void> execute(uint32_t width, uint32_t height);
    [[nodiscard]] Result<StageImage> readImage(uint32_t width, uint32_t height);
    [[nodiscard]] const render::RenderTargets* lastTargets() const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// A LAMP AS A FILE AUTHORS IT, for whoever lights something other than a
/// stage with it (`neural-scene render --lamps`): where it stands in the
/// world, the way it sends (UsdLux's -z), and its radiance -- intensity
/// times two to the exposure times colour, which is what a light that is not
/// normalised sends.
struct StageLamp {
    std::string           prim;
    bool                  distant = false;      ///< a DistantLight; otherwise a SphereLight
    std::array<double, 3> position{};
    std::array<double, 3> sends{0.0, 0.0, -1.0};
    float                 radius = 0.0F;        ///< a sphere's, in the world's units
    float                 cone = -1.0F;         ///< shaping:cone:angle, degrees; under 0: none
    float                 angle = 0.0F;         ///< a distant light's, degrees across
    std::array<float, 3>  radiance{};
};

/// The sphere and distant lights of the USD file at `file`, at `time`, in
/// prim order. `skipped` counts the lights that are neither, or that are
/// normalised, or switched off: nothing is made of those.
[[nodiscard]] Result<std::vector<StageLamp>> readStageLamps(const std::filesystem::path& file, double time,
                                                            uint32_t& skipped);

}   // namespace athenea::usd
