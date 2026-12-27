// Copyright (c) 2026 jesus luque.
//
// The splat rasteriser: global depth sort, stable tile sort, per-pixel blend,
// no per-tile capacity. The stages are described in shaders/athenea/splat/frame.slang.
#pragma once

#include <array>
#include <string>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "athenea/core/Result.h"
#include "athenea/gpu/AsyncReadback.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/RasterKernel.h"
#include "athenea/gpu/Texture.h"
#include "athenea/gpu/algo/PrefixSum.h"
#include "athenea/gpu/algo/RadixSort.h"
#include "athenea/render/NeuralAppearance.h"
#include "athenea/render/Camera.h"
#include "athenea/render/Flatten.h"
#include "athenea/render/Points.h"
#include "athenea/render/SplatVolume.h"
#include "athenea/scene/GpuClouds.h"

namespace athenea::gpu {
class CommandBatch;
class ShaderLibrary;
}

namespace athenea::render {

/// A selection volume in a cloud's own space, what happens to the splats in
/// it, and a grade: openFXplayer's SplatEdit. The rule is written once, in
/// shaders/athenea/common/edit.slang; every splat renderer reads it.
struct SplatEdit {
    enum class Shape : uint32_t { Box = 0, Sphere = 1 };
    enum class Mode : uint32_t { Keep = 0, Remove = 1, Grade = 2 };
    bool                 active = false;
    Shape                shape = Shape::Box;
    Mode                 mode = Mode::Grade;
    std::array<float, 3> centre{0, 0, 0};
    /// Half extents of the box; radius of the sphere in x.
    std::array<float, 3> size{1, 1, 1};
    std::array<float, 3> tint{1, 1, 1};
    float                saturation = 1.0F;
    float                brightness = 1.0F;
    /// Multiplies the opacity of what the volume selects.
    float                opacity = 1.0F;
    /// Wherever the volume is: below this opacity a splat goes (0: off).
    float                minOpacity = 0.0F;
    /// Wherever the volume is: longer than this on its longest axis, in the
    /// cloud's units, a splat goes (0: off).
    float                maxScale = 0.0F;
    /// The volume test turned round.
    bool                 invert = false;
};

/// WHAT A FRAME SAYS A PRIM IS MADE OF, over what its gaussians carry.
///
/// A converted cloud keeps the prim each gaussian came from -- the id the
/// Cryptomatte writes -- so the id a picked pixel hands back selects every
/// gaussian that stood on one material when the mesh was walked. A row keyed
/// on that id is therefore a material override a host can address by
/// clicking, which is what `athenea view` does with it.
///
/// It is read by the shading, never baked: the cloud's `pbr` and colours stay
/// as the file wrote them and nothing on disk is touched. A negative value
/// means "leave what the gaussian carries", so a prim whose roughness came
/// out of a map is not flattened by a tint.
struct SplatOverride {
    uint32_t             id = 0;
    float                metallic = -1.0F;
    float                roughness = -1.0F;
    float                transmission = -1.0F;
    std::array<float, 3> tint{1.0F, 1.0F, 1.0F};
    /// The tint is the colour rather than a factor on it.
    bool                 replaceColour = false;
    /// MAPS LAID ON BY THREE PLANES (athenea/common/splat_override.slang): a
    /// captured cloud has no texture coordinates, so each image is projected
    /// along the world's three axes and the three mixed by the shading
    /// normal. Empty: no map. The albedo is read in its file's colour space
    /// and takes `replaceColour` as the tint does; the roughness map's green
    /// channel is read, times `roughness` where that is not negative; the
    /// normal map is tangent space in each plane. A host resolves the paths;
    /// the rasteriser sees only what they were turned into.
    std::string          albedoMap;
    std::string          roughnessMap;
    std::string          normalMap;
    /// How much of the world one repeat of the images covers, metres.
    float                metresPerTile = 1.0F;
    /// The images turned within each plane, degrees.
    float                rotationDegrees = 0.0F;
    /// The exponent on |n| that mixes the three planes: higher, sharper seams.
    float                sharpness = 4.0F;
    /// Scales the normal map's slopes; 0 flattens it.
    float                normalStrength = 1.0F;
    /// The share of the prim's diffuse that scatters inside, 0 to 1: its
    /// transfer already holds that light, so a sun's and a lamp's direct
    /// cosines are this much less. Filled from the cloud's own table.
    float                subsurface = 0.0F;

    [[nodiscard]] bool hasMaps() const noexcept {
        return !albedoMap.empty() || !roughnessMap.empty() || !normalMap.empty();
    }
};

class NeuralWall;

/// WHAT AN INSTANCED CLOUD DRAWS OF EACH INSTANCE (splat/splat_instances.slang):
/// the defaults are the Unreal plugin's (r.Gaussians.Instancing.*), so a
/// stage draws alike in both.
struct SplatInstancing {
    /// Gaussians a pixel of the circle an instance's bounds cover on the
    /// screen; 0 draws every instance in view whole.
    float    splatsPerPixel = 4.0F;
    uint32_t least = 64;            ///< the fewest an instance in view draws
    uint32_t budget = 5u << 20;     ///< the most pairs all of them draw together; past it, each fewer in proportion
    float    maxWiden = 6.0F;       ///< how much wider a gaussian is drawn, at most, where fewer are drawn
    float    widenPower = 0.35F;     ///< (gaussians / drawn)^this is how much wider
    float    time = 0.0F;           ///< seconds, for an instance's own spin (custom data 13, 14)
    /// Which gaussians an instance's material is for: 0 all, 1 the cloud's
    /// glass (its transmission), 2 what is not glass, 3 those whose colour's
    /// chroma is within `maskTolerance` of `maskColour`'s.
    uint32_t mask = 0;
    std::array<float, 3> maskColour{1.0F, 1.0F, 1.0F};
    float    maskTolerance = 0.25F;
};

struct SplatInstance {
    const scene::GpuSplats* splats = nullptr;
    Mat4                    objectToWorld = Mat4::identity();
    SplatEdit               edit;
    /// AtheneaSplatLightingAPI: relight these splats from the scene's lights
    /// instead of showing the radiance they were baked with.
    bool                    relight = false;
    /// `primvars:athenea:splat:litBody`: the colours are light already -- the body
    /// of the material with this scene's light on it, which is what
    /// `athenea mesh2splat` bakes -- so relighting adds the polish and nothing
    /// else. Without it the colours are an albedo and relighting lights them.
    bool                    litBody = false;
    /// The categories this cloud belongs to, one bit each, as a mesh instance
    /// carries them: a light reaches it only where its link says so.
    uint64_t                categories = 0;
    /// WHETHER A GAUSSIAN MAY REFLECT THE CLOUD IT BELONGS TO.
    ///
    /// The polish reads the prepared sky along the mirror direction, which is
    /// right for a gaussian with nothing in front of it and wrong for one
    /// facing its own asset. With this, a ray is cast into the cloud's own
    /// tree and what it meets is what the gaussian reflects -- one ray a
    /// gaussian a frame, and only where the route can trace.
    bool                    reflectCloud = false;
    /// The per-prim overrides above, four float4 a row and then their maps, as
    /// `athenea/common/splat_override.slang` reads them. Null or zero rows: the
    /// cloud's own values stand.
    const gpu::Buffer*      overrides = nullptr;
    uint32_t                overrideCount = 0;
    /// THE INDEX OF REFRACTION OF WHAT THIS CLOUD TRANSMITS, 0 for none.
    /// `primvars:athenea:splat:ior`. Where it is set, the transmitted half of a
    /// gaussian's body looks along the bent direction rather than straight
    /// back, which is what makes a glass ball show the room turned.
    float                   ior = 0.0F;
    /// WHETHER THE INDIRECT HALF OF A TRANSFER IS ADDED. A cloud that carries
    /// one is drawn with it or without at the frame's word, so what the
    /// interreflection is worth can be measured on the same cloud.
    bool                    transferIndirect = true;
    /// UNDER A SHUTTER. What a skeleton moved each splat over it, in the
    /// cloud's own space, two words of halves a splat (`splat_skin.slang`
    /// writes it). Null: nothing but the transform moves. It is per frame and
    /// per instance, which is why it is here and not on `scene::GpuSplats`.
    const gpu::Buffer*      motion = nullptr;
    /// The shutter over the span that displacement was measured on: Hydra
    /// hands back the authored samples bracketing the shutter, not the
    /// shutter's own ends, and a pose a frame apart under a 180 degree
    /// shutter has to be halved.
    float                   motionScale = 1.0F;
    /// Object to view, the difference over the shutter: the camera's motion
    /// and this prim's, together. Zero: neither moves.
    std::array<float, 12>   viewStep{};
    /// A NEURAL APPEARANCE (NeuralAppearance.h): this cloud's colours from a
    /// latent a gaussian and one network rather than from its harmonics,
    /// written over what the projection made of them. Of this cloud, gaussian
    /// for gaussian; a cut of levels of detail has none. Null: its harmonics.
    const NeuralCloud*      neural = nullptr;
    /// The lights a lit neural cloud is drawn under (`NeuralCloud::lit`):
    /// `neuralLightCount` of them, at most `kNeuralLights`, the answer to
    /// each summed. Null: one white light from +z. Where the frame casts
    /// shadows they are the frame's lights, in that order.
    const NeuralLight*      neuralLight = nullptr;
    uint32_t                neuralLightCount = 1;
    /// A WALL OF LIGHT THE CLOUD STANDS BEFORE (NeuralWall.h): what the
    /// picture the wall shows adds to each gaussian's colour, read off the
    /// wall's mip chain where the gaussian learnt to. The wall's reads are
    /// this cloud's, gaussian for gaussian. Null: none.
    NeuralWall*             wall = nullptr;
    /// `primvars:athenea:splat:catcher`: a shadow catcher (athenea mesh2splat
    /// --shadow-catcher), projected by a kernel of its own: black, as opaque
    /// as what its object took of the light reaching it.
    bool                    catcher = false;
    /// `primvars:athenea:splat:lightCatcher`: a light catcher (athenea
    /// mesh2splat --light-catcher), projected by a kernel of its own: its
    /// colour the lamps' layers alone, added over what is drawn behind it.
    bool                    lightCatcher = false;
    /// THE LAMPS' WEIGHTS, a float4 a light layer of the cloud
    /// (`scene::GpuSplats::lightLayers`), `GpuSplats::kMaxLightGroups` of
    /// them: linear rgb, the group's level times its radiance and colour.
    /// Null: the layers are not added. Per frame and per instance, which is
    /// why it is here and not on the cloud; handed to the projection in its
    /// constants (FrameParams::lightWeights), not as a buffer, since the TX
    /// projection binds as many buffers as Metal allows.
    const float*            lightWeights = nullptr;
    /// A MEDIUM: what the stage says of a cloud whose gaussians carry an
    /// extinction (`scene::GpuSplats::hasVolume`), and the radiance a frame
    /// baked for them. Read only for such a cloud, which is drawn by its
    /// optical depth along each pixel's ray (splat/splat_volume.slang).
    SplatVolume             volume;
    /// ONE CLOUD DRAWN MANY TIMES: a ParticleField under a PointInstancer or
    /// native instancing. `instanceRows` holds each instance's transform
    /// before `objectToWorld` (the prototype's own), three float4 rows an
    /// instance, as `world::InstanceChain` composes it; null, the cloud is
    /// drawn once. `instanceData` is `instanceDataFloats` floats an instance
    /// of its own material (`athenea:instanceData`, the Unreal plugin's
    /// sixteen custom data). Drawn by the rasteriser in one dispatch, each
    /// instance with as many gaussians as its size on the screen asks for
    /// (splat/splat_instances.slang); see `isInstanced` for what it covers.
    const gpu::Buffer*      instanceRows = nullptr;
    uint32_t                instanceCount = 0;
    const gpu::Buffer*      instanceData = nullptr;
    uint32_t                instanceDataFloats = 0;
    SplatInstancing         instancing;
};

/// Whether a cloud is drawn as instances (`SplatInstance::instanceRows`):
/// one with instances, and none of what is drawn by a kernel of its own a
/// cloud -- a medium, a catcher, a cloud drawn by its latents or a wall.
/// Such a cloud under an instancer is drawn once, at `objectToWorld`.
[[nodiscard]] bool isInstanced(const SplatInstance& instance) noexcept;

/// The projection slots a cloud takes in a frame: its gaussians, or for an
/// instanced one the pairs reserved for its instances -- all their gaussians,
/// up to `SplatInstancing::budget`.
[[nodiscard]] uint32_t splatSlotsOf(const SplatInstance& instance) noexcept;

/// The frame's lights, as a renderer that must not depend on the light module
/// can take them: the records buffer light::LightTable uploads, how many there
/// are, and the total power their cumulative shares are of. Splats relight
/// from these where their prim asked for it (AtheneaSplatLightingAPI).
struct SplatLights {
    const gpu::Buffer* records = nullptr;
    uint32_t           count = 0;

    /// Where a relit splat's shadow ray traces: the proxies the Gaussian ray
    /// tracer built for this frame (`GaussianRayTracer::shadowScene`, the
    /// Hardware route). Null: a relit splat takes the light whole, as it did
    /// before there was a ray to ask with.
    rhi::IAccelerationStructure* shadowTlas = nullptr;
    const gpu::Buffer*           shadowFrames = nullptr;
    const gpu::Buffer*           shadowColours = nullptr;
    const gpu::Buffer*           shadowInstanceData = nullptr;
    const gpu::Buffer*           shadowInstanceIndices = nullptr;
    /// Where a shadow ray starts, in the splat's own sigmas (a captured
    /// surface is a crowd of overlapping Gaussians), and where it gives up.
    float                        shadowOffset = 3.0F;
    float                        shadowCut = 1.0e-3F;
    /// WHAT REACHES EACH SPLAT FROM EACH LIGHT, MEASURED BEFORE THE FRAME:
    /// one float a splat a light, `visibilityLights` a splat, in instance
    /// order (technique::SplatVisibility writes them from a cloud's baked
    /// fields). Set, the rasteriser takes these instead of tracing a shadow
    /// ray, and so can the traced route, which has no ray of its own.
    const gpu::Buffer*           visibilityFactors = nullptr;
    uint32_t                     visibilityLights = 0;
    /// THE SKY, PREPARED FOR A KERNEL THAT CANNOT SAMPLE IT
    /// (`technique::Environment`). A dome's image goes through the material
    /// texture table and the splat projection sits below material in the
    /// module order, so without this a cloud under an HDRI is lit by the
    /// dome's mean colour while the mesh beside it reflects the sky. Null:
    /// that is what happens, as it did before.
    const gpu::Buffer*           envTexels = nullptr;    ///< prefiltered octahedral levels
    const gpu::Buffer*           envSh = nullptr;        ///< nine float4 a dome
    const gpu::Buffer*           envOfLight = nullptr;   ///< a light's slice, or none
    uint32_t                     envLights = 0;          ///< lights `envOfLight` describes
    uint32_t                     envBaseSide = 0;        ///< octahedral side of level 0, as it was written
    /// The sun taken out of each dome: two float4 a slice, direction and
    /// solid angle then irradiance. Null, or a solid angle of 0, and the
    /// harmonics hold the whole sky as they did before.
    const gpu::Buffer*           envSun = nullptr;
    /// WHAT THESE LIGHTS AND THIS SKY ARE, as a number that changes whenever
    /// they do (light::LightTable::revision). 0 says nothing is known, and no
    /// cloud keeps what depends on them from one frame to the next.
    uint64_t                     revision = 0;
    /// THE MESH LIGHTS, as a relit splat reads them (technique::MeshLights,
    /// light/mesh_light_splat.slang): the clusters' rectangles, the cut of
    /// each cell of a grid of `meshCellSide` a side over the box `meshGridLo`
    /// to `meshGridHi`, `meshCutK` entries a cell. Null or 0: none.
    rhi::ITextureView*           meshRects = nullptr;
    rhi::ITextureView*           meshCells = nullptr;
    rhi::ITextureView*           ltc = nullptr;   ///< the LTC table (light::LtcTable)
    uint32_t                     meshCellSide = 0;
    uint32_t                     meshCutK = 0;
    std::array<float, 3>         meshGridLo{0.0F, 0.0F, 0.0F};
    std::array<float, 3>         meshGridHi{0.0F, 0.0F, 0.0F};
    [[nodiscard]] bool meshLights() const noexcept {
        return meshRects != nullptr && meshCells != nullptr && ltc != nullptr && meshCellSide > 0 && meshCutK > 0;
    }

    [[nodiscard]] bool environment() const noexcept {
        return envLights > 0 && envBaseSide > 0 && envTexels != nullptr && envSh != nullptr &&
               envOfLight != nullptr && envSun != nullptr;
    }

    [[nodiscard]] bool any() const noexcept { return records != nullptr && count > 0; }
    [[nodiscard]] bool shadows() const noexcept {
        return shadowTlas != nullptr && shadowFrames != nullptr && shadowColours != nullptr &&
               shadowInstanceData != nullptr && shadowInstanceIndices != nullptr;
    }
};

struct RenderSettings {
    uint32_t width = 1920;
    uint32_t height = 1080;
    /// THE MIP-SPLATTING FILTER'S COMPENSATION, for a cloud whose file does
    /// not say whether it was trained with it (GpuSplats::antialiased); one
    /// whose file says is drawn as it says.
    bool     antialias = true;
    /// Set: every cloud drawn with the compensation (true) or without
    /// (false), whatever its file says -- `athenea render --no-antialias`.
    std::optional<bool> antialiasOverride;
    /// A CLOUD DRAWN WITHOUT THE COMPENSATION PAYS FROM THE SIZE IT WAS MADE AT. Its discs were made this
    /// many pixels wide (sigma) for the eye that found them, to stand opaque there: one that projects that
    /// wide or wider keeps its opacity, and one that projects narrower -- the same scene from further, or at
    /// fewer pixels -- pays the filter's share over what a disc of the made size would pay. 0: such a cloud
    /// pays nothing however small it is drawn.
    float    madeSpread = 0.0f;
    /// SURFELS: a gaussian with a flat axis (a scale of exactly 0) drawn as
    /// the disc it is, by the ray through each pixel, with the 2DGS screen
    /// filter (docs/decisions.md, surfels). Off, it is the thin gaussian it
    /// projects to. A cloud with no flat axis draws the same either way.
    bool     surfels = true;
    /// THE SPLATS BY THE DEVICE'S RASTERISER (splat_quads.slang): a frame of
    /// plain gaussians drawn as a quad a visible splat, nearest first, in
    /// place of the pairs, the tile sort and the blend. Taken where the
    /// frame is that -- no under layer, no points, no matte, no measured
    /// contribution, a mean depth, and every cloud a capture's (no relight,
    /// no catcher, no medium, no transfer) -- and the tiles draw anything
    /// else, and every frame of a device with no rasteriser (CUDA).
    /// `ATHENEA_SPLAT_QUADS` asks for it too. A surfel is drawn as the
    /// thin gaussian it projects to.
    bool     quads = false;
    uint32_t maxShDegree = 3;
    /// Premultiplied, linear. Transparent by default.
    std::array<float, 4> background{0, 0, 0, 0};
    enum class Depth { Mean, Threshold };
    Depth    depth = Depth::Mean;
    float    depthThreshold = 0.5F;
    /// ONE SURFACE'S GAUSSIANS AT A PIXEL, BY HOW NEAR THEY ARE AND NOT BY
    /// THEIR ORDER (over 0; splat_blend.slang). Discs a pixel apart and
    /// nearly opaque are blended front to back, and the one that comes first
    /// covers part of its neighbour: a scene made of a frame's pixels stands
    /// a part of a pixel aside of that frame, and blurred. With this the
    /// gaussians that follow one another within 5 % of a depth are one
    /// surface: together they cover what the blend says they cover, and its
    /// colour is theirs weighed by opacity times exp(-this * (d^2 - the
    /// least d^2)), d a centre's distance from the pixel in pixels -- the
    /// nearest centre's, softly. Only the colour: weights, depth, lifts and
    /// mattes are the blend's own. 0: the blend as it always was.
    float    surfaceNearest = 0.0F;
    /// CRYPTOMATTE. Keep, beside the colour, which prims covered each pixel
    /// and by how much: `RenderTargets::crypto`, the `CryptoObject` layers of
    /// the Cryptomatte specification. Only the clouds that carry per-gaussian
    /// ids (`scene::GpuSplats::crypto`, what `athenea mesh2splat` writes) and the
    /// under layer's own ids are named; a capture has no ancestry to name and
    /// is left out rather than named wrongly.
    bool     cryptomatte = false;
    /// THE TRACE. Keep, beside the colour, which gaussians each pixel is made
    /// of: `RenderTargets::trace` (shaders/athenea/splat/splat_trace.slang),
    /// the `kTraceSlots` heaviest of a pixel by slot, weight and view depth,
    /// with what the list had no room for and what closed the walk. A slot is
    /// a gaussian's place in the frame, `FrameStats::slotBases` of its
    /// instance plus its index in its cloud.
    bool     trace = false;
    /// DECODED ONCE A PIXEL rather than once a gaussian: 8, 16 or 32 feature
    /// channels of a neural cloud blended as its colour is
    /// (`RenderTargets::features`) and a perceptron run on each pixel's
    /// (`RenderTargets::decoded`; shaders/athenea/neural/neural_pixel.slang).
    /// 0: a neural cloud is decoded a gaussian at a time. Nothing fits this
    /// way yet: it is here to be timed against the other.
    uint32_t neuralFeatures = 0;
    /// KEPT FROM FRAME TO FRAME AND CAMERA TO CAMERA: a split neural cloud's
    /// matt part (`NeuralCloud::split`), which has no eye in it, is said once
    /// for all its gaussians and read by every frame after, this camera's or
    /// another's, until the cloud says gaussians changed (`NeuralCloud::touch`)
    /// or the frame's lights are others. A frame then runs one network a
    /// gaussian in view and not two. Off: a fit's frames, whose gaussians all
    /// move every step. A shadowed cloud's is kept only where what reaches
    /// its gaussians was measured before the frame and its lights carry a
    /// `revision`.
    bool     neuralKeep = false;
    /// A STILL FRAME: the caller says the camera, the clouds, where they
    /// stand and every setting that decides what is in view are the last
    /// frame's this rasteriser drew, and only colours have changed -- an LED
    /// wall showing its next picture, a light turned. The rasteriser then
    /// keeps what is in view, its order and the tiles' lists, and runs only
    /// the kernels that write colours and the blend. It checks the
    /// projection, the size and each cloud (its `revision`, its place) and
    /// draws the frame whole where any differs; a cloud's edit and the other
    /// settings are the caller's word. Only frames whose clouds are all
    /// drawn by their latents, with no points and nothing under them. A
    /// rasteriser holds one camera's frame: two still cameras are two
    /// rasterisers.
    bool     still = false;
    /// THE MATTE, SUMMED BY THE BLEND: what a lift told the frame's gaussians
    /// (`SplatLift::sums`, two uints a slot) read as each is blended, and a
    /// pixel's share of the mask over every gaussian of its walk written to
    /// `RenderTargets::matte`. `render::matteWhileBlending` sets these. It
    /// needs no trace. Null: no matte.
    const gpu::Buffer* matteLift = nullptr;
    bool               matteHard = false;
    float              matteThreshold = 0.5F;
    /// A PARAMETER OF THE GAUSSIANS DRAWN IN PLACE OF THEIR LIGHT (splat
    /// projection's `splatView`, splat_relight.slang's kSplatView*: albedo,
    /// roughness, normal, size, sky visibility, ...); 0 draws the light.
    uint32_t splatView = 0;
    /// Wait after every stage so `FrameStats` times each one. Slower; for bench.
    bool     timeStages = false;
    /// READ THE FRAME'S COUNTS ON THE HOST (true, the default): how many
    /// splats are visible and how many (tile, splat) pairs they make are read
    /// back between the projection and the sorts -- two host waits -- and
    /// everything after is sized exactly. False leaves the frame in flight:
    /// the sorts, the gather, the emit and the ranges are dispatched for the
    /// most there can be and read the counts on the device (RadixSort's and
    /// PrefixSum's device-sized forms); `FrameStats::visible` and `pairs` are
    /// then those of the newest frame the device has finished, copied out
    /// without waiting. The pairs are the one thing sized before they are
    /// known: a frame that made more than the buffers hold is drawn short of
    /// them -- the pairs past the capacity are not drawn, that frame only --
    /// and the buffers grow for the next (`pairOverflows`). The image is
    /// otherwise the one the default draws, bit for bit.
    bool     waitForCounts = true;
    /// COUNT WHAT THE FRAME DID on the device -- why each culled splat was
    /// culled, the most tiles one touched, what each cloud kept -- and copy
    /// it out without waiting: `TileRasterizer::latestCounters` hands back
    /// the newest frame the device has finished, tagged `countersTag`. Four
    /// small dispatches and a copy; off, nothing is counted.
    bool     countSplats = false;
    uint64_t countersTag = 0;
    /// BLENDED AS A STANDARD VIEWER BLENDS: every splat sRGB-encoded before
    /// the blend and the pixel decoded after it (Spark, SuperSplat, the 3DGS
    /// rasteriser), for measuring a file written for them. False: linear
    /// light, as every frame of this engine.
    bool     displayBlend = false;
    /// FLATTEN INSTEAD OF DRAWING (`athenea flatten`, Flatten.h): every relit
    /// cloud that carries a TX transfer, and every shadow catcher, shaded from
    /// `flatten->settings.directions` directions and fitted to degree 3
    /// harmonics into `flatten->clouds`. Nothing is drawn: `targets` is left
    /// as it was.
    SplatFlatten* flatten = nullptr;
    /// WHAT EACH SPLAT GAVE THE FRAME, added in: a uint per slot (the
    /// instances' splats one after another), the transmittance times alpha
    /// it blended with summed over its pixels, in 1/4096 of a pixel. Never
    /// cleared here, so frames from many cameras sum into it -- what `athenea
    /// decimate --drop-hidden` prunes by. Null: nothing is counted.
    gpu::Buffer* contribution = nullptr;
    /// What `contribution` counts: 1 the weight above; 2 the squared error
    /// taking each splat away would leave in its pixels, in 2^-24 (a pixel
    /// capped at one) as two uint a slot (low, high), against `finalColour` -- the frame drawn whole from
    /// the same camera, float4 a pixel as `RenderTargets::colour` holds it.
    /// 4 a loss's derivative with respect to each gaussian's colour
    /// (NeuralFit.h): four words a slot -- three signed, the weight times
    /// `finalColour` -- here the loss's derivative at each pixel -- in 1/256.
    /// 3 a mask lifted to the gaussians (SplatLift.h): two uint a slot, the
    /// weight times `liftMask` and the weight, in 1/1024 of a pixel, over
    /// every gaussian of every pixel's walk.
    uint32_t           contributionMode = 1;
    const gpu::Buffer* finalColour = nullptr;
    /// Mode 3's mask: one float a pixel of this frame, 0 to 1.
    const gpu::Buffer* liftMask = nullptr;
};

/// WHAT A FRAME OF SPLATS DID, as the device counted it
/// (splat_frame_counters.slang): read a frame or two after it was drawn.
struct SplatCounters {
    /// Clouds counted one by one; the rest are only in the totals.
    static constexpr uint32_t kMaxClouds = 64;
    static constexpr uint32_t kWords = 16 + 2 * kMaxClouds;
    /// Why a splat was culled, in frame.slang's numbering.
    enum Cull : uint32_t {
        Unprojected = 0,   ///< a slot no splat projection wrote
        Edit,              ///< removed by its prim's SplatEdit
        Depth,             ///< nearer than the near plane or past the far one
        Degenerate,        ///< a footprint of no area
        Faint,             ///< under 1/255 of opacity once spread
        Offscreen,         ///< its footprint lies outside the frame
        NoTile,            ///< in the frame, but no tile meets its ellipse
        Reasons,
    };
    uint64_t tag = 0;        ///< the counted frame's `RenderSettings::countersTag`
    uint32_t slots = 0;      ///< splats counted
    uint32_t visible = 0;    ///< kept: what the depth sort sorts
    uint32_t pairs = 0;      ///< (tile, splat) pairs: what the tile sort sorts
    uint32_t maxTiles = 0;   ///< the most tiles one splat touched
    std::array<uint32_t, Reasons> culled{};
    struct Cloud {
        uint32_t visible = 0;
        uint32_t pairs = 0;
    };
    std::vector<Cloud> clouds;   ///< by instance, in the order the frame was given them
};

/// The trace's size, as shaders/athenea/splat/splat_trace.slang has it: the
/// gaussians a pixel names, and the uints a pixel takes.
inline constexpr uint32_t kTraceSlots = 4;
inline constexpr uint32_t kTraceWords = kTraceSlots * 2 + kTraceSlots / 2 + 1;

struct FrameStats {
    uint32_t splats = 0;
    uint32_t visible = 0;
    uint32_t pairs = 0;
    bool     still = false;   ///< the frame kept the last one's geometry (`RenderSettings::still`)
    double   projectMs = 0, depthSortMs = 0, countsMs = 0, emitMs = 0, tileSortMs = 0,
             blendMs = 0, totalMs = 0;
    /// Where each instance's gaussians start among the frame's slots, in the
    /// order the instances were given (an instance with no cloud takes none):
    /// what turns a slot of `RenderTargets::trace` into (instance, gaussian).
    std::vector<uint32_t> slotBases;
    /// With `RenderSettings::waitForCounts` off: which frame `visible` and
    /// `pairs` are of (1 the first this rasteriser drew; 0 none finished
    /// yet), and how many frames so far made more pairs than the buffers
    /// held -- each drawn short of them, the buffers grown after.
    uint64_t countsOfFrame = 0;
    uint64_t pairOverflows = 0;
};

/// The images a frame writes: bottom row first, width * height.
struct RenderTargets {
    uint32_t    width = 0;
    uint32_t    height = 0;
    gpu::Buffer colour;   ///< float4, premultiplied, linear
    gpu::Buffer depth;    ///< float, view z
    /// THE CRYPTOMATTE, where the frame asked for one: three float4 a pixel,
    /// layer after layer (`crypto[layer * width * height + pixel]`), each
    /// (id, coverage, id, coverage) in descending coverage. The ids are
    /// `athenea::core::cryptomatteId` values, carried as the floats their bits are.
    gpu::Buffer crypto;
    /// The id of the opaque surface this layer drew, one uint a pixel: what a
    /// layer under the splats hands the blend so its coverage is named. Empty
    /// where nothing wrote ids.
    gpu::Buffer cryptoIds;
    /// THE TRACE, where the frame asked for one: `kTraceWords` uints a pixel,
    /// plane after plane (`trace[word * width * height + pixel]`), laid out
    /// as splat_trace.slang says; a pixel nothing reached holds its first word alone.
    gpu::Buffer trace;
    /// The feature sums a pixel-decoded frame keeps (`neuralFeatures / 2`
    /// uints a pixel, two halves each, a plane a word) and what the decoder
    /// made of them (float4, as `colour`).
    gpu::Buffer features;
    gpu::Buffer decoded;
    /// The matte a frame summed as it blended (`RenderSettings::matteLift`): one float a pixel.
    gpu::Buffer matte;

    [[nodiscard]] bool hasCrypto() const noexcept { return crypto.valid(); }
    [[nodiscard]] bool hasTrace() const noexcept { return trace.valid(); }
};

class TileRasterizer {
public:
    [[nodiscard]] static Result<TileRasterizer> create(gpu::ShaderLibrary& library);

    /// What reached each splat from each light in the last frame that cast
    /// splat shadows: one float a (slot, light), `shadowFactorLights()` a
    /// slot. For whoever walks that frame backwards (NeuralFit).
    [[nodiscard]] const gpu::Buffer& shadowFactors() const noexcept { return shadowFactors_; }
    [[nodiscard]] uint32_t shadowFactorLights() const noexcept { return shadowFactorLights_; }

    /// `points` are drawn as opaque discs in the same depth order as the
    /// splats. `under`, when given, is an opaque layer (a rasterised point
    /// layer of the same size) the splats are composited over and cut by.
    [[nodiscard]] Result<FrameStats> render(const Camera& camera,
                                            std::span<const SplatInstance> instances,
                                            const RenderSettings& settings, RenderTargets& targets,
                                            std::span<const PointInstance> points = {},
                                            const RenderTargets* under = nullptr,
                                            const SplatLights* lights = nullptr);
    /// THE LAST FRAME IN FLIGHT'S TOTALS where the device wrote them:
    /// (visible, pairs), two uints its last pass leaves (zeros for a frame
    /// of no splats), and the pairs its buffers held: a frame whose pairs
    /// passed them was drawn short. What a frame handed on with its fence
    /// carries beside it, so a reader knows without asking the host.
    /// Invalid before the first frame in flight. The frame thread.
    [[nodiscard]] const gpu::Buffer& frameTotals() const noexcept { return frameTotals_; }
    [[nodiscard]] uint32_t drawnPairCapacity() const noexcept { return drawnCapacity_; }

    /// The same, from a projection someone else computed (a Hydra host).
    [[nodiscard]] Result<FrameStats> render(const Projection& projection,
                                            std::span<const SplatInstance> instances,
                                            const RenderSettings& settings, RenderTargets& targets,
                                            std::span<const PointInstance> points = {},
                                            const RenderTargets* under = nullptr,
                                            const SplatLights* lights = nullptr);

    /// The newest frame drawn with `RenderSettings::countSplats` that the
    /// device has finished, or nothing yet. Never waits.
    [[nodiscard]] std::optional<SplatCounters> latestCounters();

    /// Gives back the buffers a frame grew into (projections, sort keys,
    /// tile pairs), which the next frame makes again; from then on they
    /// grow to what a frame needs and no further, rather than half as much
    /// again. What a device that ran out of memory is asked to do first.
    void releaseScratch();

private:
    [[nodiscard]] Result<void> countFrame(gpu::CommandBatch& batch, std::span<const SplatInstance> instances,
                                          uint32_t splatSlots, uint32_t all);
    [[nodiscard]] Result<void> reserveSplats(uint32_t count);
    [[nodiscard]] Result<void> reservePairs(uint32_t count);
    [[nodiscard]] Result<void> reserveTargets(RenderTargets& targets, uint32_t width,
                                              uint32_t height, uint32_t tiles, bool crypto, bool trace);

    gpu::Device*       device_ = nullptr;
    gpu::ShaderLibrary* library_ = nullptr;
    gpu::PrefixSum     prefix_;
    gpu::RadixSort     sort_;
    gpu::ComputeKernel touchedSum_;   ///< the frame's pairs, summed (splat_touched_total)
    gpu::ComputeKernel project_;
    /// The same with the transfer's shading compiled out, for a cloud that
    /// carries none (splat_project.slang's projectSplat says why).
    gpu::ComputeKernel projectPlain_;
    /// And for a cloud with the first transfer (no cells): the TX transfer's
    /// shading compiled out of it too.
    gpu::ComputeKernel projectFirst_;
    /// A shadow catcher's (splatProjectCatcher): black, as opaque as what
    /// its object took, no relighting.
    gpu::ComputeKernel projectCatcher_;
    /// A light catcher's (splatProjectLightCatcher): the lamps' layers, added.
    gpu::ComputeKernel projectLightCatcher_;
    /// A medium's (splat_volume.slang): the ray's exact optical depth through
    /// each gaussian, the radiance a frame baked for it.
    gpu::ComputeKernel projectVolume_;
    /// AN INSTANCED CLOUD'S INSTANCES (splat_instances.slang): each one's
    /// place and how many it asks for, the budget shared out, its record.
    gpu::ComputeKernel instancesWant_;
    gpu::ComputeKernel instancesShare_;
    gpu::ComputeKernel instancesRecord_;
    /// What an instanced cloud's selection works in, one set an instanced
    /// cloud of the frame (each read by its own projection in the same
    /// submission, so none is shared), grown as a frame needs.
    struct InstanceScratch {
        gpu::Buffer places;        ///< 3 float4 an instance
        gpu::Buffer wanted;        ///< uint an instance
        gpu::Buffer wantedStart;
        gpu::Buffer wantedTotal;   ///< one uint
        gpu::Buffer drawn;
        gpu::Buffer drawnStart;
        gpu::Buffer drawnTotal;
        gpu::Buffer records;       ///< 1 + kInstanceRecord float4 an instance
        uint32_t    capacity = 0;  ///< instances it holds
    };
    std::vector<InstanceScratch> instanceScratch_;
    gpu::Buffer        emptyInstanceRecords_;   ///< bound where a cloud is drawn once
    gpu::Buffer        emptyInstanceData_;      ///< bound where instances carry no custom data
    /// Runs the selection for one instanced cloud into `scratch`.
    [[nodiscard]] Result<void> selectInstances(gpu::CommandBatch& batch, const SplatInstance& instance,
                                               const Projection& projection, uint32_t width, uint32_t height,
                                               InstanceScratch& scratch);
    bool               volumeOrthoSaid_ = false;
    /// A transfer cloud's view-independent terms, a splat each, kept while
    /// the lights, the sky, the cloud and its place stand (`txCaches_`).
    gpu::ComputeKernel viewless_;
    /// A shadow catcher's share, a gaussian each, kept the same way.
    gpu::ComputeKernel catcherViewless_;
    gpu::ComputeKernel flatten_;
    gpu::ComputeKernel flattenCatcher_;
    gpu::Buffer        emptyFlat_;   ///< bound where a frame flattens nothing
    gpu::Buffer        emptyFlatOut_; ///< the records slot where a frame flattens nothing
    bool               flattenMade_ = false;
    /// `--facing`: the cloud's depth seen from the facing point, six faces
    /// (facingCube), and the copy of a face into it.
    gpu::ComputeKernel facingGather_;
    bool               facingGatherMade_ = false;
    gpu::Buffer        facingDepth_;
    [[nodiscard]] Result<void> facingCube(std::span<const SplatInstance> instances, const RenderSettings& settings);
    struct TxCache {
        gpu::Buffer buffer;
        uint64_t    key = 0;
        uint64_t    seen = 0;   ///< the last frame that drew the cloud
    };
    uint64_t                                             frameOfCaches_ = 0;
    std::unordered_map<const scene::GpuSplats*, TxCache> txCaches_;
    gpu::ComputeKernel compact_;
    gpu::ComputeKernel pointsProject_;
    gpu::ComputeKernel gather_;
    gpu::ComputeKernel emit_;
    gpu::ComputeKernel clear_;
    gpu::ComputeKernel ranges_;
    gpu::ComputeKernel blend_;
    gpu::ComputeKernel blendComposite_;
    gpu::ComputeKernel blendCrypto_;
    gpu::ComputeKernel blendCompositeCrypto_;
    gpu::ComputeKernel neuralShade_;
    gpu::ComputeKernel neuralMatt_;
    gpu::ComputeKernel neuralMattDone_;
    /// A split neural cloud's matt part as it was last said, a float4 a
    /// gaussian; `done` a chunk, the cloud's stamp it was said at; `key` what
    /// lights it was said under.
    struct MattCache {
        gpu::Buffer matt;
        gpu::Buffer done;
        uint64_t    key = 0;
        uint32_t    stamp = 0;
    };
    std::unordered_map<const NeuralCloud*, MattCache> mattCaches_;
    /// The last frame, for `RenderSettings::still`: what it was a frame of, and its counts.
    bool     stillValid_ = false;
    uint64_t stillKey_ = 0;
    uint32_t stillVisible_ = 0;
    uint32_t stillPairs_ = 0;
    gpu::ComputeKernel blendFeatures8_, blendFeatures16_, blendFeatures32_;
    gpu::ComputeKernel blendMatte_, blendMatteComposite_;
    gpu::ComputeKernel pixelFeatures_, pixelDecode_;
    gpu::Buffer        slotFeatures_;     ///< what each slot's gaussian gives the feature sums
    gpu::Buffer        pixelWeights_;     ///< the pixel decoder's network: zeros, until something fits it
    gpu::ComputeKernel blendTrace_;
    gpu::ComputeKernel blendTraceComposite_;
    gpu::ComputeKernel blendTraceCrypto_;
    gpu::ComputeKernel blendTraceCompositeCrypto_;
    /// RenderSettings::quads: its kernels and targets, made at the first
    /// frame that takes the route. `quadsAsked_`: the environment asks.
    bool               quadsAsked_ = false;
    bool               quadsMade_ = false;
    gpu::RasterKernel  quads_;
    gpu::RasterKernel  quadsFull_;   ///< the depth written where a pixel is full
    gpu::Texture       quadStop_;    ///< that depth
    gpu::ComputeKernel quadsResolve_;
    gpu::Texture       quadColour_, quadDepth_;

    bool     tight_ = false;   ///< grow to the need exactly (after releaseScratch)
    uint32_t splatCapacity_ = 0;
    uint32_t pairCapacity_ = 0;
    uint32_t tileCapacity_ = 0;
    gpu::Buffer proj_, tileRects_, tilesTouched_, visible_, depthKeys_;
    /// A slot each beside `proj_`: a TX transfer's reflection's slope across
    /// the footprint, read where the record is marked (frame.slang's kSlopeMark);
    /// then, from slot `splatCapacity_` on (`polishPlane`), a sharp record's
    /// base polish and its sun weights (kSharpMark). One buffer, so the TX
    /// projection stays within Metal's thirty-one.
    gpu::Buffer slopes_;
    gpu::Buffer visibleOffsets_, visibleTotal_, touchedOffsets_, touchedTotal_;
    gpu::SortBuffers depthSort_;   // keysLo = visible depth keys, values = splat index
    gpu::Buffer sortedCounts_, offsets_, totalPairs_;
    gpu::SortBuffers tileSort_;    // keysLo = pair tiles, values = pair splats
    gpu::Buffer ranges_buffer_;
    uint32_t    rangesEmpty_ = 0;   ///< tiles whose ranges a frame of no pairs left cleared
    gpu::Buffer placeholderColour_, placeholderDepth_;
    /// What the blend writes its matte into where none is asked for: apart
    /// from `placeholderColour_`, which it reads (the under colour, the final
    /// colour), since D3D12 holds one buffer in one state through a dispatch.
    gpu::Buffer placeholderOut_;
    /// One word and one record of nothing, for a frame with no sky prepared:
    /// a name a shader declares must be bound whether it is read or not.
    gpu::Buffer emptyEnvWords_, emptyEnvSh_;
    /// And a texel of nothing for each of the mesh lights' textures.
    gpu::Texture emptyMeshRects_, emptyMeshCells_;
    rhi::ComPtr<rhi::ITextureView> emptyMeshRectsView_, emptyMeshCellsView_;
    /// The Cryptomatte id a projected slot carries, beside `proj_` and indexed
    /// the same way, so a pair names its splat's prim with one more read.
    gpu::Buffer cryptoIds_;
    gpu::Buffer placeholderCrypto_;
    /// One record of nothing, for the frames that relight nothing: a name the
    /// shader declares has to be bound whether it is read or not.
    gpu::Buffer emptyLights_;
    gpu::Buffer emptyShadow_;      ///< bound where a frame casts no splat shadow
    gpu::Buffer emptyMotion_;      ///< bound where nothing moves under the shutter
    gpu::Buffer shadowFactors_;    ///< one float a (splat, light), where a relit cloud shadows
    uint32_t    shadowFactorLights_ = 0;
    gpu::ComputeKernel splatShadow_;
    /// THE SKY TURNED INTO A TURNED CLOUD'S FRAME (splat/sky_turn.slang): a
    /// transfer is a direction of the file it was baked in, so a cloud the
    /// stage rotates reads the sky as its own frame sees it. One buffer an
    /// instance that needs it, kept between frames: the world's domes, then
    /// the same turned.
    gpu::ComputeKernel       skyTurn_;
    std::vector<gpu::Buffer> turnedSkies_;
    bool        shadowsSupported_ = false;
    /// The panel's counters (`countSplats`), made the first time they are asked for.
    bool               countersMade_ = false;
    gpu::ComputeKernel countersClear_, counters_, countersCloud_;
    gpu::Buffer        counterWords_;
    gpu::AsyncReadback counterReadback_;
    /// A FRAME LEFT IN FLIGHT (waitForCounts off): its visible and pair
    /// totals, copied out with its last submit and read a frame or more
    /// later, never waited for.
    gpu::Buffer        frameTotals_;
    gpu::AsyncReadback totalsReadback_;
    uint64_t           framesInFlight_ = 0;
    uint64_t           totalsFrame_ = 0;
    uint32_t           lastVisible_ = 0, lastPairs_ = 0;
    /// The most splats a frame in flight held when its pairs were sized.
    uint32_t           pairsSizedFor_ = 0;
    /// The pairs the last frame in flight's buffers held.
    uint32_t           drawnCapacity_ = 0;
    uint64_t           pairOverflows_ = 0;
};

}   // namespace athenea::render
