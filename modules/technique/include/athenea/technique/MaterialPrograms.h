// Copyright (c) 2026 jesus luque.
//
// The generated Slang every pass that touches a material shares: a module
// that imports each compiled material (MaterialCompiler) and dispatches on a
// material row's function. Shading calls it to build a lobe stack; the
// visibility passes call it to ask whether a sample's material cuts the
// sample away (`opacityThreshold`), which is why the module has to be one
// thing both can import rather than a kernel of its own.
#pragma once

#include <cstdint>
#include <span>
#include <string>

#include <slang-rhi.h>
#include <slang-rhi/shader-cursor.h>

#include "athenea/core/Result.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/light/LightTable.h"
#include "athenea/material/MaterialCompiler.h"
#include "athenea/material/TextureStore.h"
#include "athenea/render/Camera.h"
#include "athenea/world/BvhScene.h"
#include "athenea/world/GpuScene.h"

namespace athenea::gpu {
class ShaderLibrary;
}

namespace athenea::render {
struct RenderTargets;
}   // namespace athenea::render

namespace athenea::technique {

struct VisibilityTargets;

class SplatShadows;

/// A material row, as shaders/athenea/technique/material_lookup.slang reads it.
/// `function` 0 is the fallback (displayColor); k is the k-th module given to
/// MaterialPrograms::setModules, counted from 1.
struct MaterialRecord {
    uint32_t function = 0;
    uint32_t blob = 0;      ///< its first word in the blob
    uint32_t flags = 0;
    uint32_t pad = 0;       ///< a transmitting row's tint (rgb) and index, unorm 8 each (material_lookup.slang)
};

/// MaterialRecord::flags: the material's opacity cuts samples out instead of
/// blending them, so visibility itself has to evaluate it.
inline constexpr uint32_t kMaterialCutout = 1u;
/// MaterialRecord::flags: a UsdPreviewSurface in `transparent` opacity mode.
/// The path tracer keeps its specular and emission at full weight and lets
/// (1 - opacity) of the light straight through; the raster still cuts by lot.
inline constexpr uint32_t kMaterialTransparent = 2u;
/// MaterialRecord::flags: the material is the same everywhere on a surface --
/// no texture, no primvar, no pattern of position -- so what its lobes
/// return depends on the angle to the eye alone. Under prefiltered domes and
/// nothing else, such a material is shaded from a table made once a frame
/// rather than evaluated at every pixel (MaterialShading, task PLAY-G).
inline constexpr uint32_t kMaterialUniform = 4u;
/// It lets light through: the bake's open-or-not rays look at it (material_lookup.slang).
inline constexpr uint32_t kMaterialTransmits = 8u;
/// Its transmission is a delta -- a thin wall, or a smooth solid -- so the
/// path tracer's shadow rays pass it, tinted, rather than stop
/// (`athenea:glassShadows`; material::Transmission::clear).
inline constexpr uint32_t kMaterialGlassShadow = 16u;
/// And it is a thin wall: one face is the whole glass (2R / (1 + R) reflected).
inline constexpr uint32_t kMaterialThinGlass = 32u;
/// It may give off light (material::MaterialCompiler::emits): the mesh
/// lights probe its triangles (technique::MeshLights).
inline constexpr uint32_t kMaterialEmits = 64u;

class MaterialPrograms {
public:
    [[nodiscard]] static Result<MaterialPrograms> create(gpu::ShaderLibrary& library);

    /// The compiled materials the module dispatches to, loaded into the
    /// library here. Modules that repeat are not loaded twice; a set that
    /// repeats regenerates nothing.
    /// `opacities`, where given, is beside `modules` one for one: the
    /// opacity alone of a module a cut-out uses, or an empty module where
    /// there is none. It makes `evaluateOpacity`, which shadow rays ask.
    /// `definedLocals` (a stage with media): the module is named apart, so
    /// every kernel named after it is made again, by a library that now
    /// links with defined locals (ShaderLibrary::defineLocals).
    [[nodiscard]] Result<void> setModules(std::span<const material::CompiledMaterial> modules,
                                          std::span<const material::CompiledMaterial> opacities = {},
                                          bool definedLocals = false);

    /// What to import: named after the set it dispatches to, so one module
    /// serves every pass and every frame that shows the same materials.
    [[nodiscard]] const std::string& module() const noexcept { return module_; }

    [[nodiscard]] gpu::ShaderLibrary& library() const noexcept { return *library_; }

private:
    gpu::ShaderLibrary* library_ = nullptr;
    std::string         module_;
    std::string         signature_ = "unset";
};

/// Where a frame's light groups go: `count` planes of float4, a pixel each,
/// one after another in `colour` (the mean, as the frame's colour) for the
/// material shading; the path tracer keeps them in its own accumulation
/// (PathTracer::lightGroupMeanOffset). A frame with none compiles the
/// kernels without them. At most kMaxLightGroups.
struct LightGroupTargets {
    const gpu::Buffer* colour = nullptr;
    uint32_t           count = 0;
};
constexpr uint32_t kMaxLightGroups = 8;

/// What generated material code reads: the scene a visibility sample is
/// rebuilt from, the material rows and the blob their values live in, the
/// textures, and the frame's time.
struct MaterialFrame {
    const MaterialPrograms*       programs = nullptr;
    const world::GpuScene*        scene = nullptr;
    const gpu::Buffer*            records = nullptr;
    const gpu::Buffer*            blob = nullptr;
    const material::TextureStore* textures = nullptr;
    float                         time = 0.0F;
    /// Whether the visibility passes cut a fractional opacity by a pixel's
    /// lot: the raster route does; the path tracer draws its own, a sample.
    uint32_t                      alphaDither = 1;
    /// Which glass a visibility pass keeps (kGlassLayer* in
    /// material_lookup.slang): 0 all of it; 1 none that transmits, the
    /// layer seen behind the glass; 2 only a solid glass's back faces, its
    /// far side; 3 only what transmits, its near faces. A pass other than 0
    /// runs the cutout programs.
    uint32_t                      glassLayer = 0;
    /// SCREEN-SPACE REFRACTION (`athenea:screenSpaceRefraction`): the frame
    /// drawn without what transmits (shaded, colour and view z) and the
    /// solid glass's far side (visibility ids). Both set: the shading drops
    /// a transmitting surface's samples through itself and shadeRefraction
    /// adds what its two faces bend the eye's ray onto.
    const VisibilityTargets*      glassExit = nullptr;
    const render::RenderTargets*  glassBehind = nullptr;
    /// maskGlass's ids: which pixels of glassBehind were shaded.
    const VisibilityTargets*      glassMask = nullptr;
    /// The guard band: the same frame without what transmits, drawn wider
    /// than the screen and smaller, through `glassWideProjection`, for a
    /// bent ray that leaves the screen. Null: such a ray reads the domes.
    const render::RenderTargets*  glassWide = nullptr;
    render::Projection            glassWideProjection{};
    /// Whether MaterialShading::tintBand wrote what the band's glass lets
    /// straight through this frame; not, the band's glass is not there.
    bool                          glassWideTinted = false;
    /// The refraction is left to `MaterialShading::refract`, called once the
    /// frame's splats are drawn alone; the shading still drops the glass's
    /// own samples through itself.
    bool                          refractLater = false;
    /// More than one glass is drawn: the refraction runs twice, and the
    /// second time a bent ray stops at another glass and reads the first's.
    bool                          glassSeesGlass = false;
    /// THE GLASS FARTHEST FROM THE EYE at each pixel, its near faces and its
    /// far side (visibility ids, drawn with the depth test turned round):
    /// where it is not the glass the eye sees there, it is a glass behind
    /// another, which a bent ray may meet. Null: none is looked for.
    const VisibilityTargets*      glassPastEntry = nullptr;
    const VisibilityTargets*      glassPastExit = nullptr;
    /// Whether any material of the frame cuts samples away: a shadow ray then
    /// asks each surface it meets whether it is there.
    bool                          cutouts = false;
    /// Whether any material of the frame is glass a shadow ray passes, tinted
    /// (kMaterialGlassShadow): the path tracer's shadow rays then walk past
    /// it where `PathSettings::glassShadows` says so.
    bool                          glass = false;
    /// Whether any material the frame draws with varies over its surface (is
    /// not kMaterialUniform): under domes alone only such a pixel is
    /// evaluated (shadeEvaluated), and without one that kernel is not run.
    bool                          varying = true;
    /// The frame's unlit surfaces (shadeUnlit): two words a material row, its
    /// first texture's id and sampler (~0: none). Null where no instance is
    /// unlit. `unlitSlot` and `stSlot` are the scene slots of `st_lightmap`
    /// and `st` (~0 where the scene has none).
    const gpu::Buffer*            unlitRows = nullptr;
    uint32_t                      unlitSlot = ~0u;
    uint32_t                      stSlot = ~0u;
    /// Whether any instance the frame draws is lit (not unlit). False, with
    /// `unlitRows` set: every surface is shadeUnlit's, and the lit kernels --
    /// lobes, shadow rays, shading, the table, the domes -- are not run.
    bool                          lit = true;
    /// Screen-space reflections after the shading (shadeReflections), and
    /// the scene slots of the constant primvars an unlit surface says it
    /// reflects with: `athenea:reflectance` (F0) and `athenea:roughness`.
    bool                          reflections = false;
    /// What stands between a surface and the sky (dome_occlusion.slang):
    /// the domes read prefiltered, corrected by a few rays a texel of a
    /// half-size image. Needs `shadows`.
    bool                          skyOcclusion = false;
    uint32_t                      reflectanceSlot = ~0u;
    uint32_t                      roughnessSlot = ~0u;
    /// The frame's lights. None: the headlight, as meshes were lit before
    /// there were any.
    const light::LightTable*      lights = nullptr;
    /// What a shadow ray traces against, when the device traces at all.
    rhi::IAccelerationStructure*  shadows = nullptr;
    /// The scene's compute BVHs, built over this frame's records: where the
    /// device has no inline rays, the path tracer traces through them in a
    /// compute kernel rather than in a ray tracing pipeline. Null: the
    /// pipeline where there is one (`shadows`), else no rays.
    const world::BvhScene*        bvh = nullptr;
    /// Splat clouds a shadow ray is dimmed by: their tables packed into one
    /// buffer (technique::SplatShadows). Null, or a scene with no instances,
    /// and a cloud casts no shadow on a mesh -- which is what every frame did
    /// before. Only where the device has inline rays; the path tracer says so.
    const SplatShadows*           splatShadows = nullptr;
    /// A splat shadow ray stops once this little light is left: the cloud's
    /// far side cannot brighten what its near side has already blocked.
    float                         splatShadowCut = 0.01F;
    /// What the clouds of this frame stop, measured from each light into a
    /// map (technique::SplatShadowMap): one buffer, read with no ray at all,
    /// so a device without ray tracing shadows a floor under a cloud too.
    /// Null and nothing is dimmed, which is what a frame without clouds does.
    /// A texture because the shading kernel has no buffer slot left.
    rhi::ITextureView*            cloudShadow = nullptr;
    /// And its transmittance chain (SplatShadowMap::chainView): what a floor
    /// far from the map reads at the level of its pixel's footprint. Bound
    /// with `cloudShadow`, which says whether either is.
    rhi::ITextureView*            cloudShadowChain = nullptr;
    /// THE DOMES, PREFILTERED (Environment::meshView): where it is bound the
    /// raster route lights a surface whose lobes all reflect by the domes in
    /// closed form -- the harmonics' irradiance, the sun taken out of them
    /// and the sky's mip chain along the mirror, shadowed by the cloud map's
    /// dome directions -- instead of sampling them. Null: sampled, rays and
    /// all, as every frame was before (`athenea:domePrefiltered`).
    rhi::ITextureView*            domeLighting = nullptr;
    /// With `domeLighting`: every light of the frame is one of those domes.
    /// Then no shadow ray is traced and no lobe direction drawn at all -- two
    /// passes that evaluate every pixel's material again -- and a surface the
    /// prefiltered read cannot answer (glass) samples its domes shadowed by
    /// the clouds' map alone, not by other meshes.
    bool                          domesOnly = false;
    /// Samples per light. One is the interactive choice; a test that wants
    /// an area light's irradiance without noise asks for more.
    uint32_t                      samples = 1;
    /// One light per sample, chosen by power, instead of every light at every
    /// pixel. Exact either way; what changes is where the cost goes -- with
    /// the loop it grows with the number of lights, with the choice it does
    /// not, at the price of noise a frame has to average away.
    bool                          chooseLights = false;
    /// THE PATH TRACER'S ONE LIGHT A VERTEX, and what it is chosen by
    /// (`athenea:lightChoice`): 0 by the frame's power, as it always was; 1
    /// by what each light lays at the point with nothing between
    /// (`lightReach`); 2 by that and by how much of each light the image's
    /// paths so far have seen get through there (light_seen.slang). 1 and 2
    /// are for a frame of few lights (`kReachLimit`); past that, and where
    /// `chooseLights` has a tree, they are the choice it was.
    uint8_t                       pathLightChoice = 2;
    /// With `chooseLights`: choose through the light BVH -- by power over
    /// distance within the lights' cones, at the shading point -- where the
    /// table has one (any bounded light); by power alone otherwise.
    bool                          lightBvh = true;
    /// THE MESH LIGHTS (technique::MeshLights): whether the light table's
    /// region holds clusters that light the frame, and how many samples a
    /// pixel the raster draws from them through their tree (0: none drawn;
    /// the closed form, where there is one, lights instead).
    bool                          meshLights = false;
    uint32_t                      meshLightSamples = 0;
    /// The light groups the frame writes beside its colour: a light's direct
    /// contribution, at every bounce, under its group. Emission and the
    /// background are in no group.
    LightGroupTargets             groups;
    /// The frame's volumes (world::VolumeSet's words) for the path tracer,
    /// which traces free flights through them and transmittance to the
    /// lights; null or none: no medium. The raster technique draws none.
    const gpu::Buffer*            volumes = nullptr;
    uint32_t                      volumeCount = 0;
    /// The emitting triangles as a light (EmissiveTable's buffer), for the
    /// path tracer's next event estimation; null, or no power: none. Not in a
    /// frame with volumes.
    const gpu::Buffer*            emissive = nullptr;
    float                         emissivePower = 0.0F;

    [[nodiscard]] bool valid() const noexcept {
        return programs != nullptr && scene != nullptr && records != nullptr && records->valid() && blob != nullptr &&
               blob->valid() && textures != nullptr;
    }
};

/// The scene buffers shaders/athenea/technique/surface.slang reads, by name.
void bindScene(rhi::ShaderCursor cursor, const world::GpuScene& scene);

/// Those, and material_lookup.slang's tables, textures and view to world.
/// Not the lights: only the shading kernel declares them, since the cutout
/// visibility passes evaluate a material for its opacity alone.
void bindMaterialFrame(rhi::ShaderCursor cursor, const MaterialFrame& frame, const render::Projection& projection);

}   // namespace athenea::technique
