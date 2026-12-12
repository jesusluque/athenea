// Copyright (c) 2026 jesus luque.
#include <pxr/imaging/hd/visibilitySchema.h>

#include <algorithm>
#include <cstdint>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/coordSys.h>
#include <pxr/imaging/hd/extComputation.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hdsi/coordSysPrimSceneIndex.h>
#include <pxr/imaging/hdsi/implicitSurfaceSceneIndex.h>
#include <pxr/imaging/hdsi/nurbsApproximatingSceneIndex.h>
#include <pxr/imaging/hdsi/pinnedCurveExpandingSceneIndex.h>
#include <pxr/imaging/hdsi/tetMeshConversionSceneIndex.h>
#include <pxr/imaging/hdsi/lightLinkingSceneIndex.h>
#include <pxr/imaging/hdsi/materialPrimvarTransferSceneIndex.h>
#include <pxr/imaging/hdsi/renderSettingsFilteringSceneIndex.h>
#include <pxr/imaging/hdsi/velocityMotionResolvingSceneIndex.h>

#include "RenderDelegate.h"

#include <mutex>
#include <set>
#include <string>
#include "Resample.h"
#include "SkelSplat.h"

#include <pxr/imaging/hd/primvarsSchema.h>

#include <pxr/imaging/hd/xformSchema.h>
#include "Camera.h"

#include "Light.h"
#include "Material.h"

#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/tokens.h>

#include "Instancer.h"
#include "Curves.h"
#include "Mesh.h"
#include "ParticleField.h"
#include "Points.h"
#include "RenderBuffer.h"
#include "RenderPass.h"
#include "RenderSettings.h"
#include "Volume.h"
#include "athenea/core/Log.h"

PXR_NAMESPACE_OPEN_SCOPE

/// A whole-number render setting, whatever integer type the host put in the
/// VtValue: a C++ caller hands an `int`, but a Python int from Blender
/// arrives as a wider integer, and another host may hand an `int64_t` or a
/// whole `double`. Read as `int` alone, Blender's `athenea:pathTotal` was
/// never seen and its F12 gathered one pass whatever the add-on asked for.
static bool _WholeSetting(const VtValue& value, int64_t& out) {
    if (value.IsHolding<int>()) { out = value.UncheckedGet<int>(); return true; }
    if (value.IsHolding<unsigned int>()) { out = value.UncheckedGet<unsigned int>(); return true; }
    if (value.IsHolding<long>()) { out = value.UncheckedGet<long>(); return true; }
    if (value.IsHolding<unsigned long>()) { out = static_cast<int64_t>(value.UncheckedGet<unsigned long>()); return true; }
    if (value.IsHolding<long long>()) { out = value.UncheckedGet<long long>(); return true; }
    if (value.IsHolding<unsigned long long>()) {
        out = static_cast<int64_t>(value.UncheckedGet<unsigned long long>());
        return true;
    }
    if (value.IsHolding<double>()) { out = static_cast<int64_t>(value.UncheckedGet<double>()); return true; }
    if (value.IsHolding<float>()) { out = static_cast<int64_t>(value.UncheckedGet<float>()); return true; }
    return false;
}

/// Which prims the light linking scene index is about. Its defaults are not
/// ours to assume: without saying so it sees the collections and marks
/// nobody, which is what the probe showed -- a good membership expression and
/// no categories at all.
static HdContainerDataSourceHandle _lightLinkingArgs() {
    VtArray<TfToken> lights;
    for (const TfToken& type : HdLightPrimTypeTokens()) {
        lights.push_back(type);
    }
    const VtArray<TfToken> geometry{HdPrimTypeTokens->mesh, HdPrimTypeTokens->basisCurves,
                                    HdPrimTypeTokens->points, HdPrimTypeTokens->volume,
                                    HdPrimTypeTokens->instancer};
    return HdRetainedContainerDataSource::New(
        HdsiLightLinkingSceneIndexTokens->lightPrimTypes,
        HdRetainedTypedSampledDataSource<VtArray<TfToken>>::New(lights),
        HdsiLightLinkingSceneIndexTokens->geometryPrimTypes,
        HdRetainedTypedSampledDataSource<VtArray<TfToken>>::New(geometry));
}

static HdContainerDataSourceHandle _renderSettingsArgs() {
    static const VtArray<TfToken> prefixes{TfToken("athenea")};
    return HdRetainedContainerDataSource::New(
        HdsiRenderSettingsFilteringSceneIndexTokens->namespacePrefixes,
        HdRetainedTypedSampledDataSource<VtArray<TfToken>>::New(prefixes));
}

static HdContainerDataSourceHandle _implicitSurfaceArgs() {
    // Every implicit type to a mesh: the delegate has no primitive of its
    // own for any of them.
    const TfToken toMesh = HdsiImplicitSurfaceSceneIndexTokens->toMesh;
    return HdRetainedContainerDataSource::New(
        HdPrimTypeTokens->sphere, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh),
        HdPrimTypeTokens->cube, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh),
        HdPrimTypeTokens->cone, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh),
        HdPrimTypeTokens->cylinder, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh),
        HdPrimTypeTokens->capsule, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh),
        HdPrimTypeTokens->plane, HdRetainedTypedSampledDataSource<TfToken>::New(toMesh));
}

void HdAtheneaRegisterSceneIndices() {
    // Once, and from anywhere: a host that makes the delegate itself never
    // goes through plug's discovery, so a registry function alone would not
    // run at all -- measured, by tracing it and seeing nothing.
    static const bool once = [] {
        // Velocities first, at the start of phase 0: a prim that authors
        // `velocities` (and `accelerations`) gets its points and instance
        // positions sampled at any shutter time from them, as UsdGeom's
        // velocity interpolation rules say -- so the delegate's shutter
        // samples read the same whether a stage authored samples or
        // velocities. It sits just downstream of the stage and upstream of
        // instancing's aggregation, which is where hdsi expects it.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle& inputArgs) -> HdSceneIndexBaseRefPtr {
                return HdsiVelocityMotionResolvingSceneIndex::New(inputScene, inputArgs);
            },
            nullptr, 0, HdSceneIndexPluginRegistry::InsertionOrderAtStart);
        // Geometry the delegate does not draw natively, turned into meshes
        // and curves it does, in phase 1: implicit surfaces (sphere, cube,
        // cone, cylinder, capsule, plane) tessellated by hdsi, tetrahedral
        // meshes as their surface triangles, NURBS patches approximated, and
        // pinned curves expanded to the basis the delegate takes.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle& inputArgs) -> HdSceneIndexBaseRefPtr {
                return HdsiImplicitSurfaceSceneIndex::New(inputScene, inputArgs);
            },
            _implicitSurfaceArgs(), 1, HdSceneIndexPluginRegistry::InsertionOrderAtStart);
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdsiTetMeshConversionSceneIndex::New(inputScene);
            },
            nullptr, 1, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdsiNurbsApproximatingSceneIndex::New(inputScene);
            },
            nullptr, 1, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdsiPinnedCurveExpandingSceneIndex::New(inputScene);
            },
            nullptr, 1, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        // A splat cloud a Skeleton carries (SkelBindingAPI): the Skeleton's
        // resolved joints, which UsdSkel's imaging worked out upstream for
        // its meshes, put on the cloud as the primvar the engine skins by.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdAtheneaSkelSplatSceneIndex::New(inputScene);
            },
            nullptr, 1, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        // Coordinate systems bound to any xformable become coordSys prims
        // under it, in phase 2, so a material's binding names a prim of
        // that type with that prim's transform.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdsiCoordSysPrimSceneIndex::New(inputScene);
            },
            nullptr, 2, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle& inputArgs) -> HdSceneIndexBaseRefPtr {
                return HdsiLightLinkingSceneIndex::New(inputScene, inputArgs);
            },
            _lightLinkingArgs(), 3, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        // Primvars authored on a material reach the geometry bound to it
        // (a mesh's own win), in the phase Storm transfers them: a material
        // reading "displayColor" from its own prim otherwise read nothing.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdsiMaterialPrimvarTransferSceneIndex::New(inputScene);
            },
            nullptr, 3, HdSceneIndexPluginRegistry::InsertionOrderAtStart);
        // Last: the delegate's own pass-through, which sends the notices the
        // scene does not carry (a shutter changed) to everything downstream.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle&) -> HdSceneIndexBaseRefPtr {
                return HdAtheneaResampleSceneIndex::New(inputScene);
            },
            nullptr, 4, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        // Render settings prims keep the `athenea:` namespaced settings and
        // their products reach the bprim; the other renderers' are dropped.
        HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
            "athenea",
            [](const std::string&, const HdSceneIndexBaseRefPtr& inputScene,
               const HdContainerDataSourceHandle& inputArgs) -> HdSceneIndexBaseRefPtr {
                return HdsiRenderSettingsFilteringSceneIndex::New(inputScene, inputArgs);
            },
            _renderSettingsArgs(), 3, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
        return true;
    }();
    (void)once;
}


void HdAtheneaRenderDelegate::SetTerminalSceneIndex(const HdSceneIndexBaseRefPtr& terminalSceneIndex) {
    HdRenderDelegate::SetTerminalSceneIndex(terminalSceneIndex);
    _terminal = terminalSceneIndex;
}

bool HdAtheneaRenderDelegate::ResampleAllPrims() const {
    const HdSceneIndexBaseRefPtr terminal(_terminal);
    return terminal && HdAtheneaResampleUpstream(terminal, HdDataSourceLocatorSet{HdXformSchema::GetDefaultLocator(),
                                                                              HdPrimvarsSchema::GetDefaultLocator()}) > 0;
}

bool HdAtheneaRenderDelegate::DirtyVisibilityBelow(const SdfPath& root) const {
    const HdSceneIndexBaseRefPtr terminal(_terminal);
    return terminal &&
           HdAtheneaResampleUpstream(terminal, HdDataSourceLocatorSet{HdVisibilitySchema::GetDefaultLocator()}, root) > 0;
}

HdAtheneaRenderDelegate::HdAtheneaRenderDelegate() { _Setup(); }

HdAtheneaRenderDelegate::HdAtheneaRenderDelegate(std::shared_ptr<athenea::gpu::Device> device)
    : _device(std::move(device)) {
    _Setup();
}

HdAtheneaRenderDelegate::HdAtheneaRenderDelegate(HdRenderSettingsMap const& settings)
    : HdRenderDelegate(settings) {
    _Setup();
}

HdAtheneaRenderDelegate::~HdAtheneaRenderDelegate() {
    _param.reset();
    _engine.reset();
}

void HdAtheneaRenderDelegate::_Setup() {
    std::string why;
    _engine = athenea::usd::Engine::create(_device, why);
    if (_engine == nullptr) {
        athenea::log::error("hdAthenea: no engine: {}", why);
        // Kept, so a host with no console to read -- an app on a phone -- can
        // say why instead of only that.
        _engineError = why;
    }
    _param = std::make_unique<HdAtheneaRenderParam>(_engine.get());
    _registry = std::make_shared<HdResourceRegistry>();
}

TfTokenVector const& HdAtheneaRenderDelegate::GetSupportedRprimTypes() const {
    static const TfTokenVector types{HdPrimTypeTokens->mesh, HdPrimTypeTokens->particleField,
                                     HdPrimTypeTokens->points, HdPrimTypeTokens->basisCurves,
                                     HdPrimTypeTokens->volume};
    return types;
}

TfTokenVector const& HdAtheneaRenderDelegate::GetSupportedSprimTypes() const {
    static const TfTokenVector types{HdPrimTypeTokens->camera,      HdPrimTypeTokens->material,
                                     HdPrimTypeTokens->sphereLight, HdPrimTypeTokens->diskLight,
                                     HdPrimTypeTokens->rectLight,   HdPrimTypeTokens->distantLight,
                                     HdPrimTypeTokens->domeLight,   HdPrimTypeTokens->cylinderLight,
                                     HdPrimTypeTokens->extComputation, HdPrimTypeTokens->coordSys};
    return types;
}

TfTokenVector HdAtheneaRenderDelegate::GetMaterialRenderContexts() const {
    // MaterialX networks first, then UsdPreviewSurface ones, both through hdMtlx.
    return {TfToken("mtlx"), TfToken()};
}

TfTokenVector const& HdAtheneaRenderDelegate::GetSupportedBprimTypes() const {
    static const TfTokenVector types{HdPrimTypeTokens->renderBuffer, HdPrimTypeTokens->renderSettings,
                                     TfToken("openvdbAsset"), TfToken("field3dAsset")};
    return types;
}

TfTokenVector HdAtheneaRenderDelegate::GetRenderSettingsNamespaces() const {
    // The namespaced settings a render settings prim keeps for this
    // renderer: `athenea:pathTotal` and the rest, as the delegate's own settings.
    static const TfTokenVector namespaces{TfToken("athenea")};
    return namespaces;
}

HdRenderPassSharedPtr HdAtheneaRenderDelegate::CreateRenderPass(HdRenderIndex* index,
                                                            HdRprimCollection const& collection) {
    return std::make_shared<HdAtheneaRenderPass>(index, collection, _engine.get(), this);
}

TF_DEFINE_PRIVATE_TOKENS(_atheneaSettings, ((technique, "athenea:technique"))((settleStreams, "athenea:settleStreams"))
                                           ((visibility, "athenea:visibility"))((lightSamples, "athenea:lightSamples"))((lodBudget, "athenea:lodBudget"))((chooseLights, "athenea:chooseLights"))((lightChoice, "athenea:lightChoice"))
                                           ((pathSamples, "athenea:pathSamples"))((pathBounces, "athenea:pathBounces"))((pathTotal, "athenea:pathTotal"))((denoise, "athenea:denoise"))((pathAdaptive, "athenea:pathAdaptive"))((pathMis, "athenea:pathMis"))((pathError, "athenea:pathError"))((motionBuckets, "athenea:motionBuckets"))((shutter, "athenea:shutter"))((disableMotionBlur, "athenea:disableMotionBlur"))((disableDepthOfField, "athenea:disableDepthOfField"))
                                           (raster)(rt)(automatic)(rays)(bvh));

HdRenderSettingDescriptorList HdAtheneaRenderDelegate::GetRenderSettingDescriptors() const {
    HdRenderSettingDescriptor technique;
    technique.name = "Technique (raster | rt)";
    technique.key = _atheneaSettings->technique;
    technique.defaultValue = VtValue(_atheneaSettings->raster);
    HdRenderSettingDescriptor settle;
    settle.name = "Wait for streamed assets before drawing";
    settle.key = _atheneaSettings->settleStreams;
    settle.defaultValue = VtValue(false);
    HdRenderSettingDescriptor visibility;
    visibility.name = "Mesh visibility (automatic | raster | rays | bvh)";
    visibility.key = _atheneaSettings->visibility;
    visibility.defaultValue = VtValue(_atheneaSettings->automatic);
    HdRenderSettingDescriptor samples;
    samples.name = "Samples per light";
    samples.key = _atheneaSettings->lightSamples;
    samples.defaultValue = VtValue(1);
    HdRenderSettingDescriptor choose;
    choose.name = "One light per sample, chosen by power";
    choose.key = _atheneaSettings->chooseLights;
    choose.defaultValue = VtValue(false);
    HdRenderSettingDescriptor lightChoice;
    lightChoice.name = "The path tracer's light, chosen by (power, reach, seen)";
    lightChoice.key = _atheneaSettings->lightChoice;
    lightChoice.defaultValue = VtValue(std::string("seen"));
    HdRenderSettingDescriptor paths;
    paths.name = "Paths per pixel (rt)";
    paths.key = _atheneaSettings->pathSamples;
    paths.defaultValue = VtValue(1);
    HdRenderSettingDescriptor bounces;
    bounces.name = "Bounces after the first hit (rt)";
    bounces.key = _atheneaSettings->pathBounces;
    bounces.defaultValue = VtValue(1);
    // When a path stops before its total of bounces (technique::PathLimits).
    HdRenderSettingDescriptor roulette;
    roulette.name = "Russian roulette past this many bounces, 0 none (rt)";
    roulette.key = TfToken("athenea:rouletteDepth");
    roulette.defaultValue = VtValue(static_cast<int>(athenea::technique::kDefaultRouletteDepth));
    const auto limit = [](const char* name, const char* key) {
        HdRenderSettingDescriptor d;
        d.name = name;
        d.key = TfToken(key);
        d.defaultValue = VtValue(-1);
        return d;
    };
    const HdRenderSettingDescriptor diffuseLimit =
        limit("Diffuse bounces at most, -1 the total's (rt)", "athenea:diffuseBounces");
    const HdRenderSettingDescriptor glossyLimit =
        limit("Glossy and specular bounces at most, -1 the total's (rt)", "athenea:glossyBounces");
    const HdRenderSettingDescriptor transmissionLimit =
        limit("Transmissions at most, -1 the total's and the glass's (rt)", "athenea:transmissionBounces");
    const HdRenderSettingDescriptor volumeLimit =
        limit("Scatterings in a medium at most, -1 the total's (rt)", "athenea:volumeBounces");
    HdRenderSettingDescriptor total;
    total.name = "Paths per pixel to converge to (rt)";
    total.key = _atheneaSettings->pathTotal;
    total.defaultValue = VtValue(1);
    HdRenderSettingDescriptor denoise;
    denoise.name = "Denoise the path traced frame once gathered (rt)";
    denoise.key = _atheneaSettings->denoise;
    denoise.defaultValue = VtValue(false);
    HdRenderSettingDescriptor adaptive;
    adaptive.name = "Adaptive: a pixel stops once its error is below the target (rt)";
    adaptive.key = _atheneaSettings->pathAdaptive;
    adaptive.defaultValue = VtValue(false);
    HdRenderSettingDescriptor error;
    error.name = "Adaptive: relative standard error a pixel stops at (rt)";
    error.key = _atheneaSettings->pathError;
    error.defaultValue = VtValue(0.02f);
    HdRenderSettingDescriptor mis;
    mis.name = "Weigh light sampling and material sampling (MIS) (rt)";
    mis.key = _atheneaSettings->pathMis;
    mis.defaultValue = VtValue(true);
    HdRenderSettingDescriptor meshLights;
    meshLights.name = "Emitting meshes light the scene as lights (mesh lights)";
    meshLights.key = TfToken("athenea:meshLights");
    meshLights.defaultValue = VtValue(true);
    HdRenderSettingDescriptor meshLightSamples;
    meshLightSamples.name = "Raster: samples a pixel drawn from the mesh lights (0: closed form)";
    meshLightSamples.key = TfToken("athenea:meshLightSamples");
    meshLightSamples.defaultValue = VtValue(0);
    HdRenderSettingDescriptor screenSpaceReflections;
    screenSpaceReflections.name = "Screen-space reflections on the meshes that reflect";
    screenSpaceReflections.key = TfToken("athenea:screenSpaceReflections");
    screenSpaceReflections.defaultValue = VtValue(false);
    HdRenderSettingDescriptor skyOcclusion;
    skyOcclusion.name = "Raster: what stands between a surface and the sky";
    skyOcclusion.key = TfToken("athenea:skyOcclusion");
    skyOcclusion.defaultValue = VtValue(false);
    HdRenderSettingDescriptor screenSpaceRefraction;
    screenSpaceRefraction.name = "Raster: screen-space refraction through the meshes that transmit";
    screenSpaceRefraction.key = TfToken("athenea:screenSpaceRefraction");
    screenSpaceRefraction.defaultValue = VtValue(false);
    HdRenderSettingDescriptor meshAntialias;
    meshAntialias.name = "Raster: mesh edges resolved from 4, 8 or 16 samples a pixel (0: one sample)";
    meshAntialias.key = TfToken("athenea:meshAntialias");
    meshAntialias.defaultValue = VtValue(0);
    HdRenderSettingDescriptor domeVisible;
    domeVisible.name = "The dome drawn behind the frame (off: a transparent background)";
    domeVisible.key = TfToken("athenea:domeVisible");
    domeVisible.defaultValue = VtValue(true);
    HdRenderSettingDescriptor splatView;
    splatView.name = "A parameter of the gaussians drawn in place of their light (0: the light)";
    splatView.key = TfToken("athenea:splatView");
    splatView.defaultValue = VtValue(0);
    HdRenderSettingDescriptor glassShadows;
    glassShadows.name = "Shadow rays pass clear glass, tinted (rt)";
    glassShadows.key = TfToken("athenea:glassShadows");
    glassShadows.defaultValue = VtValue(true);
    HdRenderSettingDescriptor headlight;
    headlight.name = "A stage with no light is lit from the eye (rt)";
    headlight.key = TfToken("athenea:headlight");
    headlight.defaultValue = VtValue(true);
    HdRenderSettingDescriptor rayMargin;
    rayMargin.name = "How far a ray leaves a surface, as a share of its distance from the origin (rt)";
    rayMargin.key = TfToken("athenea:rayMargin");
    rayMargin.defaultValue = VtValue(1.0e-3f);
    HdRenderSettingDescriptor motion;
    motion.name = "Motion blur: shutter slices, 1 to 8 (rt)";
    motion.key = _atheneaSettings->motionBuckets;
    motion.defaultValue = VtValue(4);
    // What a cloud casts: a transmittance map at each light, read with no ray,
    // so a host can turn it off, sharpen it, resolve its depth or thin it out
    // from the same panel every other setting is in.
    HdRenderSettingDescriptor reflectCloud;
    reflectCloud.name = "rt: a cloud reflects itself, one ray a gaussian";
    reflectCloud.key = TfToken("athenea:splatReflections");
    reflectCloud.defaultValue = VtValue(false);
    HdRenderSettingDescriptor transferIndirect;
    transferIndirect.name = "A cloud's transfer adds its indirect half (the light it bounced)";
    transferIndirect.key = TfToken("athenea:splatTransferIndirect");
    transferIndirect.defaultValue = VtValue(true);
    HdRenderSettingDescriptor displayBlend;
    displayBlend.name = "Splats blended as a standard viewer blends them (sRGB values summed)";
    displayBlend.key = TfToken("athenea:splatDisplayBlend");
    displayBlend.defaultValue = VtValue(false);
    HdRenderSettingDescriptor frameInFlight;
    frameInFlight.name = "Splat frames read no count back in their middle (sized on the device)";
    frameInFlight.key = TfToken("athenea:frameInFlight");
    frameInFlight.defaultValue = VtValue(false);
    HdRenderSettingDescriptor splatShadows;
    splatShadows.name = "A relit cloud shadows itself, one ray a splat (rt)";
    splatShadows.key = TfToken("athenea:splatShadows");
    splatShadows.defaultValue = VtValue(false);
    HdRenderSettingDescriptor cloudShadows;
    cloudShadows.name = "Cloud shadows: a transmittance map at each light, no ray";
    cloudShadows.key = TfToken("athenea:cloudShadows");
    cloudShadows.defaultValue = VtValue(true);
    HdRenderSettingDescriptor domePrefiltered;
    domePrefiltered.name = "Raster: a dome lights a mesh prefiltered, no sample and no ray";
    domePrefiltered.key = TfToken("athenea:domePrefiltered");
    domePrefiltered.defaultValue = VtValue(true);
    HdRenderSettingDescriptor cloudTexels;
    cloudTexels.name = "Cloud shadow map: texels a side, per light";
    cloudTexels.key = TfToken("athenea:cloudShadowResolution");
    cloudTexels.defaultValue = VtValue(1024);
    HdRenderSettingDescriptor cloudTerms;
    cloudTerms.name = "Cloud shadow terms: 1 the total, 3/5/7 with Fourier pairs (0: by what receives)";
    cloudTerms.key = TfToken("athenea:cloudShadowTerms");
    cloudTerms.defaultValue = VtValue(0);
    HdRenderSettingDescriptor antialias;
    antialias.name = "Antialias a gathered frame (a sub-pixel offset a pass)";
    antialias.key = TfToken("athenea:antialias");
    antialias.defaultValue = VtValue(true);
    HdRenderSettingDescriptor volumeCache;
    volumeCache.name = "Volume grids kept read, in MB (rt; the frame's are always kept)";
    volumeCache.key = TfToken("athenea:volumeCacheMB");
    volumeCache.defaultValue = VtValue(2048);
    HdRenderSettingDescriptor volumeFilter;
    volumeFilter.name = "Volume lookup between voxels: trilinear, nearest or stochastic (rt)";
    volumeFilter.key = TfToken("athenea:volumeFilter");
    volumeFilter.defaultValue = VtValue(TfToken("trilinear"));
    HdRenderSettingDescriptor cloudDensity;
    cloudDensity.name = "Cloud shadow density (1 is what the cloud's opacity says)";
    cloudDensity.key = TfToken("athenea:cloudShadowDensity");
    cloudDensity.defaultValue = VtValue(1.0f);
    HdRenderSettingDescriptor lodBudget;
    lodBudget.name = "Levels of detail: the most gaussians a frame's cuts draw (0: no limit)";
    lodBudget.key = _atheneaSettings->lodBudget;
    lodBudget.defaultValue = VtValue(0);
    return {technique, settle,      visibility,  samples,     choose,     lightChoice, paths,       bounces, lodBudget,
            total,     denoise,     adaptive,    error,       mis,        glassShadows, motion,     transferIndirect, displayBlend, reflectCloud, splatShadows,
            cloudShadows, cloudTexels, cloudTerms, cloudDensity, antialias, domePrefiltered, domeVisible, splatView,
            screenSpaceReflections, skyOcclusion, screenSpaceRefraction, meshAntialias, meshLights, meshLightSamples, volumeCache, volumeFilter, rayMargin, headlight, frameInFlight,
            roulette, diffuseLimit, glossyLimit, transmissionLimit, volumeLimit};
}

athenea::world::VolumeFilter HdAtheneaRenderDelegate::GetVolumeFilter() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:volumeFilter"));
    std::string name;
    if (value.IsHolding<TfToken>()) name = value.UncheckedGet<TfToken>().GetString();
    else if (value.IsHolding<std::string>()) name = value.UncheckedGet<std::string>();
    if (name.empty()) return athenea::world::VolumeFilter::Trilinear;
    if (const auto filter = athenea::world::volumeFilterFromName(name)) return *filter;
    // Said once a name, and the default kept.
    static std::mutex saidGuard;
    static std::set<std::string> said;
    const std::lock_guard<std::mutex> held(saidGuard);
    if (said.insert(name).second) {
        athenea::log::warn("hdAthenea: athenea:volumeFilter '{}' is not trilinear, nearest or stochastic; "
                           "trilinear is used", name);
    }
    return athenea::world::VolumeFilter::Trilinear;
}

uint64_t HdAtheneaRenderDelegate::GetVolumeCacheBytes() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:volumeCacheMB"));
    double mb = 2048.0;
    if (value.IsHolding<int>()) mb = value.UncheckedGet<int>();
    else if (value.IsHolding<float>()) mb = value.UncheckedGet<float>();
    else if (value.IsHolding<double>()) mb = value.UncheckedGet<double>();
    else if (value.IsHolding<int64_t>()) mb = double(value.UncheckedGet<int64_t>());
    return static_cast<uint64_t>(std::max(mb, 0.0) * 1048576.0);
}

athenea::usd::MeshVisibility HdAtheneaRenderDelegate::GetMeshVisibility() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->visibility);
    std::string name;
    if (value.IsHolding<TfToken>()) {
        name = value.UncheckedGet<TfToken>().GetString();
    } else if (value.IsHolding<std::string>()) {
        name = value.UncheckedGet<std::string>();
    }
    if (name == _atheneaSettings->raster.GetString()) return athenea::usd::MeshVisibility::Raster;
    if (name == _atheneaSettings->rays.GetString()) return athenea::usd::MeshVisibility::Rays;
    if (name == _atheneaSettings->bvh.GetString()) return athenea::usd::MeshVisibility::Bvh;
    return athenea::usd::MeshVisibility::Automatic;
}

bool HdAtheneaRenderDelegate::GetSplatShadows() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:splatShadows"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetCloudShadows() const {
    // On unless the stage says otherwise: a cloud that casts nothing on the
    // floor under it is wrong, and the map costs one pass a light.
    const VtValue value = GetRenderSetting(TfToken("athenea:cloudShadows"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetDomePrefiltered() const {
    // On unless the stage says otherwise: a sampled dome is grain and a ray a
    // pixel on every mesh under it.
    const VtValue value = GetRenderSetting(TfToken("athenea:domePrefiltered"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

uint32_t HdAtheneaRenderDelegate::GetCloudShadowResolution() const {
    int64_t whole = 0;
    if (_WholeSetting(GetRenderSetting(TfToken("athenea:cloudShadowResolution")), whole)) {
        return static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX));
    }
    return 1024;
}

uint32_t HdAtheneaRenderDelegate::GetCloudShadowTerms() const {
    int64_t whole = 0;
    if (_WholeSetting(GetRenderSetting(TfToken("athenea:cloudShadowTerms")), whole)) {
        return static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX));
    }
    return 0;   // automatic
}

float HdAtheneaRenderDelegate::GetCloudShadowDensity() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:cloudShadowDensity"));
    if (value.IsHolding<float>()) return value.UncheckedGet<float>();
    if (value.IsHolding<double>()) return static_cast<float>(value.UncheckedGet<double>());
    return 1.0F;
}

bool HdAtheneaRenderDelegate::GetAntialias() const {
    // On unless the stage says otherwise: a gathered frame costs nothing to
    // antialias, and a caller that needs two frames to agree pixel by pixel
    // is the one who has to say so.
    const VtValue value = GetRenderSetting(TfToken("athenea:antialias"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

int HdAtheneaRenderDelegate::GetLightChoice() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->lightChoice);
    std::string name;
    if (value.IsHolding<TfToken>()) name = value.UncheckedGet<TfToken>().GetString();
    else if (value.IsHolding<std::string>()) name = value.UncheckedGet<std::string>();
    return name == "power" ? 0 : name == "reach" ? 1 : 2;
}

bool HdAtheneaRenderDelegate::GetChooseLights() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->chooseLights);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

uint32_t HdAtheneaRenderDelegate::GetLodBudget() const {
    int64_t whole = 0;
    if (_WholeSetting(GetRenderSetting(_atheneaSettings->lodBudget), whole)) {
        return static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX));
    }
    return 0;
}

uint32_t HdAtheneaRenderDelegate::GetLightSamples() const {
    int64_t whole = 0;
    if (_WholeSetting(GetRenderSetting(_atheneaSettings->lightSamples), whole)) {
        return static_cast<uint32_t>(std::clamp<int64_t>(whole, 1, UINT32_MAX));
    }
    return 1;
}

namespace {
/// An int render setting, however the host spelled its type.
uint32_t _UintSetting(const VtValue& value, uint32_t fallback, uint32_t least) {
    int64_t whole = 0;
    if (_WholeSetting(value, whole)) {
        return static_cast<uint32_t>(std::clamp<int64_t>(whole, least, UINT32_MAX));
    }
    return fallback;
}
}   // namespace

uint32_t HdAtheneaRenderDelegate::GetPathSamples() const {
    return _UintSetting(GetRenderSetting(_atheneaSettings->pathSamples), 1, 1);
}

uint32_t HdAtheneaRenderDelegate::GetPathBounces() const {
    return _UintSetting(GetRenderSetting(_atheneaSettings->pathBounces), 1, 0);
}

athenea::technique::PathLimits HdAtheneaRenderDelegate::GetPathLimits() const {
    // A limit of a kind: a negative int or nothing at all is none of its own.
    const auto limitOf = [&](const char* key) {
        const VtValue value = GetRenderSetting(TfToken(key));
        if (value.IsHolding<int>()) {
            const int v = value.UncheckedGet<int>();
            return v < 0 ? athenea::technique::kUnlimitedBounces : static_cast<uint32_t>(v);
        }
        if (value.IsHolding<unsigned int>()) {
            return value.UncheckedGet<unsigned int>();
        }
        return athenea::technique::kUnlimitedBounces;
    };
    athenea::technique::PathLimits limits;
    limits.rouletteDepth = _UintSetting(GetRenderSetting(TfToken("athenea:rouletteDepth")),
                                        athenea::technique::kDefaultRouletteDepth, 0);
    limits.diffuse = limitOf("athenea:diffuseBounces");
    limits.glossy = limitOf("athenea:glossyBounces");
    limits.transmission = limitOf("athenea:transmissionBounces");
    limits.volume = limitOf("athenea:volumeBounces");
    return limits;
}

uint32_t HdAtheneaRenderDelegate::GetMotionBuckets() const {
    return std::min(_UintSetting(GetRenderSetting(_atheneaSettings->motionBuckets), 4, 1), 8u);
}

bool HdAtheneaRenderDelegate::GetSplatReflections() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:splatReflections"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetSplatTransferIndirect() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:splatTransferIndirect"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetSplatDisplayBlend() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:splatDisplayBlend"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetFrameInFlight() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:frameInFlight"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetPathMis() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->pathMis);
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

std::map<std::string, float> HdAtheneaRenderDelegate::GetLightLevels() const {
    // Every `athenea:lightLevel:<group>` the settings hold, as a number.
    std::map<std::string, float> levels;
    const std::string prefix = "athenea:lightLevel:";
    for (const auto& [key, value] : _settingsMap) {
        const std::string& name = key.GetString();
        if (name.rfind(prefix, 0) != 0 || name.size() == prefix.size()) {
            continue;
        }
        if (value.IsHolding<float>()) levels[name.substr(prefix.size())] = value.UncheckedGet<float>();
        else if (value.IsHolding<double>()) levels[name.substr(prefix.size())] = float(value.UncheckedGet<double>());
        else if (value.IsHolding<int>()) levels[name.substr(prefix.size())] = float(value.UncheckedGet<int>());
    }
    return levels;
}

uint32_t HdAtheneaRenderDelegate::GetMeshLightSamples() const {
    int64_t whole = 0;
    return _WholeSetting(GetRenderSetting(TfToken("athenea:meshLightSamples")), whole)
               ? static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX))
               : 0u;
}

bool HdAtheneaRenderDelegate::GetMeshLights() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:meshLights"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetDomeVisible() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:domeVisible"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetScreenSpaceReflections() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:screenSpaceReflections"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetSkyOcclusion() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:skyOcclusion"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetScreenSpaceRefraction() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:screenSpaceRefraction"));
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

uint32_t HdAtheneaRenderDelegate::GetMeshAntialias() const {
    int64_t whole = 0;
    // Unset, one sample a pixel: the AOVs and light groups stay one sample a
    // pixel whatever this says, and only then do they sum to the beauty at an
    // edge. The programs a person looks through (athenea stage, athenea view,
    // the Blender add-on) ask for 4.
    return _WholeSetting(GetRenderSetting(TfToken("athenea:meshAntialias")), whole)
               ? static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX))
               : 0u;
}

uint32_t HdAtheneaRenderDelegate::GetSplatView() const {
    int64_t whole = 0;
    return _WholeSetting(GetRenderSetting(TfToken("athenea:splatView")), whole)
               ? static_cast<uint32_t>(std::clamp<int64_t>(whole, 0, UINT32_MAX))
               : 0u;
}

bool HdAtheneaRenderDelegate::GetHeadlight() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:headlight"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetGlassShadows() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:glassShadows"));
    return !value.IsHolding<bool>() || value.UncheckedGet<bool>();
}

float HdAtheneaRenderDelegate::GetRayMargin() const {
    const VtValue value = GetRenderSetting(TfToken("athenea:rayMargin"));
    if (value.IsHolding<float>()) return value.UncheckedGet<float>();
    if (value.IsHolding<double>()) return static_cast<float>(value.UncheckedGet<double>());
    return 1.0e-3F;
}

bool HdAtheneaRenderDelegate::GetPathAdaptive() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->pathAdaptive);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

float HdAtheneaRenderDelegate::GetPathError() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->pathError);
    if (value.IsHolding<float>()) return value.UncheckedGet<float>();
    if (value.IsHolding<double>()) return static_cast<float>(value.UncheckedGet<double>());
    return 0.02F;
}

std::optional<std::pair<double, double>> HdAtheneaRenderDelegate::GetLensOverride() const {
    // The same reason as the shutter below: a camera the engine made for
    // itself carries a diaphragm nowhere Hydra can see, since a free camera is
    // two matrices. The pair is (lens radius in scene units, focus distance),
    // and it beats a stage camera's own, so the viewer's slider is not
    // silently overruled by the stage.
    const VtValue value = GetRenderSetting(TfToken("athenea:lens"));
    if (value.IsHolding<GfVec2d>()) {
        const GfVec2d v = value.UncheckedGet<GfVec2d>();
        if (v[0] > 0.0) {
            return std::make_pair(v[0], v[1]);
        }
    }
    return std::nullopt;
}

std::optional<std::pair<double, double>> HdAtheneaRenderDelegate::GetShutterOverride() const {
    // A camera the engine made for itself (`athenea stage --eye`, `athenea view`'s
    // free camera) authors no shutter, so a caller that wants motion blur out
    // of one has to say the shutter here. A stage camera's own is used when
    // this is not set.
    const VtValue value = GetRenderSetting(_atheneaSettings->shutter);
    if (value.IsHolding<GfVec2d>()) {
        const GfVec2d v = value.UncheckedGet<GfVec2d>();
        return std::make_pair(v[0], v[1]);
    }
    return std::nullopt;
}

bool HdAtheneaRenderDelegate::GetDisableMotionBlur() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->disableMotionBlur);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetDisableDepthOfField() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->disableDepthOfField);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

bool HdAtheneaRenderDelegate::GetDenoise() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->denoise);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

uint32_t HdAtheneaRenderDelegate::GetPathTotal() const {
    return _UintSetting(GetRenderSetting(_atheneaSettings->pathTotal), 1, 1);
}

bool HdAtheneaRenderDelegate::GetSettleStreams() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->settleStreams);
    return value.IsHolding<bool>() && value.UncheckedGet<bool>();
}

athenea::usd::Technique HdAtheneaRenderDelegate::GetTechnique() const {
    const VtValue value = GetRenderSetting(_atheneaSettings->technique);
    std::string name;
    if (value.IsHolding<TfToken>()) {
        name = value.UncheckedGet<TfToken>().GetString();
    } else if (value.IsHolding<std::string>()) {
        name = value.UncheckedGet<std::string>();
    }
    return name == _atheneaSettings->rt.GetString() ? athenea::usd::Technique::RayTraced
                                                : athenea::usd::Technique::Raster;
}

HdRprim* HdAtheneaRenderDelegate::CreateRprim(TfToken const& typeId, SdfPath const& id) {
    if (typeId == HdPrimTypeTokens->particleField) {
        return new HdAtheneaParticleField(id);
    }
    if (typeId == HdPrimTypeTokens->points) {
        return new HdAtheneaPoints(id);
    }
    if (typeId == HdPrimTypeTokens->basisCurves) {
        return new HdAtheneaBasisCurves(id);
    }
    if (typeId == HdPrimTypeTokens->mesh) {
        return new HdAtheneaMesh(id);
    }
    if (typeId == HdPrimTypeTokens->volume) {
        return new HdAtheneaVolume(id);
    }
    return nullptr;
}

void HdAtheneaRenderDelegate::DestroyRprim(HdRprim* rprim) { delete rprim; }

HdInstancer* HdAtheneaRenderDelegate::CreateInstancer(HdSceneDelegate* delegate, SdfPath const& id) {
    return new HdAtheneaInstancer(delegate, id);
}

void HdAtheneaRenderDelegate::DestroyInstancer(HdInstancer* instancer) { delete instancer; }

HdSprim* HdAtheneaRenderDelegate::CreateSprim(TfToken const& typeId, SdfPath const& id) {
    if (typeId == HdPrimTypeTokens->material) {
        return new HdAtheneaMaterial(id);
    }
    if (HdPrimTypeIsLight(typeId)) {
        return new HdAtheneaLight(typeId, id);
    }
    if (typeId == HdPrimTypeTokens->extComputation) {
        // Skinning's inputs travel as ext computation prims (usdSkelImaging);
        // the mesh reads them at Sync and the engine runs the computation
        // itself, on the device.
        return new HdExtComputation(id);
    }
    if (typeId == HdPrimTypeTokens->coordSys) {
        // A coordinate system a material may name: the prim hdsi made for
        // it carries the name and the transform; a mesh reads its bindings.
        return new HdCoordSys(id);
    }
    return typeId == HdPrimTypeTokens->camera ? new HdAtheneaCamera(id) : nullptr;
}

HdSprim* HdAtheneaRenderDelegate::CreateFallbackSprim(TfToken const& typeId) {
    if (typeId == HdPrimTypeTokens->material) {
        return new HdAtheneaMaterial(SdfPath::EmptyPath());
    }
    if (HdPrimTypeIsLight(typeId)) {
        return new HdAtheneaLight(typeId, SdfPath::EmptyPath());
    }
    if (typeId == HdPrimTypeTokens->extComputation) {
        return new HdExtComputation(SdfPath::EmptyPath());
    }
    if (typeId == HdPrimTypeTokens->coordSys) {
        return new HdCoordSys(SdfPath::EmptyPath());
    }
    return typeId == HdPrimTypeTokens->camera ? new HdAtheneaCamera(SdfPath::EmptyPath()) : nullptr;
}

void HdAtheneaRenderDelegate::DestroySprim(HdSprim* sprim) { delete sprim; }

HdBprim* HdAtheneaRenderDelegate::CreateBprim(TfToken const& typeId, SdfPath const& id) {
    if (typeId == HdPrimTypeTokens->renderSettings) {
        return new HdAtheneaRenderSettings(id);
    }
    if (typeId == TfToken("openvdbAsset")) {
        return new HdAtheneaVolumeField(id);
    }
    if (typeId == TfToken("field3dAsset")) {
        return new HdAtheneaVolumeField(id, true);
    }
    return typeId == HdPrimTypeTokens->renderBuffer ? new HdAtheneaRenderBuffer(id, _engine.get()) : nullptr;
}

HdBprim* HdAtheneaRenderDelegate::CreateFallbackBprim(TfToken const& typeId) {
    if (typeId == HdPrimTypeTokens->renderSettings) {
        return new HdAtheneaRenderSettings(SdfPath::EmptyPath());
    }
    if (typeId == TfToken("openvdbAsset")) {
        return new HdAtheneaVolumeField(SdfPath::EmptyPath());
    }
    if (typeId == TfToken("field3dAsset")) {
        return new HdAtheneaVolumeField(SdfPath::EmptyPath(), true);
    }
    return typeId == HdPrimTypeTokens->renderBuffer ? new HdAtheneaRenderBuffer(SdfPath::EmptyPath(), _engine.get())
                                                    : nullptr;
}

void HdAtheneaRenderDelegate::DestroyBprim(HdBprim* bprim) { delete bprim; }

HdAovDescriptor HdAtheneaRenderDelegate::GetDefaultAovDescriptor(TfToken const& name) const {
    // A Cryptomatte layer is (id, coverage, id, coverage) and has to stay
    // float32: half would round an id into another id's name.
    if (name.GetString().rfind("CryptoObject", 0) == 0) {
        return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0F)));
    }
    // A host that only shows the colour, and copies it through host memory
    // to do so (Blender's viewport maps it and uploads it every frame), asks
    // for half floats with `athenea:colourHalf`: half the bytes each way. A
    // light group stays float, as an output is.
    if (name == HdAovTokens->color) {
        const VtValue half = GetRenderSetting(TfToken("athenea:colourHalf"));
        // A bool, or the int a Python host's True can arrive as.
        int64_t whole = 0;
        const bool wantsHalf = (half.IsHolding<bool>() && half.UncheckedGet<bool>()) ||
                               (_WholeSetting(half, whole) && whole != 0);
        return HdAovDescriptor(wantsHalf ? HdFormatFloat16Vec4 : HdFormatFloat32Vec4, false,
                               VtValue(GfVec4f(0.0F)));
    }
    if (name.GetString().rfind("lightGroup:", 0) == 0) {
        return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0F)));
    }
    if (name == HdAovTokens->depth) {
        return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0F));
    }
    if (name == HdAovTokens->primId || name == HdAovTokens->instanceId || name == HdAovTokens->elementId) {
        return HdAovDescriptor(HdFormatInt32, false, VtValue(-1));
    }
    if (name == HdAovTokens->Neye || name == HdAovTokens->normal || name == TfToken("albedo") ||
        name == TfToken("shadingNormal") || name == TfToken("material") || name == TfToken("materialRow") ||
        name == TfToken("throughPosition") || name == TfToken("throughTint") ||
        name == TfToken("transmissionColour") ||
        name.GetString().rfind("primvars:", 0) == 0) {
        return HdAovDescriptor(HdFormatFloat32Vec3, false, VtValue(GfVec3f(0.0F)));
    }
    return HdAovDescriptor();
}

PXR_NAMESPACE_CLOSE_SCOPE
