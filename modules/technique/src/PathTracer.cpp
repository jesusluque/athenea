// Copyright (c) 2026 jesus luque.
#include "athenea/technique/PathTracer.h"

#include "athenea/core/Log.h"
#include "athenea/core/Platform.h"
#include "athenea/technique/SplatShadows.h"

#include <algorithm>
#include <chrono>

#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"

namespace athenea::technique {

namespace {

/// The words of `moments` a kept path's entry takes: kKeptWords in the kernel.
constexpr uint64_t kKeptEntryWords = 34;

/// The same lights, lobes and surface the raster shading uses, plus a bounce.
/// Written as a generated kernel for the same reason MaterialShading is: it
/// dispatches to whatever materials the frame compiled.
// The kernel's source is held in raw literals broken into pieces under 16 KB,
// and none longer than 64 KB joined: MSVC's limits for a string literal.
const char* kPrelude = R"(
import athenea.light.lights_image;
// What a bake reads back of the material at its first vertex (BakePoints::material).
import athenea.material.material_sample;
import athenea.light.light_bvh;
import athenea.light.mesh_lights;
// The harmonics a bake projects onto, and the space a cloud is blended in.
import athenea.common.sh;
import athenea.common.color;
// The directions a transfer's visibility bits stand for.
import athenea.common.octahedral;

struct PathParams {
    uint samples;      // paths a pixel this call
    uint bounces;      // indirect bounces after the first hit
    uint seed;         // which samples these are
    uint accumulated;  // paths a pixel already in `sum`
    uint chooseLights;
    uint headlight;    // 1: with no lights, the first vertex is lit from the eye, as the raster lights it
    uint bakeCount;    // a bake: how many harmonics it fits, 1 (a colour) to 16
    // A BAKE THAT MEASURES TRANSFER RATHER THAN RADIANCE.
    //
    // 1: the coefficients that come back are not the light leaving this point
    // but how much of an environment reaches it -- visibility times the
    // cosine, projected onto the same basis, with the surface's own albedo
    // taken as one. What that buys is a cloud that can be lit by a sky it was
    // never baked under: the frame reads `albedo * dot(transfer, sky)`.
    // 2: the same, and which ways out are open at 16 x 16 cells over the
    // whole sphere rather than 8 x 8 over the half it faces; 3: at 32 x 32
    // (BakePoints::cellSide).
    uint transfer;
    uint adaptive;     // 1: a converged pixel takes no more paths
    float errorTarget; // relative standard error of the mean a pixel stops at
    uint minSamples;   // and not before this many
    uint ownRays;      // 1: the tracer casts its own primary rays (lens, distortion, motion)
    float lensRadius;  // scene units; 0 for a pinhole
    float focusDistance;
    float distortionK1;
    float distortionK2;
    uint buckets;      // motion blur: shutter slices; a sample's rays answer to one slice's mask bit
    uint mis;          // 1: the lights' and the material's strategies are weighed (power heuristic)
    uint cameraMoves;  // 1: the camera moves under the shutter: its view to world between two samples
    float4 cameraStart0; float4 cameraStart1; float4 cameraStart2;   // view to world at the earlier sample
    float4 cameraEnd0; float4 cameraEnd1; float4 cameraEnd2;         // and at the later
    float cameraTime0; // when the two samples are, and the shutter, in the same units
    float cameraTime1;
    float shutterOpen;
    float shutterClose;
    // Where the packed splat tables start, in float4 entries, and when a
    // shadow ray through the cloud gives up. Here rather than in a constant
    // buffer of their own: this kernel binds 31 buffers on Metal, which is
    // all Metal gives, so a block of its own would not fit (kSplats).
    uint splatFrames;
    uint splatColours;
    uint splatInstances;
    uint splatIndices;
    uint splatInstanceCount;
    float splatCut;
    // 1: a material in the frame cuts samples away, so a shadow ray asks each
    // surface it meets whether it is there (shadowPassesThrough); 0: the ray
    // ends at the first triangle, as it always did.
    uint shadowCutouts;
    // A BAKE KEPT AS SUMS, ITS DIRECT LIGHT APART FROM ITS INDIRECT.
    //
    // 1: no fit here. The planes are sums over this call's paths -- the
    // direct light's against each harmonic, then the indirect's, then the
    // brightest sample and the opacity, then the luminance's moments and the
    // paths' cost -- which a caller adds to over passes, filters where it
    // likes (the indirect only: the direct holds the shadows) and fits once
    // at the end (`athenea/usd/bake_resolve`). The fit is linear, so the two
    // fitted halves sum to what the fit of the whole gives.
    uint bakeSplit;
    // A TX TRANSFER THAT ALSO READS THE MATERIAL BACK (BakePoints::material):
    // 1: what the material is at each point's first vertex, averaged over
    // its samples, in four planes after everything else
    // (material_sample.slang).
    uint bakeMaterial;
    // GLASS SHADOWS (`athenea:glassShadows`, and a material of the frame is
    // glass: kMaterialGlassShadow): 1, next event estimation's shadow ray
    // goes on through up to kGlassLayers faces of glass whose transmission
    // is a delta, tinted by what each lets through, and the material's ray
    // that reaches the same light through the same glass is weighed against
    // it (glassPasses); 0: glass stops a shadow ray as anything does.
    uint glassShadows;
    // HOW FAR A RAY LEAVES A SURFACE THAT IS NO CROSSING (`athenea:rayMargin`),
    // as a share of how far the position is from the origin: off along the
    // normal and along the ray by it, with a TMin as long. A thousandth by
    // default, which is two centimetres at twenty metres: at a concave join
    // nearer than that the ray starts past the wall it should have met.
    float leave;
    // A BAKE SEEN FROM ONE PLACE (BakePoints::toward): 1, a gaussian facing
    // the point looks from within `towardRadius` of it, its polish kept.
    uint  bakeToward;
    // How many paths each of this pass's points took in the passes before
    // it: a point's directions go on along its sequence (bakeDirection).
    uint  bakeSampleBase;
    float towardX;
    float towardY;
    float towardZ;
    float towardRadius;
    // 1: the groups gather the emission groups' indirect light only
    // (PathSettings::groupsIndirect).
    uint  groupsIndirect;
    // WHAT A BOUNCE MEETS, KNOWN ALREADY (PathSettings::sceneCache): cells of
    // the world after the planes of `sum`, from `cacheBase`, `cacheSide` an
    // axis and `cachePlanes` planes of them. 0 planes: none.
    uint  cachePlanes;
    uint  cacheBase;
    // WHAT THE FRAME'S OWNER HOLDS (PathSettings::held): a float4 a pixel in
    // `sum` from `heldBase`, depth in w and colour in rgb. 0: none.
    uint  heldBase;
    float heldTolerance;
    uint  cacheSide;
    float cacheMinX;
    float cacheMinY;
    float cacheMinZ;
    float cacheCell;
    // 1: six cubes of cells, one a way a surface faces (its normal's largest
    // axis and sign), so the two sides of a wall thinner than a cell keep
    // their own light. They take the planes' place: no groups then.
    uint  cacheFacings;
    // THE PATHS KEPT FOR A DISPATCH OF THEIR OWN (kKept): how many `moments`
    // has room for after its planes (0: none are kept), which of the two
    // dispatches this is (0: the pixels'; 1: the kept paths', one a thread),
    // and how many thread groups across the second is.
    uint  keptCapacity;
    uint  keptPhase;
    uint  keptAcross;
    // WHAT THE PATHS HAVE SEEN OF EACH LIGHT (light_seen.slang): where the
    // counts a pass reads start in `moments`, how many cells there are (a
    // power of two; 0 for none) and a cell's side in the scene's units.
    uint  seenBase;
    uint  seenCells;
    float seenCell;
    // WHEN A PATH STOPS BEFORE ITS TOTAL (technique::PathLimits).
    // Russian roulette past this many bounces; 0: none.
    uint  rouletteDepth;
    // Bounces a path may take of each kind; 0xFFFFFFFF: as many as the
    // total allows.
    uint  diffuseBounces;
    uint  glossyBounces;
    uint  transmissionBounces;
    uint  volumeBounces;
    // 1: a vertex with delta lobes adds every light but a dome each of its
    // delta directions meets, whole, and its drawn ray leaves them out
    // (PathSettings::smoothLightHits, smoothHitsOn).
    uint  smoothHits;
    // 1: the light through a solid glass a shadow ray passes is next event
    // estimation's alone (PathSettings::solidGlassOnce, glassOnceOn).
    uint  glassOnce;
};

Texture2D<uint4>               visibility;   // (instance + 1, triangle); row 0 on top
RWStructuredBuffer<float4>     sum;          // paths added so far, a pixel
RWStructuredBuffer<float4>     colour;       // their mean
RWStructuredBuffer<float>      depth;
RWStructuredBuffer<uint>       moments;      // the luminance's second moment as float bits, a pixel; then 1 once adaptive sampling stopped the pixel, a pixel

static const float3 kPathLuminance = float3(0.2126, 0.7152, 0.0722);
ConstantBuffer<CameraParams>   camera;
StructuredBuffer<LightRecord>  lights;
uniform uint                   lightCount;
uniform uint                   lightMotionBase;   // in iesValues: moving lights' samples, 26 floats a record; 0: none moves
uniform uint                   lightNodeBase;
uniform uint                   lightTreeNodes;
uniform uint                   lightUnboundedCount;
uniform uint                   meshLightWords;   // the mesh lights' region in iesValues (mesh_lights.slang); 0: none
ConstantBuffer<PathParams>     path;

/// One round of PCG's output permutation over an LCG step: a hash of a
/// counter whose every input bit reaches every output bit.
uint pcgHash(uint input) {
    const uint state = input * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/// Everything that makes a sample -- the pixel, the frame's stream, which path
/// it is, which bounce, which dimension -- folded in one after another, each
/// through the full hash, so no two inputs meet by XOR and no arithmetic
/// progression in one survives into the output.
///
/// The path's index is absolute: `path.accumulated + sample`, so a frame
/// gathered in one pass and in many draws the same samples (checked to 4e-15).
///
/// What was here before mixed the inputs by XOR before one avalanche. Every
/// pixel had its own sequence and its own set (measured: 0 of 3072 shared
/// either), and neighbours' errors were independent (block variance fell
/// 4.42x and 15.94x for 2x2 and 4x4 against 4 and 16) -- and still the
/// variance of a pixel's mean fell as N^-0.86 rather than N^-1, which is
/// what samples correlated *within* a pixel look like. Fitted exponent on
/// sqrt: -0.428 before this change; the number after it is in the test.
float random(uint2 pixel, uint sample, uint bounce, uint which) {
    uint key = pcgHash(pixel.y * camera.width + pixel.x);
    key = pcgHash(key + path.seed);
    key = pcgHash(key + path.accumulated + sample);
    key = pcgHash(key + bounce);
    key = pcgHash(key + which);
    return float(key >> 8) * (1.0 / 16777216.0);
}

/// HOW MANY TIMES A PATH MAY GO THROUGH A SURFACE WITHOUT IT COUNTING AS A
/// BOUNCE: into a glass, out of it, or on inside it. A solid takes two, and
/// a glass ball standing in a glass tumbler four; eight leaves room for a
/// set of them, and is what bounds a ray caught inside a solid by total
/// internal reflection.
static const uint kFreeCrossings = 8;

/// HOW MANY FACES OF GLASS A SHADOW RAY GOES THROUGH before it is taken as
/// stopped: a lamp's lens is a solid of two faces, often behind a thin cover
/// of one more. The material's rays that reach a light through more than
/// this many are weighed as they were before glass let shadows through.
static const uint kGlassLayers = 4;

/// HOW FAR A RAY LEAVES THE SURFACE IT STARTS ON: off the surface on the
/// side it goes to, by what the position's precision needs and no more --
/// 1e-5 of its magnitude, some eighty float ulps, what the cut-out pass
/// already went on by. It was 1e-3 of the magnitude twice over (along the
/// normal and along the ray) and a TMin as long again: about 7 mm at a car's
/// tail, where the lens is a solid 1.1 mm thick. The ray into the lens
/// started past its far face and met the lamp having crossed one interface
/// of two -- one tint, one Fresnel -- so a red lens whose transmission colour
/// is sqrt(base) let 13% blue through instead of 1.6%: magenta tail lamps.
/// `scale` is the magnitude the position was computed at.
static const float kRayMargin = 1.0e-5;

float rayMargin(float scale) {
    return kRayMargin * max(1.0, scale);
}

/// The origin of a ray leaving `p` along `wi`: `margin` off the surface whose
/// normal is `n`, on the side `wi` goes to. The ray starts there with TMin =
/// `margin`, so the face it left is not met again.
float3 leaveSurface(float3 p, float3 n, float3 wi, float margin) {
    return p + (dot(n, wi) < 0.0 ? -n : n) * margin;
}

float2 random2(uint2 pixel, uint sample, uint bounce, uint which) {
    return float2(random(pixel, sample, bounce, which), random(pixel, sample, bounce, which + 1u));
}

// There was a power heuristic here. It is gone rather than left unused,
// because a function of that name invites being plugged back in: weighing
// next event estimation against a strategy that covers no analytic light is
// what lost half the dome. When mesh lights arrive the two strategies will
// genuinely overlap and a weight will belong again -- with a "does this
// direction reach light k, and with what radiance" beside lightPdf, which
// does not exist yet.
)";

/// Where the device traces, an indirect ray finds the next surface and a
/// shadow ray decides whether a light is reached. Without ray queries there is
/// no bounce to trace, so the tracer is direct light alone and says so.
const char* kRays = R"(
uniform RaytracingAccelerationStructure scene;

struct PathHit {
    uint4  seen;          // (instance + 1, triangle, 0, 0); 0 for nothing
    float  t;
    float2 barycentrics;  // of the committed triangle: where the ray met it
};

PathHit traceNearestFrom(float3 origin, float3 direction, float tMin, uint mask, bool cullBack) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = 3.0e38;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, cullBack ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE, mask, ray);
    query.Proceed();
    PathHit hit;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        hit.seen = uint4(query.CommittedInstanceID() + 1, query.CommittedPrimitiveIndex(), 0, 0);
        hit.t = query.CommittedRayT();
        hit.barycentrics = query.CommittedTriangleBarycentrics();
    } else {
        hit.seen = uint4(0);
        hit.t = 0.0;
        hit.barycentrics = float2(0.0);
    }
    return hit;
}

/// WHAT A SHADOW RAY GETS THROUGH between a surface and a light: one where
/// nothing stands, nothing where something opaque does, and -- with `glass`
/// -- the product of what each face of glass on the way lets through
/// (glassPasses), up to kGlassLayers of them. It leaves its surface by the
/// millimetre (its origin is often no traced hit: a bake's point, a cell's
/// origin), and goes from face to face by a hair, so a thin lens is two faces.
float3 shadowWalk(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask, bool glass) {
    const float scale = max(1.0, length(p));
    const float3 away = dot(n, wi) < 0.0 ? -n : n;
    RayDesc ray;
    ray.Origin = p + (away + wi) * (path.leave * scale);
    ray.TMin = path.leave * scale;
    // AIMED AT THE POINT IT ENDS AT, `p + wi * distance`, from the origin it
    // actually leaves: the origin stands a millimetre off p, across the ray
    // as well as along it, and a ray sent along `wi` from there for
    // `distance` ended that millimetre aside of the point -- through an
    // emitter's plane when it came at a slant, where the lamp then shadowed
    // itself (a glass box's floor went from 0.64 to 0.003). Before, its end
    // rode on the origin and an emitter's ray stopped 3e-3 of the scale short,
    // which stopped it before a lens's far face with the lamp 5 mm behind.
    // A light at infinity (a dome, a sun) is a direction, and keeps `wi`.
    float3 dir = wi;
    float reach = distance;
    if (distance < 1.0e29) {
        const float3 to = p + wi * distance - ray.Origin;
        reach = length(to);
        dir = reach > 0.0 ? to / reach : wi;
    }
    ray.Direction = dir;
    ray.TMax = max(reach, 0.0);
    if (ray.TMax <= ray.TMin) {
        return float3(1.0);
    }
    if (shadowCategory == kLightUnlinked && path.shadowCutouts == 0 && !glass) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, mask, ray);
        query.Proceed();
        return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? float3(0.0) : float3(1.0);
    }
    // Nearest first, one surface at a time: a light's link, a cut-out and a
    // glass are all questions asked of the surface met, and the ray goes on
    // past one that says no. A belly is dozens of feather cards deep.
    float3 through = float3(1.0);
    uint layers = 0;
    for (uint step = 0; step < 64; ++step) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, mask, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return through;
        }
        const bool linked = shadowCategory == kLightUnlinked ||
                            lightLinked(shadowCategory, instances[query.CommittedInstanceID()].categoriesLo,
                                        instances[query.CommittedInstanceID()].categoriesHi);
        if (linked) {
            PathHit hit;
            hit.seen = uint4(query.CommittedInstanceID() + 1, query.CommittedPrimitiveIndex(), 0, 0);
            hit.t = query.CommittedRayT();
            hit.barycentrics = query.CommittedTriangleBarycentrics();
            if (path.shadowCutouts == 0 || !shadowPassesThrough(hit, ray.Origin, dir)) {
                if (!glass || layers >= kGlassLayers) {
                    return float3(0.0);
                }
                through *= glassPasses(hit, ray.Origin, dir);
                ++layers;
                if (!any(through > float3(1.0e-4))) {
                    return float3(0.0);
                }
            }
        }
        const float t = query.CommittedRayT();
        ray.TMin = t + max(1.0e-4, t * 1.0e-5);
        if (ray.TMin >= ray.TMax) {
            return through;
        }
    }
    return through;
}

/// Whether anything stops a ray between a surface and a light: glass as
/// well, for the rays that ask only whether the way is open (a transfer's
/// cells, a glass's own).
bool pathOccluded(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return !any(shadowWalk(p, n, wi, distance, shadowCategory, mask, false) > float3(0.0));
}

/// What next event estimation's shadow ray gets through: past glass where
/// the frame lets it (`path.glassShadows`).
float3 pathShadow(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return shadowWalk(p, n, wi, distance, shadowCategory, mask, path.glassShadows != 0);
}

static const bool kTraces = true;
)";

/// The same two questions where the device traces only in a pipeline: CUDA
/// has OptiX and Slang offers no inline `RayQuery` for that target, so the
/// nearest hit comes back in a payload from a closest hit program and the
/// shadow ray is an any hit that ends the ray at the first occluder its
/// light is linked to. The linking loop the inline route walks -- trace,
/// test, move TMin past the hit, trace again -- is one traversal here, which
/// is what an any hit is for.
const char* kRaysPipeline = R"(
uniform RaytracingAccelerationStructure scene;

struct PathHit {
    uint4  seen;          // (instance + 1, triangle, 0, 0); 0 for nothing
    float  t;
    float2 barycentrics;  // of the committed triangle: where the ray met it
};

struct NearestPayload {
    uint4  seen;
    float  t;
    float2 barycentrics;
};

struct ShadowPayload {
    uint   occluded;
    uint   shadowCategory;
    uint   glass;     // 1: faces of glass let the ray on, tinted (pathShadow)
    uint   layers;    // how many it has gone through
    float3 through;   // and what they let through
};

[shader("miss")]
void pathNearestMiss(inout NearestPayload payload) {
    payload.seen = uint4(0);
    payload.t = 0.0;
    payload.barycentrics = float2(0.0);
}

[shader("closesthit")]
void pathNearestHit(inout NearestPayload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    payload.seen = uint4(InstanceID() + 1, PrimitiveIndex(), 0, 0);
    payload.t = RayTCurrent();
    payload.barycentrics = attributes.barycentrics;
}

[shader("miss")]
void pathShadowMiss(inout ShadowPayload payload) {
    payload.occluded = 0;
}

[shader("anyhit")]
void pathShadowAnyHit(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attributes) {
    // A light reaches only what its collection says: an occluder outside it
    // casts nothing, so the ray carries on past it.
    if (payload.shadowCategory != kLightUnlinked &&
        !lightLinked(payload.shadowCategory, instances[InstanceID()].categoriesLo,
                     instances[InstanceID()].categoriesHi)) {
        IgnoreHit();
        return;
    }
    // A cut-out asked where the ray met it: not there, and the ray goes on.
    PathHit hit;
    hit.seen = uint4(InstanceID() + 1, PrimitiveIndex(), 0, 0);
    hit.t = RayTCurrent();
    hit.barycentrics = attributes.barycentrics;
    if (path.shadowCutouts != 0 && shadowPassesThrough(hit, WorldRayOrigin(), WorldRayDirection())) {
        IgnoreHit();
        return;
    }
    // A face of glass: the ray goes on, tinted. The faces come in any order,
    // which a product does not mind. (A traversal may call an any hit twice
    // for one triangle unless the build forbids it; such a face would tint
    // twice.)
    if (payload.glass != 0 && payload.layers < kGlassLayers) {
        payload.through *= glassPasses(hit, WorldRayOrigin(), WorldRayDirection());
        ++payload.layers;
        if (any(payload.through > float3(1.0e-4))) {
            IgnoreHit();
            return;
        }
    }
    payload.occluded = 1;
    AcceptHitAndEndSearch();
}

PathHit traceNearestFrom(float3 origin, float3 direction, float tMin, uint mask, bool cullBack) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = 3.0e38;
    NearestPayload payload;
    payload.seen = uint4(0);
    payload.t = 0.0;
    payload.barycentrics = float2(0.0);
    TraceRay(scene, cullBack ? (RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES) : RAY_FLAG_FORCE_OPAQUE,
             mask, 0, 2, 0, ray, payload);
    PathHit hit;
    hit.seen = payload.seen;
    hit.t = payload.t;
    hit.barycentrics = payload.barycentrics;
    return hit;
}

float3 shadowWalk(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask, bool glass) {
    const float scale = max(1.0, length(p));
    const float3 away = dot(n, wi) < 0.0 ? -n : n;
    RayDesc ray;
    ray.Origin = p + (away + wi) * (path.leave * scale);
    ray.TMin = path.leave * scale;
    // AIMED AT THE POINT IT ENDS AT, `p + wi * distance`, from the origin it
    // actually leaves: the origin stands a millimetre off p, across the ray
    // as well as along it, and a ray sent along `wi` from there for
    // `distance` ended that millimetre aside of the point -- through an
    // emitter's plane when it came at a slant, where the lamp then shadowed
    // itself (a glass box's floor went from 0.64 to 0.003). Before, its end
    // rode on the origin and an emitter's ray stopped 3e-3 of the scale short,
    // which stopped it before a lens's far face with the lamp 5 mm behind.
    // A light at infinity (a dome, a sun) is a direction, and keeps `wi`.
    float3 dir = wi;
    float reach = distance;
    if (distance < 1.0e29) {
        const float3 to = p + wi * distance - ray.Origin;
        reach = length(to);
        dir = reach > 0.0 ? to / reach : wi;
    }
    ray.Direction = dir;
    ray.TMax = max(reach, 0.0);
    if (ray.TMax <= ray.TMin) {
        return float3(1.0);
    }
    ShadowPayload payload;
    payload.occluded = 0;
    payload.shadowCategory = shadowCategory;
    payload.glass = glass ? 1u : 0u;
    payload.layers = 0;
    payload.through = float3(1.0);
    // Not FORCE_OPAQUE: the any hit is where linking is decided.
    // Non-opaque whatever the instance says: the any hit is where a light's
    // link, a cut-out and a glass are asked. Back faces too where glass is
    // let through, as the inline route meets them: a solid's far face is
    // one, and its second tint.
    TraceRay(scene, glass ? RAY_FLAG_FORCE_NON_OPAQUE : (RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_FORCE_NON_OPAQUE),
             mask, 1, 2, 1, ray, payload);
    return payload.occluded != 0 ? float3(0.0) : payload.through;
}

bool pathOccluded(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return !any(shadowWalk(p, n, wi, distance, shadowCategory, mask, false) > float3(0.0));
}

float3 pathShadow(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return shadowWalk(p, n, wi, distance, shadowCategory, mask, path.glassShadows != 0);
}

static const bool kTraces = true;
)";

/// The same two questions through the scene's compute BVHs (bvh_rays), where
/// the device has no inline rays: on CUDA this keeps the tracer a compute
/// kernel. Its ray tracing pipeline (OptiX) compiled the raygen of a bake --
/// some 80 000 instructions, nineteen trace sites -- in over twenty minutes
/// and more than 25 GB of host memory, and failed outright where the memory
/// was not there. Here every ray calls one traversal that is not inlined.
/// The shadow walk is the inline route's: nearest first, one surface at a
/// time, so a light's link, a cut-out and a glass are asked of what it met.
const char* kRaysBvh = R"(
struct PathHit {
    uint4  seen;          // (instance + 1, triangle, 0, 0); 0 for nothing
    float  t;
    float2 barycentrics;  // of the triangle met: where the ray met it
};

/// A world ray's trace: taken into view space, where the trees are.
BvhHit pathBvhTrace(float3 origin, float3 direction, float tMin, float tMax, uint mask, bool cullBack, bool first) {
    const float3 o = bvhWorldToView(toWorld.row0, toWorld.row1, toWorld.row2, origin, 1.0);
    const float3 d = bvhWorldToView(toWorld.row0, toWorld.row1, toWorld.row2, direction, 0.0);
    return bvhTrace(o, d, tMin, tMax, mask, cullBack, first);
}

PathHit traceNearestFrom(float3 origin, float3 direction, float tMin, uint mask, bool cullBack) {
    const BvhHit found = pathBvhTrace(origin, direction, tMin, 3.0e38, mask, cullBack, false);
    PathHit hit;
    if (found.found()) {
        hit.seen = uint4(found.instance + 1, found.triangle, 0, 0);
        hit.t = found.t;
        hit.barycentrics = found.barycentrics;
    } else {
        hit.seen = uint4(0);
        hit.t = 0.0;
        hit.barycentrics = float2(0.0);
    }
    return hit;
}

float3 shadowWalk(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask, bool glass) {
    const float scale = max(1.0, length(p));
    const float3 away = dot(n, wi) < 0.0 ? -n : n;
    const float3 origin = p + (away + wi) * (path.leave * scale);
    float tMin = path.leave * scale;
    // Aimed at the point it ends at, as the inline route's (kRays).
    float3 dir = wi;
    float reach = distance;
    if (distance < 1.0e29) {
        const float3 to = p + wi * distance - origin;
        reach = length(to);
        dir = reach > 0.0 ? to / reach : wi;
    }
    const float tMax = max(reach, 0.0);
    if (tMax <= tMin) {
        return float3(1.0);
    }
    if (shadowCategory == kLightUnlinked && path.shadowCutouts == 0 && !glass) {
        return pathBvhTrace(origin, dir, tMin, tMax, mask, false, true).found() ? float3(0.0) : float3(1.0);
    }
    float3 through = float3(1.0);
    uint layers = 0;
    for (uint step = 0; step < 64; ++step) {
        const BvhHit found = pathBvhTrace(origin, dir, tMin, tMax, mask, false, false);
        if (!found.found()) {
            return through;
        }
        const bool linked = shadowCategory == kLightUnlinked ||
                            lightLinked(shadowCategory, instances[found.instance].categoriesLo,
                                        instances[found.instance].categoriesHi);
        if (linked) {
            PathHit hit;
            hit.seen = uint4(found.instance + 1, found.triangle, 0, 0);
            hit.t = found.t;
            hit.barycentrics = found.barycentrics;
            if (path.shadowCutouts == 0 || !shadowPassesThrough(hit, origin, dir)) {
                if (!glass || layers >= kGlassLayers) {
                    return float3(0.0);
                }
                through *= glassPasses(hit, origin, dir);
                ++layers;
                if (!any(through > float3(1.0e-4))) {
                    return float3(0.0);
                }
            }
        }
        tMin = found.t + max(1.0e-4, found.t * 1.0e-5);
        if (tMin >= tMax) {
            return through;
        }
    }
    return through;
}

bool pathOccluded(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return !any(shadowWalk(p, n, wi, distance, shadowCategory, mask, false) > float3(0.0));
}

float3 pathShadow(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return shadowWalk(p, n, wi, distance, shadowCategory, mask, path.glassShadows != 0);
}

static const bool kTraces = true;
)";

const char* kNoRays = R"(
struct PathHit {
    uint4  seen;
    float  t;
    float2 barycentrics;
};

PathHit traceNearestFrom(float3 origin, float3 direction, float tMin, uint mask, bool cullBack) {
    PathHit hit;
    hit.seen = uint4(0);
    hit.t = 0.0;
    hit.barycentrics = float2(0.0);
    return hit;
}

bool pathOccluded(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return false;
}

float3 pathShadow(float3 p, float3 n, float3 wi, float distance, uint shadowCategory, uint mask) {
    return float3(1.0);
}

static const bool kTraces = false;
)";

/// Splats between a surface and a light.
///
/// The path tracer traces triangles; a splat cloud is not one, and until this
/// a relit cloud lit a floor it never darkened. The query is the shadow
/// query the splat tracer already has (rt_shadow.slang), over the cloud's
/// tables packed into one buffer -- because this kernel is at Metal's limit
/// of 31 buffers and the four the query wants would not fit
/// (rt_shadow_packed.slang, technique::SplatShadows).
///
/// Only where the device has inline rays: a ray tracing pipeline would need
/// the whole traversal as an any hit program of its own, and this one already
/// carries two.
const char* kSplats = R"(
static const bool kSplatShadows = true;

StructuredBuffer<float4>          splatPacked;
uniform RaytracingAccelerationStructure splatScene;

/// The offsets the packing kernel wrote the tables at, out of `path`.
PackedShadow splatTables() {
    PackedShadow where;
    where.frames = path.splatFrames;
    where.colours = path.splatColours;
    where.instances = path.splatInstances;
    where.indices = path.splatIndices;
    where.instanceCount = path.splatInstanceCount;
    return where;
}

/// What the cloud lets through between a surface and a light: one, where it
/// stands in no light's way. Offset off the surface exactly as pathOccluded
/// offsets, so the two answers are about the same segment.
float splatVisibility(float3 p, float3 n, float3 wi, float distance) {
    const float scale = max(1.0, length(p));
    const float3 away = dot(n, wi) < 0.0 ? -n : n;
    AtheneaRay ray;
    ray.Origin = p + (away + wi) * (path.leave * scale);
    ray.Direction = wi;
    ray.TMin = path.leave * scale;
    ray.TMax = max(distance - ray.TMin, 0.0);
    if (ray.TMax <= ray.TMin) {
        return 1.0;
    }
    // Every particle between the two ends counts, however near or far.
    return packedShadowTransmittance(splatPacked, splatTables(), splatScene, ray, path.splatCut, 0.0, 3.0e38);
}
)";

const char* kNoSplats = R"(
static const bool kSplatShadows = false;
float splatVisibility(float3 p, float3 n, float3 wi, float distance) { return 1.0; }
)";

/// The denoiser's guides -- the first hit's albedo and shading normal -- are
/// written by a kernel of their own (kEntryGuides), not by the paths. They
/// were a variant of the path kernel once, and on Apple's M5 the GPU compiler
/// fails inside that variant ("Internal compiler error") for some materials --
/// a UsdPreviewSurface whose roughness and metallic are constants, while the
/// same material with them textured builds; the same source with fast math
/// builds too. Which change avoids it is the compiler's luck (dropping either
/// guide does, writing them after the paths does not), so the path kernel no
/// longer has the variant: it is the same kernel with the denoiser or
/// without, the frame that denoises compiles one large kernel and not two,
/// and the guides' buffer no longer competes for the 31 Metal binds with a
/// cloud's shadows.
const char* kAux = R"(
RWStructuredBuffer<float4> aux;   // the albedo's plane, the normal's, and four of what the surface is made of (PathAux)
)";

/// Baking: the first hit of every path comes from a ray a caller wrote down,
/// not from a camera. That is the whole of the difference between a frame and
/// a bake -- what a path does after its first vertex is the same integrator,
/// the same lights, the same bounces -- so the bake is a variant of this
/// kernel rather than a second one that would drift from it.
///
/// A variant and not a uniform because a buffer is what this kernel has none
/// of to spare on Metal: 31 is the limit (kSplats says the rest).
const char* kBake = R"(
import athenea.common.bake_fit;
static const bool kBake = true;
// The closures mark their lobes in this kernel alone, for the material read
// back at the first vertex (material_runtime's kAtheneaMarkLobes).
export static const bool kAtheneaMarkLobes = true;
/// Points a transfer's cells are traced from over the footprint (bakeCellOrigin).
static const uint kCellOrigins = 4u;
// Three entries a point: where it is and how far off to start; the normal of
// the surface under it, which the ray is sent down to find that surface; and
// the way the gaussian itself faces, w 1 where it is not the surface's -- a
// displaced gaussian stands off the mesh, tilted by the relief, and is lit and
// projected as the relief faces rather than as the flat mesh under it. That w
// carries a quarter of the material's metalness too (`bakeMetalness`).
StructuredBuffer<float4> bakeRays;

/// Whether the gaussian stands off the surface, turned by a relief.
bool bakeRaised(uint at) {
    return bakeRays[at * 3 + 2].w > 0.5;
}

/// The normal of the flat surface under it.
float3 bakeSurfaceNormal(uint at) {
    return normalize(bakeRays[at * 3 + 1].xyz);
}

/// THE METALNESS OF THE MATERIAL UNDER THE GAUSSIAN, as the conversion read
/// it: carried in the quarter below the raised flag of the third entry's w
/// (`1 + m / 4` raised, `m / 4` flat), so `w > 0.5` still says raised and
/// every reader of that flag reads it as it did. Zero from a caller that
/// writes no metalness, which then leaves the decision to the lobes alone.
float bakeMetalness(uint at) {
    const float w = bakeRays[at * 3 + 2].w;
    return saturate((w > 0.5 ? w - 1.0 : w) * 4.0);
}

/// THE MATERIAL AT THE FIRST VERTEX, read back (BakePoints::material): one
/// sample of it into the point's sums, before the bake keeps only its body.
void bakeMaterialAdd(inout MaterialSums sums, __constref LobeStack stack, uint at) {
    materialSumsAdd(sums, materialSampleOf(stack, bakeMetalness(at) > 0.0));
}

/// Which way the gaussian faces: its own where it said one, else the surface's.
float3 bakeFacing(uint at) {
    const float4 own = bakeRays[at * 3 + 2];
    return own.w > 0.5 ? normalize(own.xyz) : normalize(bakeRays[at * 3 + 1].xyz);
}

/// A FIBRE (mesh2splat --fibres): the third entry is its tangent, and its w
/// minus the strand's radius. A strand has no one normal: the diffuse a
/// cylinder sends is the Lambert of every normal round it averaged, sin of
/// the angle from the tangent over pi (Kajiya-Kay), which is what the tubes
/// of a path-traced groom look like from further than their width. So each
/// sample faces one of eight normals turned about the tangent, a stratum of
/// the circle with a jitter, and comes down onto the strand from that side:
/// the projection over the samples is then the average of the eight. Zonal
/// about the tangent, so it turns with the strand (proposal 106).
bool bakeFibre(uint at) {
    return bakeRays[at * 3 + 2].w < 0.0;
}

float bakeFibreRadius(uint at) {
    return bakeFibre(at) ? -bakeRays[at * 3 + 2].w : 0.0;
}

/// Which way a sample's gaussian faces: a fibre's turned normal, else bakeFacing.
float3 bakeFacingOf(uint at, uint sample) {
    if (!bakeFibre(at)) {
        return bakeFacing(at);
    }
    const float3 t = normalize(bakeRays[at * 3 + 2].xyz);
    float3 n = bakeRays[at * 3 + 1].xyz;
    n = normalize(n - t * dot(n, t));
    const float3 b = cross(t, n);
    const uint2 pixel = uint2(at % max(camera.width, 1u), at / max(camera.width, 1u));
    const float phi = 2.0 * 3.14159265358979 * (float(sample % 8u) + random2(pixel, sample, 0u, 53u).x) / 8.0;
    return n * cos(phi) + b * sin(phi);
}

/// The material a bake shades its first vertex with: its body, not its polish.
///
/// A gaussian carries one colour, and a reflection is exactly the part of a
/// surface that one colour cannot hold: baked in, it is the same from every
/// direction, and the chess set's marble came back as smooth grey plastic
/// with its veining gone -- the texture was there, at three percent of a
/// specular that covered it.
///
/// So the bake keeps what a colour *can* hold and what the renderer cannot
/// work out for itself: the diffuse lobes, which carry the texture and the
/// light that reached it, what a material transmits, and a conductor's
/// reflection -- a metal has no body but that, and dropping it would leave
/// gold black. What it drops is the dielectric polish and the sheen, which
/// `splat_relight` puts back at render time, from the metallic and roughness
/// the gaussian carries, and puts back *with a direction in it*.
///
/// In place: the lobes kept are moved down over the ones dropped. Returned
/// by value, the body was a second lobe stack beside the path's.
void bakeBody(inout LobeStack stack, uint at) {
    uint kept = 0;
    // A METAL IS WHAT THE MATERIAL SAYS IS ONE, not only what reflects like
    // one. The test below by reflectivity drops a dark metal: a car's paint
    // is OpenPBR at metalness 1 over a base of 0.05, its metal a Schlick of
    // F0 0.05, and every one of its gaussians baked to black. Where the
    // conversion says the material is metal at all, and the material did not
    // write its metal as a conductor (UsdPreviewSurface does, and then its
    // Schlick lobes are its dielectric and its coat), the Schlick lobes are
    // the metal: OpenPBR and standard_surface write their dielectric and
    // their coat as `dielectric_bsdf`, never as a Schlick.
    bool conductor = false;
    for (uint k = 0; k < stack.count; ++k) {
        conductor = conductor || stack.lobes[k].kind == kLobeConductor;
    }
    const bool saidMetal = bakeMetalness(at) > 0.0 && !conductor;
    for (uint k = 0; k < stack.count; ++k) {
        const Lobe lobe = stack.lobes[k];
        const bool diffuse = lobe.kind == kLobeOrenNayar || lobe.kind == kLobeBurley ||
                             lobe.kind == kLobeTranslucent || lobe.kind == kLobeHair;
        // A METAL IS NOT ALWAYS A conductor_bsdf.
        //
        // MaterialX writes OpenPBR's metal -- and Standard Surface's -- as a
        // generalized Schlick (the F82 parameterisation), not as a conductor:
        // the same reflection under another node. Dropped as polish, a metal
        // authored that way bakes to nothing at all: every one of a Mustang's
        // 27016 chrome gaussians stored the DC that decodes to black, against
        // the mesh's 0.19, while the same material written as
        // UsdPreviewSurface -- whose graph here does use conductor_bsdf --
        // baked 0.25 against the mesh's 0.32.
        //
        // What tells the two apart is the reflectivity at normal incidence.
        // A dielectric's is what its index of refraction gives: 0.04 at 1.5,
        // and 0.17 at diamond's 2.42, which is as far as any of them reaches.
        // A conductor's is half the light or more, and coloured with it. So a
        // Schlick whose F0 stands above a fifth is the metal it stands for.
        const float f0 = max(max(lobe.colour0.x, lobe.colour0.y), lobe.colour0.z);
        const bool metal = lobe.kind == kLobeConductor || (lobe.kind == kLobeSchlick && (f0 > 0.2 || saidMetal));
        const bool through = lobe.scatter == kScatterTransmit;
        if (diffuse || metal || through) {
            stack.lobes[kept] = lobe;
            kept += 1;
        }
    }
    stack.count = kept;
}


/// WHETHER THIS GAUSSIAN IS SEEN FROM THE BAKE'S ONE PLACE (PathParams::
/// bakeToward): it faces the point. A gaussian that does not bakes its body
/// over its hemisphere, as every bake does.
bool bakeTowardFaces(uint at) {
    if (path.bakeToward == 0) {
        return false;
    }
    const float3 point = float3(path.towardX, path.towardY, path.towardZ);
    const float3 toward = point - bakeRays[at * 3].xyz;
    const float d = length(toward);
    return d > 1.0e-6 && dot(toward / d, bakeFacing(at)) > 0.02;
}

/// Which way this sample looks at the point, in the world.
float3 bakeDirection(uint at, uint sample) {
    const float3 n = bakeFacingOf(at, sample);
    const uint2 pixel = uint2(at % max(camera.width, 1u), at / max(camera.width, 1u));
    // SEEN FROM ONE PLACE: from a point of the ball about it, drawn a sample
    // at a time, so the colour is the mean of what a camera standing anywhere
    // in that ball sees. Every sample of such a gaussian looks from there, so
    // the fit is of one direction: the bake takes a colour alone (degree 0),
    // and its mean is that light.
    if (bakeTowardFaces(at)) {
        const float2 a = random2(pixel, sample, 1u, 43u);
        const float2 b = random2(pixel, sample, 2u, 47u);
        const float z = 2.0 * a.x - 1.0;
        const float r = sqrt(max(1.0 - z * z, 0.0));
        const float phi = 2.0 * 3.14159265358979 * a.y;
        const float3 offset = float3(r * cos(phi), r * sin(phi), z) * (path.towardRadius * pow(b.x, 1.0 / 3.0));
        const float3 eye = float3(path.towardX, path.towardY, path.towardZ) + offset;
        const float3 d = eye - bakeRays[at * 3].xyz;
        const float l = length(d);
        if (l > 1.0e-6 && dot(d / l, n) > 0.0) {
            return d / l;
        }
    }
    // A SEQUENCE, not drawn and not a grid: the radiance leaving a glossy
    // surface swings by orders of magnitude across the hemisphere, so
    // directions taken at random leave one gaussian in the mirror of the sun
    // and its neighbour nowhere near it, and they must cover the hemisphere
    // evenly. A grid with a jitter in each cell did, for a count that is a
    // square: for any other, cells were left empty -- 32 paths on a grid of
)"
    R"(    // six a side never looked along a sixth of the turn near the normal --
    // while every path was still weighed as one of a whole cover, and the
    // bake came out darker (two passes of 32 for one of 64: 5 % under). The
    // R2 sequence (Roberts 2018) covers evenly at any count, and shifted
    // round the torus by the gaussian's own amount each of its points is
    // uniform, so the estimate is unbiased whatever the count. The index
    // goes on from the paths the gaussian already took (bakeSampleBase), so
    // passes add up to the one pass of their sum; the shift is of where the
    // gaussian stands, the same in every pass.
    const float3 stands = bakeRays[at * 3].xyz;
    const uint key = pcgHash(asuint(stands.x) ^ pcgHash(asuint(stands.y) ^ pcgHash(asuint(stands.z))));
    const float2 shift = float2(float(key & 0xFFFFu), float(pcgHash(key) & 0xFFFFu)) / 65536.0;
    const float index = float(path.bakeSampleBase + sample);
    const float2 u = frac(shift + frac(index * float2(0.7548776662466927, 0.5698402909980532)));
    // UNIFORM, and over the half of the sphere the surface faces.
    //
    // These directions are what the harmonics are projected over, and the
    // harmonics are orthonormal over the sphere and over nothing else: fitted
    // a coefficient at a time over a hemisphere they are not orthogonal, each
    // one explains the same light again, and their sum overshoots -- measured,
    // the pawn came back ten times too bright. So the integral is over the
    // sphere with the far half taken as nothing, which is what a one-sided
    // surface sends there. Drawing only from the near half and measuring it
    // with 2 pi is the same integral with none of the samples thrown away.
    //
    // Not cosine weighted: the cosine belongs to a reflection integral, and
    // this one is a projection.
    return bakeAim(n, u);
}

/// THE SAME OVER THE WHOLE SPHERE (task TX, step 5): the stratum's height
/// stretched to [-1, 1], and a direction below the surface its mirror image
/// through the tangent plane, so the grid covers both halves evenly. What a
/// transmitting gaussian's transfer draws its first direction from.
float3 bakeSphereDirection(uint at, uint sample) {
    const float3 n = bakeFacingOf(at, sample);
    const uint2 pixel = uint2(at % max(camera.width, 1u), at / max(camera.width, 1u));
    const uint side = max(uint(sqrt(float(max(path.samples, 1u))) + 0.5), 1u);
    const uint2 cell = uint2(sample % side, (sample / side) % side);
    const float2 u = saturate((float2(cell) + random2(pixel, sample, 0u, 41u)) / float(side));
    const float z = 2.0 * u.x - 1.0;
    const float3 up = bakeAim(n, float2(abs(z), u.y));
    return z >= 0.0 ? up : up - 2.0 * dot(up, n) * n;
}

/// Whether a sample looks at the surface from the side it faces. Every one of
/// them does now that they are drawn from that half, and the test stands for
/// a normal that is not quite the one the ray was built on.
bool bakeInFront(uint at, uint sample) {
    return dot(bakeDirection(at, sample), bakeFacingOf(at, sample)) > 0.0;
}

/// THE SURFACE UNDER A GAUSSIAN, MET FROM OUTSIDE ITS GLASS. The ray down
/// the normal starts `offset` over the gaussian's centre -- a ten-thousandth
/// of the model (mesh2splat_span), half a millimetre on a car -- and a
/// gaussian of a solid thinner than its cell stands inside it: the Corvette's
/// tail lenses are 1.1 mm thick under cells of 8.8 mm, and a lens gaussian's
/// ray started between the faces and met the far one from inside. Its bake
/// then saw the lamp through that face alone: 7371 of the pilotos layer's
/// lens gaussians facing the eye read blue 0.125 of red, one tint, and the
/// 416 facing the lamp 0.016. So where the ray meets a transmitting face
/// from behind, it started inside that glass: the face over the centre, a
/// little way back along the normal, is the one to come down onto from
/// outside -- found by a ray up the normal, and the ray down starts past it.
PathHit bakeSurfaceUnder(float3 from, float3 n, float offset, uint mask) {
    const PathHit hit = traceNearestFrom(from, -n, offset * 0.01, mask, true);
    const Found f = foundHit(hit, from, -n);
    if (!f.valid) {
        return hit;
    }
    const float3 ng = normalize(applyRows(toWorld, f.s.geometricNormal, 0.0));
    if (dot(ng, -n) <= 0.0 || (materials[materialRowOf(f.s)].flags & kMaterialTransmits) == 0u) {
        return hit;   // met from outside, or no glass
    }
    const float scale = max(1.0, length(from));
    const PathHit over = traceNearestFrom(from, n, offset * 0.01, mask, false);
    if (over.seen.x == 0 || over.t > 1.0e-2 * scale) {
        return hit;
    }
    const PathHit outside = traceNearestFrom(from + n * (over.t + offset), -n, offset * 0.01, mask, true);
    return outside.seen.x != 0 ? outside : hit;
}

Found foundBaked(uint at, uint sample, uint mask) {
    const float4 o = bakeRays[at * 3];   // the point, and how far off the surface to start
    if (!bakeInFront(at, sample)) {
        return foundNothing();   // behind the surface: this sample is a zero, and costs no ray
    }
    // WHICH SURFACE, and FROM WHERE, are two questions.
    //
    // The surface is found by a ray straight down the normal, which always
    // meets the point it was built from. Aiming the ray along the direction
    // the sample looks from was tried instead, and at grazing angles it
    // travels beside the surface rather than onto it: on the pawn 55000
    // gaussians of 729073 found nothing, came back black, and speckled the
    // model in a way no number of paths touched.
    //
    // The direction is the sample's, and it is set afterwards: the geometry
    // is the same point either way, and what the material is asked is what it
    // sends towards the eye -- which for a bake is wherever this sample looks
    // from.
    const float4 surface = bakeRays[at * 3 + 1];
    // A fibre's sample comes down onto the strand's side it faces: from its
    // radius off the centre line, past the offset.
    const float3 n = bakeFibre(at) ? bakeFacingOf(at, sample) : normalize(surface.xyz);
    float3 from = o.xyz + n * (o.w + bakeFibreRadius(at));
    // OVER THE GAUSSIAN'S FOOTPRINT, where the caller gave its width (the w
    // of the normal): each sample comes down onto a point of a disc half that
    // wide rather than onto the centre. A gaussian that stands for a block of
    // cells carries the block's light, and what one point's paths happen to
    // catch -- a glint of the sun at 64 paths -- is no longer spread over the
    // whole block.
    if (surface.w > 0.0 && !bakeFibre(at)) {
        const uint2 pixel = uint2(at % max(camera.width, 1u), at / max(camera.width, 1u));
        const float2 u = random2(pixel, sample, 0u, 43u);
        const float radius = 0.5 * surface.w * sqrt(u.x);
        const float phi = 2.0 * 3.14159265358979 * u.y;
        const float3 tangent = abs(n.z) < 0.999 ? normalize(cross(float3(0.0, 0.0, 1.0), n)) : float3(1.0, 0.0, 0.0);
        const float3 bitangent = cross(n, tangent);
        from += (tangent * cos(phi) + bitangent * sin(phi)) * radius;
    }
    const PathHit hit = bakeSurfaceUnder(from, n, o.w, mask);
    Found f = foundHit(hit, from, -n);
    if (f.valid) {
        // A DISPLACED GAUSSIAN IS SHADED AS THE RELIEF FACES. The mesh the
        // tracer holds is the flat one, so the point found is the one the
        // relief stands on, and the normal its material builds on -- its
        // normal map included -- is the relief's: bump mapping, which is the
        // relief's light without the shadows the relief casts on itself.
        const float4 own = bakeRays[at * 3 + 2];
        if (own.w > 0.5) {
            const float3 w = normalize(own.xyz);
            // World to view is the transpose: the view is a rotation, or a
            // reflection of one.
            f.s.normal = normalize(float3(toWorld.row0.x * w.x + toWorld.row1.x * w.y + toWorld.row2.x * w.z,
                                          toWorld.row0.y * w.x + toWorld.row1.y * w.y + toWorld.row2.y * w.z,
                                          toWorld.row0.z * w.x + toWorld.row1.z * w.y + toWorld.row2.z * w.z));
        }
        f.eye = f.positionWorld + bakeDirection(at, sample) * o.w;
        f.rayOrigin = f.eye;
        f.rayT = o.w;
    }
    return f;
}

/// One basis function where a sample looks from.
///
/// The cloud stores its colours as harmonics of the direction from the eye to
)"
R"(/// the splat, so the basis is read at `-towards`: the sample looks from the
/// surface out, and the renderer looks the other way along the same line.
float bakeBasisAt(uint at, uint sample, uint basis) {
    return shBasisValue(basis, -bakeDirection(at, sample));
}


/// Which way the surface under a gaussian faces.
float3 bakeNormalAt(uint at) {
    return bakeFacing(at);
}

/// WHERE A TRANSFER'S CELLS ARE TRACED FROM, over the gaussian's footprint:
/// origin `k` of `kCellOrigins` comes down onto a point of a disc as wide as
/// the gaussian (the w of the normal, negative where only the cells take it:
/// the paths stay at the centre), and 0 is the centre the paths found. A
/// cell traced from one point is a sample of one point: a gaussian over a
/// groove narrower than itself read the groove's shadow whole, its neighbour
/// none of it, and a lip of a pawn's gold ring drew a dashed dark line where
/// the path traced frame has a faint, even one. An origin whose ray finds no
/// surface, or one farther than the footprint, stands at the centre.
bool bakeCellOrigin(uint at, uint k, uint mask, float3 centre, out float3 p, out float3 n) {
    p = centre;
    n = float3(0.0, 0.0, 1.0);
    const float4 o = bakeRays[at * 3];
    const float4 surface = bakeRays[at * 3 + 1];
    const float wide = abs(surface.w);
    if (k == 0u || !(wide > 0.0) || bakeFibre(at)) {
        return false;   // a fibre's cells are traced from the centre's point
    }
    const float3 axis = normalize(surface.xyz);
    // Stratified over the disc: the k-th of the ring's angles, a radius by
    // the point's own hash so neighbours do not line up.
    const uint2 pixel = uint2(at % max(camera.width, 1u), at / max(camera.width, 1u));
    const float2 u = random2(pixel, k, 0u, 47u);
    const float radius = wide * sqrt((float(k) - 0.5 + 0.5 * u.x) / float(kCellOrigins - 1u));
    const float phi = 2.0 * 3.14159265358979 * (float(k) + u.y) / float(kCellOrigins - 1u);
    const float3 tangent = abs(axis.z) < 0.999 ? normalize(cross(float3(0.0, 0.0, 1.0), axis)) : float3(1.0, 0.0, 0.0);
    const float3 bitangent = cross(axis, tangent);
    const float3 from = o.xyz + axis * o.w + (tangent * cos(phi) + bitangent * sin(phi)) * radius;
    const PathHit hit = bakeSurfaceUnder(from, axis, o.w, mask);
    const Found f = foundHit(hit, from, -axis);
    if (!f.valid || length(f.positionWorld - centre) > 2.0 * wide) {
        return false;
    }
    p = f.positionWorld;
    n = normalize(applyRows(toWorld, f.s.normal, 0.0));
    if (dot(n, axis) < 0.0) {
        n = -n;
    }
    return true;
}


)";

const char* kNoBake = R"(
static const bool kBake = false;
static const uint kCellOrigins = 4u;
Found foundBaked(uint at, uint sample, uint mask) { return foundNothing(); }
void bakeBody(inout LobeStack stack, uint at) {}
void bakeMaterialAdd(inout MaterialSums sums, __constref LobeStack stack, uint at) {}
bool bakeTowardFaces(uint at) { return false; }
float3 bakeDirection(uint at, uint sample) { return float3(0.0, 0.0, 1.0); }
float3 bakeSphereDirection(uint at, uint sample) { return float3(0.0, 0.0, 1.0); }
float bakeBasisAt(uint at, uint sample, uint basis) { return 0.0; }
bool bakeRaised(uint at) { return false; }
float3 bakeSurfaceNormal(uint at) { return float3(0.0, 0.0, 1.0); }
static const float kBakeMeasure = 0.0;
uint bakeBand(uint k) { return 0; }
float3 bakeNormalAt(uint at) { return float3(0.0, 0.0, 1.0); }
bool bakeCellOrigin(uint at, uint k, uint mask, float3 centre, out float3 p, out float3 n) {
    p = centre;
    n = float3(0.0, 0.0, 1.0);
    return false;
}
void bakeEncode(inout float3 c[16], uint count, float3 n, float3 brightest) {}
void bakeGram(float3 n, out float e[6][10], uint evens[6], uint ne, uint odds[10], uint no) {
    for (uint i = 0; i < 6; ++i) {
        for (uint j = 0; j < 10; ++j) {
            e[i][j] = 0.0;
        }
    }
}
void bakeFit(inout float3 c[16], float e[6][10], uint evens[6], uint ne, uint odds[10], uint no,
             float measure) {}
)";

/// The surface a hit lands on, its material evaluated, and the light it
/// gathers: shared by the camera's hit and the bounce's, so the two are shaded
/// by the same rules.
/// The light groups: declared only in the kernel of a frame that has them.
/// Their planes live in `sum` after the colour's -- the sums at planes
/// 1..groupCount, the means after those -- since a Metal kernel binds at
/// most 31 buffers and this one is at the limit: two more put it at
/// buffer(32), which the compiler in the process never returned from.
const char* kGroups = R"(
static const bool kLightGroups = true;
uniform uint                   groupCount;
// Eight registers and a select each, never an array indexed by the group
// nor a buffer written inside the bounce loop: either made the Metal
// compiler take longer than ten minutes over this kernel.
struct Groups {
    float3 g0; float3 g1; float3 g2; float3 g3; float3 g4; float3 g5; float3 g6; float3 g7;
};
Groups groupsZero() {
    Groups g;
    g.g0 = float3(0.0); g.g1 = float3(0.0); g.g2 = float3(0.0); g.g3 = float3(0.0);
    g.g4 = float3(0.0); g.g5 = float3(0.0); g.g6 = float3(0.0); g.g7 = float3(0.0);
    return g;
}
void addGroup(inout Groups g, uint group, float3 c) {
    g.g0 += group == 1u ? c : float3(0.0);
    g.g1 += group == 2u ? c : float3(0.0);
    g.g2 += group == 3u ? c : float3(0.0);
    g.g3 += group == 4u ? c : float3(0.0);
    g.g4 += group == 5u ? c : float3(0.0);
    g.g5 += group == 6u ? c : float3(0.0);
    g.g6 += group == 7u ? c : float3(0.0);
    g.g7 += group == 8u ? c : float3(0.0);
}
float3 groupOf(Groups g, uint k) {
    return k == 0u ? g.g0 : k == 1u ? g.g1 : k == 2u ? g.g2 : k == 3u ? g.g3
         : k == 4u ? g.g4 : k == 5u ? g.g5 : k == 6u ? g.g6 : g.g7;
}
void endGroups(uint at, uint pixels, Groups g, float alpha, float totalSamples) {
    for (uint k = 0; k < groupCount && k < 8; ++k) {
        const uint slot = (1u + k) * pixels + at;
        const float4 kept = path.accumulated != 0 ? sum[slot] : float4(0.0);
        const float4 now = kept + float4(groupOf(g, k), alpha);
        sum[slot] = now;
        sum[(1u + groupCount + k) * pixels + at] = totalSamples > 0.0 ? now / totalSamples : float4(0.0);
    }
}
void groupsAdd(inout Groups g, float3 a0, float3 a1, float3 a2, float3 a3, float3 a4, float3 a5, float3 a6, float3 a7) {
    g.g0 += a0; g.g1 += a1; g.g2 += a2; g.g3 += a3; g.g4 += a4; g.g5 += a5; g.g6 += a6; g.g7 += a7;
}
/// A pixel's kept paths' shares added to the groups' sums its thread wrote (pathResolve).
void resolveGroups(uint at, uint pixels, Groups g, float totalSamples) {
    for (uint k = 0; k < groupCount && k < 8; ++k) {
        const uint slot = (1u + k) * pixels + at;
        const float4 now = sum[slot] + float4(groupOf(g, k), 0.0);
        sum[slot] = now;
        sum[(1u + groupCount + k) * pixels + at] = totalSamples > 0.0 ? now / totalSamples : float4(0.0);
    }
}
)";

const char* kNoGroups = R"(
static const bool kLightGroups = false;
struct Groups { float3 g0; };
Groups groupsZero() { Groups g; g.g0 = float3(0.0); return g; }
void addGroup(inout Groups g, uint group, float3 c) {}
float3 groupOf(Groups g, uint k) { return float3(0.0); }
void endGroups(uint at, uint pixels, Groups g, float alpha, float totalSamples) {}
void groupsAdd(inout Groups g, float3 a0, float3 a1, float3 a2, float3 a3, float3 a4, float3 a5, float3 a6, float3 a7) {}
void resolveGroups(uint at, uint pixels, Groups g, float totalSamples) {}
)";

/// The volumes: the medium module and the frame's words, in the kernel of
/// a frame that has volumes; stubs that scatter nothing otherwise, so a
/// frame without compiles exactly the kernel it always did.
const char* kVolumes = R"(
// Emitting triangles as a light (EmissiveTable.h), in a frame with media as
// in one without: a collision in a medium samples them as a surface does.
static const bool kEmissive = true;
StructuredBuffer<float>        emissiveTable;
uniform uint                   emissiveOn;
float emissiveWord(uint i) { return emissiveTable[i]; }
// This kernel is compiled with its locals defined (ShaderLibrary::loadSource).
static const bool kVolumes = true;
StructuredBuffer<uint> volumeWords;   // world::VolumeSet's words: header, records, grids, leaf maxima
/// The first real collision along the ray among the frame's volumes before
/// tMax, if any: each volume's own free flight, the nearest of them.
bool mediumScatterAny(float3 origin, float3 direction, float tMin, float tMax, inout uint2 rng, out float t,
                      out float3 albedo, out float g, out float3 emission, out uint2 categories) {
    t = tMax;
    albedo = float3(1.0);
    g = 0.0;
    emission = float3(0.0);
    categories = uint2(0u);
    bool any = false;
    const uint count = volumeCount(volumeWords);
    for (uint v = 0; v < count; ++v) {
        const VolumeRecord r = volumeRecord(volumeWords, v);
        float tv;
        if (mediumScatter(volumeWords, r, origin, direction, tMin, t, rng, tv) && tv < t) {
            t = tv;
            albedo = r.albedo;
            g = r.g;
            emission = r.emission;
            categories = uint2(r.categoriesLo, r.categoriesHi);
            any = true;
        }
    }
    return any;
}
float mediumTransmittanceAny(float3 origin, float3 direction, float tMin, float tMax, inout uint2 rng) {
    float transmittance = 1.0;
    const uint count = volumeCount(volumeWords);
    for (uint v = 0; v < count; ++v) {
        transmittance *= mediumTransmittance(volumeWords, volumeRecord(volumeWords, v), origin, direction, tMin, tMax, rng);
    }
    return transmittance;
}
)";

const char* kNoVolumes = R"(
static const bool kVolumes = false;
// Emitting triangles as a light (EmissiveTable.h).
static const bool kEmissive = true;
StructuredBuffer<float>        emissiveTable;
uniform uint                   emissiveOn;
float emissiveWord(uint i) { return emissiveTable[i]; }
bool mediumScatterAny(float3 origin, float3 direction, float tMin, float tMax, inout uint2 rng, out float t,
                      out float3 albedo, out float g, out float3 emission, out uint2 categories) {
    t = tMax;
    albedo = float3(1.0);
    g = 0.0;
    emission = float3(0.0);
    categories = uint2(0u);
    return false;
}
float mediumTransmittanceAny(float3 origin, float3 direction, float tMin, float tMax, inout uint2 rng) { return 1.0; }
float mediumRandom(inout uint2 state) { return 0.0; }
uint2 mediumStreamOf(uint pixelIndex, uint seed, uint pathIndex, uint bounce, uint purpose) { return uint2(0u); }
float hgPhase(float cosTheta, float g) { return 0.0; }
float3 hgSample(float3 wo, float g, float2 u) { return -wo; }
)";

/// THE PATHS THAT LAND ON GLASS ARE KEPT, AND GO ON IN A DISPATCH OF THEIR OWN.
///
/// The threads of a group run together, and a group pays for every branch
/// any of its threads takes (docs/decisions.md, 17 Nov): one thread shading
/// a glass makes its group pay that material at every face the path crosses.
/// So a path whose ray lands on a row that transmits, past its first vertex,
/// is not shaded where it landed: what the rest of it needs is written into
/// `moments` after its planes -- an entry a path, taken by an atomic count --
/// and the pixel's thread goes on to its next sample. A second dispatch of
/// the same kernel, a thread an entry, takes each from the step it stopped at
/// to its end and leaves its colour in the entry; `pathResolve`, a thread a
/// pixel, adds a pixel's entries to its sums by the list the pixel's thread
/// made of them. The random numbers are the pixel's, the sample's and the
/// bounce's, so the path is the one the pixel's thread would have traced;
/// what differs is the order a pixel's samples are summed in, and the lot a
/// shadow ray draws at a cut-out, which is keyed by how many its thread has
/// drawn (gShadowDraws): another draw of the same lot. (A material that
/// takes a screen derivative from the thread's quad, a bump, takes it past
/// the first vertex from whatever its neighbours shade, here as there.)
///
/// A path is kept once: taken up again, it goes to its end whatever it
/// lands on. Kept again each time it changed between glass and the rest,
/// a dispatch for each, was slower (17.8 s where 16.4, the flat Sponza with
/// the glass knight).
///
/// `moments` after its two planes: a plane of list heads (entry + 1, 0 for
/// none), the count, then the entries. An entry, in words:
///   0 the pixel; 1 the sample and the step; 2 bounce, crossed, passed, the
///   glass layers and two flags; 3 the next entry of the pixel (+ 1);
///   4-6 throughput; 7-9 the light carried so far; 10 the opacity; 11 the
///   density of the direction that reached here; 12-14 where it was drawn;
///   15-17 the normal there; 18-19 its categories; 20-24 the hit (instance
///   + 1, triangle, t, barycentrics); 25-27 where the ray left; 28-30 along
///   what; 31 the bounces taken of each kind, a byte each; 32 the part of
///   11's density that was allowed to go on (pdfGoingOn).
/// And once it has gone on: 4-6 its colour times its opacity, 7 the square
/// of that luminance, 8-31 what it added to each light group.
const char* kKept = R"(
static const bool kKeptBuilt = true;
static const uint kKeptWords = 34u;

uint keptHeadAt(uint at) { return 2u * camera.width * camera.height + at; }
uint keptCountAt() { return 3u * camera.width * camera.height; }
uint keptEntryAt(uint slot) { return 3u * camera.width * camera.height + 1u + slot * kKeptWords; }
uint keptCount() { return min(moments[keptCountAt()], path.keptCapacity); }
uint keptTake() {
    uint was;
    InterlockedAdd(moments[keptCountAt()], 1u, was);
    return was;
}
void keptPut3(uint e, float3 v) {
    moments[e] = asuint(v.x);
    moments[e + 1u] = asuint(v.y);
    moments[e + 2u] = asuint(v.z);
}
float3 keptGet3(uint e) {
    return float3(asfloat(moments[e]), asfloat(moments[e + 1u]), asfloat(moments[e + 2u]));
}
)";

/// Where no path is kept: a ray tracing pipeline's kernel.
const char* kNoKept = R"(
static const bool kKeptBuilt = false;
static const uint kKeptWords = 34u;
uint keptHeadAt(uint at) { return 0u; }
uint keptCountAt() { return 0u; }
uint keptEntryAt(uint slot) { return 0u; }
uint keptCount() { return 0u; }
uint keptTake() { return 0xFFFFFFFFu; }
void keptPut3(uint e, float3 v) {}
float3 keptGet3(uint e) { return float3(0.0); }
)";

const char* kBody = R"(
/// Paths are kept where the kernel traces inline, draws a frame and has no
/// medium: a bake's sums are a point's own, and a medium's collisions carry
/// a random stream the entry has no word for.
static const bool kKept = kKeptBuilt && kTraces && !kBake && !kVolumes;

/// THE LIGHT A TRANSPARENT SURFACE LETS THROUGH (UsdPreviewSurface 2.6,
/// opacityMode transparent): what its specular lobes -- every lobe but the
/// diffuse ones, which the opacity already scales -- do not reflect back
/// toward `toEye`.
///
/// The specification keeps the specular at full weight at any opacity, so a
/// window at opacity 0 still reflects the sky, and says nothing of what is
/// behind but that it shows through. Taken as (1 - opacity) of what is
/// behind, whole, a window reflects its specular and passes everything as
/// well: one window gains its few per cent, a stack of them gains a few per
/// cent each. The sparrow's belly is dozens of feather cards, transparent by
/// default and a quarter metallic: under a dome of radiance one it read 7.
/// A clear glass sheet passes 1 - F, and so does this.
float3 transparentPasses(__constref LobeStack stack, float3 toEye) {
    float3 reflected = float3(0.0);
    for (uint k = 0; k < stack.count; ++k) {
        const uint kind = stack.lobes[k].kind;
        if (kind == kLobeOrenNayar || kind == kLobeBurley || kind == kLobeTranslucent) {
            continue;
        }
        reflected += stack.lobes[k].weight * lobeAlbedo(stack.lobes[k], toEye);
    }
    return saturate(float3(1.0) - reflected);
}

/// What a path reads again of the inputs its material was evaluated with:
/// the point, its shading normal and where it was seen from. The whole
/// MaterialInputs (the mesh's record, the object's frame, the footprint) was
/// 352 bytes a shading state kept and copied for these three.
struct ShadedPoint {
    float3 positionWorld;
    float3 normalWorld;
    float3 viewPosition;
};

struct Shaded {
    LobeStack      stack;
    ShadedPoint    inputs;
    float3         toEye;
    float          depth;
    uint           categoriesLo;   // the instance's, for a light's link
    uint           categoriesHi;
    bool           valid;
    bool           coverage;       // its opacity is coverage (a cutout row): the sample is there, or it is not
    bool           transparent;    // opacityMode transparent: specular whole, (1 - opacity) straight through
    uint           rowFlags;       // its material row's flags (kMaterialGlassShadow: a shadow ray passes it)
    float3         rayOrigin;      // where the ray that found it started, and how far it went: a medium's segment
    float          rayT;
    float3         geometricNormal;   // world, unit: the triangle's own, which a ray leaving it leaves by (leaveSurface)
};

/// A bit of Shaded::rowFlags no material row has: the vertex's lobes only
/// reflect (reflectsOnly), found once where the vertex is shaded.
static const uint kShadedReflectsOnly = 0x80000000u;

/// A shading state copied with its stack as far as that holds lobes (copyStack).
void copyShaded(inout Shaded to, __constref Shaded from) {
    copyStack(to.stack, from.stack);
    to.inputs = from.inputs;
    to.toEye = from.toEye;
    to.depth = from.depth;
    to.categoriesLo = from.categoriesLo;
    to.categoriesHi = from.categoriesHi;
    to.valid = from.valid;
    to.coverage = from.coverage;
    to.transparent = from.transparent;
    to.rowFlags = from.rowFlags;
    to.rayOrigin = from.rayOrigin;
    to.rayT = from.rayT;
    to.geometricNormal = from.geometricNormal;
}

/// Evaluates whatever material a surface wears. `pixel` is only the uv
/// footprint's: materialInputsAt takes it from the neighbouring pixels' rays,
/// which is right for the camera's hit and an approximation for a bounce's.
// Written where it is kept: a shading state returned by value is copied whole,
// and again where it is assigned. `emission` is what the surface gives off,
// and with `emissionOnly` that is all that is written: a light point is
// shaded for its emission alone, and `out` stays the vertex that chose it.
void shadeSurface(uint2 pixel, __constref Surface s, bool emissionOnly, bool eyes, inout Shaded out, out float3 emission) {
    // A bake takes no footprint from the camera it does not have.
    const MaterialInputs inputs = materialInputsAt(camera, toWorld, pixel.x, pixel.y, s, lookup.time, !kBake && eyes);
    const MaterialRecord m = materials[materialRowOf(s)];
    evaluateMaterial(m.function, inputs, m.blob);
    // A MeshLightAPI prim's own emission, and an emission group's level.
    emission = meshLightEmission(iesValues, meshLightWords, s.instance.flags, inputs.inside, gAtheneaResult.emission);
    if (emissionOnly) {
        return;
    }
    out.categoriesLo = s.instance.categoriesLo;
    out.categoriesHi = s.instance.categoriesHi;
    out.inputs.positionWorld = inputs.positionWorld;
    out.inputs.normalWorld = inputs.normalWorld;
    out.inputs.viewPosition = inputs.viewPosition;
    copyStack(out.stack, gAtheneaResult);
    out.stack.emission = emission;
    out.coverage = (m.flags & (kMaterialCutout | kMaterialTransparent)) != 0;
    out.transparent = (m.flags & kMaterialTransparent) != 0;
    // And whether its lobes only reflect (kShadedReflectsOnly), asked here
    // once a vertex and read where a ray leaves it.
    out.rowFlags = m.flags | (reflectsOnly(out) ? kShadedReflectsOnly : 0u);
    out.toEye = normalize(out.inputs.viewPosition - out.inputs.positionWorld);
    out.depth = s.depth;
    out.valid = true;
    out.rayOrigin = out.inputs.viewPosition;
    out.rayT = length(out.inputs.positionWorld - out.inputs.viewPosition);
    out.geometricNormal = normalize(applyRows(toWorld, s.geometricNormal, 0.0));
}

/// A surface a ray found, before its material is evaluated. Finding and
/// shading are apart so the kernel evaluates materials at one place only:
/// every call site of the material dispatch is a copy of every material once
/// the Metal compiler inlines it, and with the camera's hit, a lens sample's,
/// a bounce's and a medium bounce's each shading, a stage of fifteen
/// materials (the chess set) ran the compiler service out after four minutes
/// where one site builds the pipeline in six seconds.
struct Found {
    Surface s;
    bool    valid;
    float3  positionWorld;
    float3  eye;           // where the ray came from: the camera's position, or the bounce's
    float3  rayOrigin;     // where the ray that found it started, and how far it went: a medium's segment
    float   rayT;
    float   depth;
};

Found foundNothing() {
    Found f;
    f.valid = false;
    f.depth = 0.0;
    f.rayT = 0.0;
    return f;
}

/// The camera's hit, rebuilt from the visibility pair as the raster shading
/// does, so the two shade the same point.
Found foundAt(uint2 pixel, uint4 seen) {
    if (seen.x == 0) {
        return foundNothing();
    }
    Found f;
    f.s = surfaceAt(camera, pixel.x, pixel.y, seen);
    f.valid = true;
    f.positionWorld = applyRows(toWorld, f.s.viewPosition, 1.0);
    f.eye = applyRows(toWorld, float3(0.0), 1.0);
    f.rayOrigin = f.eye;
    f.rayT = length(f.positionWorld - f.eye);
    f.depth = f.s.depth;
    return f;
}

/// A surface away from the camera: the same reconstruction, but the eye is
/// wherever the ray came from.
/// A bounce's hit, rebuilt from where the ray met the triangle -- not from
/// the pixel. It used to re-intersect the *camera's* ray with the triangle
/// the bounce found: a point that is not on the bounce ray at all, with
/// barycentrics and a normal to match. The closed box read 5 pi times its
/// geometric series while that stood.
Found foundHit(PathHit hit, float3 from, float3 direction) {
    if (hit.seen.x == 0) {
        return foundNothing();
    }
    // The bounce's direction in view space, for which side of the surface it
    // arrives at: toWorld's rows are view-to-world, their transpose takes a
    // direction back -- the same rigid reading of those rows materialInputsAt
    // makes when it turns a normal to world with them.
    const float3 d = direction;
    const float3 viewDirection = float3(toWorld.row0.x * d.x + toWorld.row1.x * d.y + toWorld.row2.x * d.z,
                                        toWorld.row0.y * d.x + toWorld.row1.y * d.y + toWorld.row2.y * d.z,
)"
    R"(                                        toWorld.row0.z * d.x + toWorld.row1.z * d.y + toWorld.row2.z * d.z);
    const float3 weights = float3(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics.x,
                                  hit.barycentrics.y);
    Found f;
    f.s = surfaceFromWeights(hit.seen, weights, viewDirection);
    f.valid = true;
    f.positionWorld = applyRows(toWorld, f.s.viewPosition, 1.0);
    f.eye = from;
    f.rayOrigin = from;
    f.rayT = hit.t;
    f.depth = f.s.depth;
    return f;
}

/// WHETHER A SHADOW RAY GOES ON THROUGH A SURFACE IT MET. A cut-out's
/// opacity is coverage, and a shadow is coverage too: the ray passes where
/// the surface is not there, by the same lot the path's own rays draw. Asked
/// of the material's opacity alone (`evaluateOpacity`, compiled without the
/// BSDF), so the kernel keeps its one call of the whole material. A face
/// marked invisible passes whatever it wears; an opaque material, and one
/// no cut-out shares a module with, never does.
static uint gShadowDraws = 0;

/// Set by glassPasses when a shadow ray goes on through a face of a solid
/// glass (not a thin wall): next event estimation then knows the light it
/// reached came straight through a glass the material's rays bend in
/// (glassOnceOn).
static bool gShadowSolid = false;

bool shadowPassesThrough(PathHit hit, float3 from, float3 direction) {
    const Found f = foundHit(hit, from, direction);
    if (!f.valid) {
        return false;
    }
    if ((triangleSubsets[f.s.mesh.firstTriangle + f.s.triangle] & 0x80000000u) != 0) {
        return true;
    }
    const MaterialRecord m = materials[materialRowOf(f.s)];
    if ((m.flags & (kMaterialCutout | kMaterialTransparent)) == 0) {
        return false;
    }
    const MaterialInputs inputs = materialInputsAt(camera, toWorld, 0u, 0u, f.s, lookup.time, false);
    const float opacity = evaluateOpacity(m.function, inputs, m.blob);
    // A lot of its own: where the ray met the surface, and how many it has
    // asked before, folded through the full hash.
    uint key = pcgHash(asuint(f.positionWorld.x) + path.seed);
    key = pcgHash(key + asuint(f.positionWorld.y));
    key = pcgHash(key + asuint(f.positionWorld.z));
    key = pcgHash(key + path.accumulated + gShadowDraws++);
    return float(key >> 8) * (1.0 / 16777216.0) >= opacity;
}

/// WHAT A FACE OF GLASS LETS A SHADOW RAY THROUGH: nothing, unless its row
/// is glass whose transmission is a delta (kMaterialGlassShadow); then its
/// tint -- the transmission's weight times its colour -- times what the
/// dielectric does not reflect where the ray meets it: 1 - R for a face of
/// a solid, the ray meeting the far face as well and paying it again, and
/// 1 - 2R / (1 + R) for a thin wall, which is the whole glass in one face
/// (lobes.slang's dielectricF). Read from the row, not evaluated: the kernel
/// keeps its one call of the material (pathThrough says why).
///
/// Straight on: the bend at a solid's faces is not followed, which for a
/// lamp's lens moves the light it reaches by the lens's thickness; a thin
/// wall bends nothing, and there this is the material's own transmission.
float3 glassPasses(PathHit hit, float3 from, float3 direction) {
    const Found f = foundHit(hit, from, direction);
    if (!f.valid) {
        return float3(0.0);
    }
    const MaterialRecord m = materials[materialRowOf(f.s)];
    if ((m.flags & kMaterialGlassShadow) == 0u) {
        return float3(0.0);
    }
    const float index = transmissionIndex(m);
    const float cosine = abs(dot(normalize(applyRows(toWorld, f.s.geometricNormal, 0.0)), direction));
    const float R = index > 1.001 ? fresnelDielectric(max(cosine, 1.0e-3), index) : 0.0;
    const float reflected = (m.flags & kMaterialThinGlass) != 0u ? 2.0 * R / (1.0 + R) : R;
    if ((m.flags & kMaterialThinGlass) == 0u) {
        gShadowSolid = true;
    }
    return saturate(transmissionTint(m) * (1.0 - reflected));
}

/// Whether a path that left a vertex by a delta goes on reaching the lights
/// as next event estimation's shadow ray would from the vertex before it:
/// straight through a face of glass a shadow ray passes (glassPasses). The
/// material's rays that do are weighed against that shadow ray, so the two
/// strategies count the light through the glass once between them.
/// Through, not off it: `wi` leaves on the other side of the surface from
/// the eye -- a reflection inside a solid stays in the glass, and no straight
/// shadow ray follows it.
bool glassCarriesWeight(__constref Shaded sh, float3 wi) {
    if (path.glassShadows == 0 || !sh.valid || (sh.rowFlags & kMaterialGlassShadow) == 0u) {
        return false;
    }
    return dot(sh.inputs.normalWorld, wi) * dot(sh.inputs.normalWorld, sh.toEye) < 0.0;
}

/// HOW MUCH OF A DIRECTION GETS THROUGH, for a ray that only asks whether
/// the way is open (a transfer's cells, its direct half): one past every
/// surface whose material lets light through (`kMaterialTransmits`),
/// straight on and weighed by what each passes, and nothing at the first
/// that does not. What a surface passes is read from its row, not evaluated
/// (`pad`: the transmission's weight times its colour's luminance, and its
/// index, MaterialCompiler::transmission), less the Fresnel the dielectric
/// reflects at the angle the ray meets it. Evaluating the material here made
/// the bake kernel one material dispatch larger, and Metal's compiler gave up
/// on the Corvette's. Straight, not bent: the cells say whether light gets
/// here, and the lens's image is the frame's (splat_relight's lensExit).
/// Opaque glass in these rays put a pawn's gold ring in the dark under its
/// glass head, and a car's cabin under its windows.
/// Off its own surface by the millimetre, since a cell's origin is a
/// gaussian's footprint and not a traced hit; from face to face by
/// rayMargin, since those are the ray's own hits: stepping a millimetre past
/// each face stepped over a thin lens's far face, which then passed as one.
float pathThrough(float3 p, float3 n, float3 wi, uint mask) {
    const float scale = max(1.0, length(p));
    const float3 away = dot(n, wi) < 0.0 ? -n : n;
    float3 origin = p + (away + wi) * (path.leave * scale);
    float tMin = path.leave * scale;
    float through = 1.0;
    for (uint passes = 0; passes < 8u; ++passes) {
        const PathHit hit = traceNearestFrom(origin, wi, tMin, mask, false);
        if (hit.seen.x == 0) {
            return through;
        }
        const Found f = foundHit(hit, origin, wi);
        if (!f.valid) {
            return through;
        }
        const MaterialRecord m = materials[materialRowOf(f.s)];
        if ((m.flags & kMaterialTransmits) == 0u) {
            return 0.0;
        }
        const float tint = dot(transmissionTint(m), kPathLuminance);
        const float index = transmissionIndex(m);
        const float cosine = abs(dot(normalize(applyRows(toWorld, f.s.geometricNormal, 0.0)), wi));
        const float reflected = index > 1.001 ? fresnelDielectric(max(cosine, 1.0e-3), index) : 0.0;
        through *= saturate(tint * (1.0 - reflected));
        if (through < 1.0e-3) {
            return 0.0;
        }
        origin = origin + wi * hit.t;   // on the face met; the next ray starts past it by a hair
        tMin = rayMargin(length(origin));
    }
    return through;
}

/// Whether a point's own surface lets light through: a transmitting lobe
/// with any weight.
bool stackTransmits(__constref LobeStack stack) {
    for (uint k = 0; k < stack.count; ++k) {
        if (stack.lobes[k].scatter != kScatterReflect && any(stack.lobes[k].weight > float3(0.0))) {
            return true;
        }
    }
    return false;
}

/// What a transfer's cell ray gets through from a point: past glass for what
/// stands under it (`pathThrough`), and stopped by anything for the glass's
/// own points. A glass's frame reads its cells as closed by its own far face
/// -- the lens and the field answer there (splat_relight) -- and passing its
/// own body opened them all: the gate's glass ball under the lamp went from
/// 0.097 to 0.217.
///
/// Into its own glass, its far face is looked for by a hair first: the
/// millimetre the ray otherwise leaves by stepped over a lens 1.1 mm thick,
/// and the cells behind it read open through the lens's own body.
)"
R"(float cellThrough(float3 p, float3 n, float3 wi, uint mask, bool selfTransmits) {
    if (selfTransmits) {
        if (dot(n, wi) < 0.0) {
            const float scale = max(1.0, length(p));
            const float margin = rayMargin(scale);
            const PathHit far = traceNearestFrom(leaveSurface(p, n, wi, margin), wi, margin, mask, false);
            // Past its own face (a shading normal off the triangle's can leave
            // the origin a hair outside), within what the millimetre steps over.
            if (far.seen.x != 0 && far.t > 4.0 * margin && far.t < 3.0e-3 * scale) {
                return 0.0;   // its own far face
            }
        }
        return pathOccluded(p, n, wi, 3.0e38, kLightUnlinked, mask) ? 0.0 : 1.0;
    }
    return pathThrough(p, n, wi, mask);
}

/// What was found, its material evaluated: the kernel's one call of it.
void shadeFound(uint2 pixel, __constref Found f, bool emissionOnly, bool eyes, inout Shaded out, out float3 emission) {
    emission = float3(0.0);
    if (!emissionOnly) {
        out.valid = false;
        out.coverage = false;
        out.transparent = false;
        out.rowFlags = 0u;
        out.depth = 0.0;
        out.geometricNormal = float3(0.0, 0.0, 1.0);
    }
    if (!f.valid) {
        return;
    }
    shadeSurface(pixel, f.s, emissionOnly, eyes, out, emission);
    if (emissionOnly) {
        return;
    }
    out.toEye = normalize(f.eye - out.inputs.positionWorld);
    out.rayOrigin = f.rayOrigin;
    out.rayT = f.rayT;
}

/// The camera's hit found by a ray of the tracer's own, for a lens with a
/// diaphragm or a distorting one: neither passes through the pixel's centre,
/// so the visibility buffer's hit is not this sample's. The pixel's ray is
/// distorted radially in ndc, then a thin lens bends it: every ray through the
/// pixel meets the pixel's ray at the depth in focus, and leaves the lens from
/// a point drawn uniformly on its disk. Rigid rows take it to world.
/// The shutter slice a sample's rays answer to: every ray of one path is
/// traced at one time.
uint sampleMask(uint2 pixel, uint sample) {
    if (path.buckets <= 1) {
        return 0xFF;
    }
    const float t = random(pixel, sample, 0u, 17u);
    return 1u << min(uint(t * float(path.buckets)), path.buckets - 1);
}

/// View to world for a sample's rays: the frame's, or -- when the camera
/// moves under the shutter -- the camera's between its two samples, at the
/// centre of the shutter slice the sample's rays answer to (sampleMask draws
/// the same number), which is when the moving geometry it meets is drawn.
ViewToWorld cameraFor(uint2 pixel, uint sample) {
    if (path.cameraMoves == 0) {
        ViewToWorld frame;
        frame.row0 = toWorld.row0;
        frame.row1 = toWorld.row1;
        frame.row2 = toWorld.row2;
        return frame;
    }
    const float u = random(pixel, sample, 0u, 17u);
    const uint buckets = max(path.buckets, 1u);
    const uint b = min(uint(u * float(buckets)), buckets - 1);
    const float at = path.shutterOpen + (float(b) + 0.5) / float(buckets) * (path.shutterClose - path.shutterOpen);
    const float span = path.cameraTime1 - path.cameraTime0;
    const float t = abs(span) > 1.0e-12 ? (at - path.cameraTime0) / span : 0.0;
    ViewToWorld m;
    m.row0 = lerp(path.cameraStart0, path.cameraEnd0, t);
    m.row1 = lerp(path.cameraStart1, path.cameraEnd1, t);
    m.row2 = lerp(path.cameraStart2, path.cameraEnd2, t);
    return m;
}

Found foundLensSample(uint2 pixel, uint sample, uint mask) {
    float3 origin;
    float3 direction;
    viewRay(camera, float2(pixel) + 0.5, origin, direction);
    if (camera.orthographic == 0) {
        const float2 ndc = float2(direction.x * camera.focalX / (0.5 * float(camera.width)),
                                  direction.y * camera.focalY / (0.5 * float(camera.height)));
        const float r2 = dot(ndc, ndc);
        direction.xy *= 1.0 + path.distortionK1 * r2 + path.distortionK2 * r2 * r2;
        if (path.lensRadius > 0.0) {
            const float3 focus = direction * max(path.focusDistance, camera.nearZ);
            // Uniform on the lens disk, by area.
            const float2 u = random2(pixel, sample, 0u, 13u);
            const float r = sqrt(u.x) * path.lensRadius;
            const float phi = 2.0 * 3.14159265358979 * u.y;
            origin = float3(r * cos(phi), r * sin(phi), 0.0);
            direction = focus - origin;
        }
    }
    direction = normalize(direction);
    const ViewToWorld eye = cameraFor(pixel, sample);
    const float3 originWorld = float3(dot(eye.row0.xyz, origin) + eye.row0.w,
                                      dot(eye.row1.xyz, origin) + eye.row1.w,
                                      dot(eye.row2.xyz, origin) + eye.row2.w);
    const float3 directionWorld = normalize(float3(dot(eye.row0.xyz, direction),
                                                   dot(eye.row1.xyz, direction),
                                                   dot(eye.row2.xyz, direction)));
    const PathHit hit = traceNearestFrom(originWorld, directionWorld, camera.nearZ, mask, true);
    return foundHit(hit, originWorld, directionWorld);
}

/// One light, sampled and weighed: next event estimation, with the density of
/// the material's own sampling folded in by the power heuristic so the two
/// strategies do not double count.
/// A medium's random stream for one purpose of one bounce of one sample: a
/// key from all of them and a counter (medium.slang's mediumStreamOf).
uint2 mediumSeed(uint2 pixel, uint sample, uint bounce, uint dim) {
    return mediumStreamOf(pixel.y * camera.width + pixel.x, path.seed, path.accumulated + sample, bounce, dim);
}

/// The camera's ray through a pixel, in world space, lens and distortion
/// included when the tracer casts its own: for a sample that found no
/// surface, along which a volume may still lie.
void primaryRay(uint2 pixel, uint sample, out float3 originWorld, out float3 directionWorld) {
    float3 origin;
    float3 direction;
    viewRay(camera, float2(pixel) + 0.5, origin, direction);
    if (camera.orthographic == 0 && path.ownRays != 0) {
        const float2 ndc = float2(direction.x * camera.focalX / (0.5 * float(camera.width)),
                                  direction.y * camera.focalY / (0.5 * float(camera.height)));
        const float r2 = dot(ndc, ndc);
        direction.xy *= 1.0 + path.distortionK1 * r2 + path.distortionK2 * r2 * r2;
        if (path.lensRadius > 0.0) {
            const float3 focus = direction * max(path.focusDistance, camera.nearZ);
            const float2 u = random2(pixel, sample, 0u, 13u);
            const float r = sqrt(u.x) * path.lensRadius;
            const float phi = 2.0 * 3.14159265358979 * u.y;
            origin = float3(r * cos(phi), r * sin(phi), 0.0);
            direction = focus - origin;
        }
    }
    direction = normalize(direction);
    const ViewToWorld eye = cameraFor(pixel, sample);   // the frame's unless the camera moves
    originWorld = float3(dot(eye.row0.xyz, origin) + eye.row0.w, dot(eye.row1.xyz, origin) + eye.row1.w,
                         dot(eye.row2.xyz, origin) + eye.row2.w);
    directionWorld = normalize(float3(dot(eye.row0.xyz, direction), dot(eye.row1.xyz, direction),
                                      dot(eye.row2.xyz, direction)));
}

/// Light k's record for a sample: as the table holds it, or -- when the
/// light moves under the shutter -- placed between its two samples at the
/// centre of the shutter slice the sample's rays answer to, as the camera
/// and the moving geometry are.
LightRecord lightFor(uint k, uint2 pixel, uint sample) {
    LightRecord l = lights[k];
    if (lightMotionBase == 0) {
        return l;
    }
    const uint at = lightMotionBase + k * 26;
    const float t0 = iesValues[at + 24];
    const float t1 = iesValues[at + 25];
    if (!(t1 > t0)) {
        return l;
    }
    const float u = random(pixel, sample, 0u, 17u);
    const uint buckets = max(path.buckets, 1u);
    const uint b = min(uint(u * float(buckets)), buckets - 1);
    const float centre = path.shutterOpen + (float(b) + 0.5) / float(buckets) * (path.shutterClose - path.shutterOpen);
    const float f = (centre - t0) / (t1 - t0);
    const float4 s0 = float4(iesValues[at], iesValues[at + 1], iesValues[at + 2], iesValues[at + 3]);
    const float4 s1 = float4(iesValues[at + 4], iesValues[at + 5], iesValues[at + 6], iesValues[at + 7]);
    const float4 s2 = float4(iesValues[at + 8], iesValues[at + 9], iesValues[at + 10], iesValues[at + 11]);
    const float4 e0 = float4(iesValues[at + 12], iesValues[at + 13], iesValues[at + 14], iesValues[at + 15]);
    const float4 e1 = float4(iesValues[at + 16], iesValues[at + 17], iesValues[at + 18], iesValues[at + 19]);
    const float4 e2 = float4(iesValues[at + 20], iesValues[at + 21], iesValues[at + 22], iesValues[at + 23]);
    l.row0 = lerp(s0, e0, f);
    l.row1 = lerp(s1, e1, f);
    l.row2 = lerp(s2, e2, f);
    return l;
}

// ---- emitting triangles as a light -------------------------------------------

uint emissiveCount(uint word) {
    return asuint(emissiveWord(word));
}

/// WHETHER THE EMITTING TRIANGLES ARE CHOSEN THROUGH THE MESH LIGHTS' TREE
/// (athenea:meshLights, technique::MeshLights) rather than EmissiveTable's
/// flat distribution, which stays as the reference the tree is checked
/// against.
bool meshTree() {
    return kEmissive && meshTotalPower(iesValues, meshLightWords) > 0.0;
}

)"
R"(/// The emitting triangles' power, whichever of the two chooses them.
float emittedPower() {
    if (meshTree()) {
        return meshTotalPower(iesValues, meshLightWords);
    }
    return kEmissive && emissiveOn != 0 ? emissiveWord(2) : 0.0;
}

/// The words before the rows' luminances (EmissiveTable::kHeaderWords).
static const uint kEmissiveHeader = 9;

/// The most of next event estimation's choices the emitting triangles take
/// at a point, so the lights keep some wherever an emitter stands close.
static const float kEmissiveShareMost = 0.9;

/// The emitting triangles' share of next event estimation's choices at `p`:
/// what each side can give there, their power against the lights' over the
/// squared distance each stands at -- the emitters at their box's distance
/// from p (no nearer than the box's half diagonal), the lights at the scene's
/// reach, whose square a dome's and a sun's power carry (light_prefix).
/// Power alone gave a bulb's filament, 3.7 cm2 of a 40 m floor's stage under
/// a sun, one choice in six hundred: the floor under it read the filament
/// through the material's rays alone, a firefly a pixel. 0 where nothing
/// emits; by power alone where the frame has media. Every density that carries the share takes
/// it at the point that chose, so the weights still sum to one.
float emissiveShare(float3 p) {
    // Without MIS the material's rays gather emission at full weight, so
    // next event estimation leaves the emitting triangles to them.
    if (!kEmissive || path.mis == 0) {
        return 0.0;
    }
    const float emitted = emittedPower();
    if (!(emitted > 0.0)) {
        return 0.0;
    }
    const float lit = lightCount > 0 ? max(lights[lightCount - 1].cumulative, 0.0) : 0.0;
    if (!(lit > 0.0)) {
        return 1.0;
    }
    // The box and the reach are the flat table's words: where the tree's
    // triangles stand with no table bound, the share is by power, as it was.
    // And in a frame with media, where the branch that brought the box took
    // no emitter at all and main samples them from a collision: with the
    // box's arithmetic in it the volumes' kernel on Metal drew every medium
    // wrong, emitters or none (a glow of 1 read 0.88, and a frame differed
    // from itself), so there the share stays by power too.
    if (kVolumes || emissiveOn == 0) {
        return emitted / (emitted + lit);
    }
    const float3 toBox = p - float3(emissiveWord(4), emissiveWord(5), emissiveWord(6));
    const float radius = emissiveWord(7);
    const float reach = max(emissiveWord(8), 1.0e-6);
    const float closest2 = max(max(dot(toBox, toBox), radius * radius), 1.0e-12);
    const float fromEmitters = emitted / closest2;
    const float fromLights = lit / (reach * reach);
    return min(fromEmitters / (fromEmitters + fromLights), kEmissiveShareMost);
}

/// A surface's triangle in world space, as the record that drew it holds it.
void worldTriangle(__constref InstanceRecord r, __constref MeshRecord m, uint triangle, out float3 a, out float3 b, out float3 c) {
    const uint t = m.firstTriangle + triangle;
    const uint base = m.firstPoint + r.pointsOffset;
    a = rowsApply(r.world0, r.world1, r.world2, positions[base + indices[t * 3]].xyz, 1.0);
    b = rowsApply(r.world0, r.world1, r.world2, positions[base + indices[t * 3 + 1]].xyz, 1.0);
    c = rowsApply(r.world0, r.world1, r.world2, positions[base + indices[t * 3 + 2]].xyz, 1.0);
}

/// The density, per solid angle at `from`, that next event estimation gives
/// the direction that met surface s at `at` -- by the table's own weights
/// (area times the row's luminance), so the two strategies' weights sum to one.
float emissivePdfAt(__constref Surface s, float3 at, float3 from, float3 fromNormal) {
    const float share = emissiveShare(from);
    if (!(share > 0.0)) {
        return 0.0;
    }
    if (meshTree()) {
        // The tree's choice of the triangle's cluster at `from`, the cluster's
        // of the triangle, the point uniform over it.
        return share * meshLightPdfAt(iesValues, meshLightWords, s.instanceIndex, s.triangle, from, fromNormal, at);
    }
    const uint rows = emissiveCount(3);
    const uint row = materialRowOf(s);
    const float luminance = row < rows ? emissiveWord(kEmissiveHeader + row) : 0.0;
    if (!(luminance > 0.0)) {
        return 0.0;
    }
    float3 a, b, c;
    worldTriangle(s.instance, s.mesh, s.triangle, a, b, c);
    const float3 crossed = cross(b - a, c - a);
    const float twiceArea = length(crossed);
    const float3 offset = at - from;
    const float distance2 = dot(offset, offset);
    if (!(twiceArea > 0.0) || !(distance2 > 0.0)) {
        return 0.0;
    }
    const float cosine = abs(dot(crossed / twiceArea, offset / sqrt(distance2)));
    if (cosine <= 1.0e-6) {
        return 0.0;
    }
    return share * luminance * distance2 / (cosine * emissiveWord(2));
}

/// A point on an emitting triangle, for next event estimation from `from`:
/// the triangle chosen by its power, the point uniform over it. The surface
/// comes back unshaded -- its emission is the material's, evaluated where
/// every material is -- with the true density it was drawn with (`pdf`) and
/// the tabled one both strategies weigh by (`weighPdf`).
struct LightPoint {
    Found  found;
    float3 wi;
    float  distance;
    float  pdf;
    float  weighPdf;
    bool   valid;
};

LightPoint sampleEmissive(float3 from, float3 fromNormal, float u, float3 v3) {
    const float2 v = v3.xy;
    LightPoint lp;
    lp.valid = false;
    lp.pdf = 0.0;
    lp.weighPdf = 0.0;
    lp.distance = 0.0;
    lp.wi = float3(0.0, 0.0, 1.0);
    const float share = emissiveShare(from);
    if (!(share > 0.0)) {
        return lp;
    }
    // Which triangle: through the mesh lights' tree -- a cluster by its
    // importance at `from`, a triangle by its share of the cluster -- or by
    // the flat table's power. One tail after, so the kernel rebuilds a
    // surface in one place (a second copy of it put Metal's compiler past an
    // internal error).
    uint instance = 0u;
    uint triangle = 0u;
    float probability = 0.0;
    bool oneSided = false;
    if (meshTree()) {
        const LightChoice choice = chooseMeshCluster(iesValues, meshLightWords, from, fromNormal, u);
        if (!choice.valid) {
            return lp;
        }
        const MeshCluster cluster = meshCluster(iesValues, choice.index);
        const float total = cluster.count > 0u ? iesValues[meshTriangleAt(iesValues, cluster.first + cluster.count - 1u) + 3] : 0.0;
        if (!(total > 0.0)) {
            return lp;
        }
        const uint slot = meshPickTriangle(iesValues, cluster, clamp(v3.z, 0.0, 0.999999) * total);
        const uint at = meshTriangleAt(iesValues, slot);
        instance = asuint(iesValues[at + 11]);
        triangle = asuint(iesValues[at + 15]);
        probability = choice.probability * iesValues[at + 7] / total;
        oneSided = (cluster.flags & kLightTwoSided) == 0u;
    } else {
        const uint triangles = emissiveCount(0);
        const uint records = emissiveCount(1);
        const uint rows = emissiveCount(3);
        const float emitted = emissiveWord(2);
        if (triangles == 0) {
            return lp;
        }
        const uint cumulative = kEmissiveHeader + rows + records + 1;
        const float target = clamp(u, 0.0, 0.999999) * emitted;
        uint lo = 0;
        uint hi = triangles - 1;
        while (lo < hi) {
            const uint mid = (lo + hi) / 2;
            if (emissiveWord(cumulative + 1 + mid) <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint g = lo;
        probability = (emissiveWord(cumulative + 1 + g) - emissiveWord(cumulative + g)) / emitted;
        uint rlo = 0;
        uint rhi = records;
        while (rhi - rlo > 1) {
            const uint mid = (rlo + rhi) / 2;
            if (emissiveCount(kEmissiveHeader + rows + mid) <= g) {
                rlo = mid;
            } else {
                rhi = mid;
            }
        }
        instance = rlo;
        triangle = g - emissiveCount(kEmissiveHeader + rows + rlo);
    }
    if (!(probability > 0.0)) {
        return lp;
    }
    const InstanceRecord r = instances[instance];
    const MeshRecord m = meshes[r.mesh];
    float3 a, b, c;
    worldTriangle(r, m, triangle, a, b, c);
    const float root = sqrt(v.x);
    const float3 weights = float3(1.0 - root, v.y * root, root * (1.0 - v.y));
    const float3 at = a * weights.x + b * weights.y + c * weights.z;
    const float3 crossed = cross(b - a, c - a);
    const float twiceArea = length(crossed);
    const float3 offset = at - from;
    const float distance2 = dot(offset, offset);
    if (!(twiceArea > 0.0) || !(distance2 > 0.0)) {
        return lp;
    }
    lp.distance = sqrt(distance2);
    lp.wi = offset / lp.distance;
    const float facing = dot(crossed / twiceArea, -lp.wi);
    if (oneSided && facing <= 0.0) {
        return lp;   // the back of a one-sided emitter
    }
    const float cosine = abs(facing);
    if (cosine <= 1.0e-6) {
        return lp;
    }
    lp.pdf = share * probability * distance2 / (cosine * 0.5 * twiceArea);
    // The surface there, rebuilt as a bounce's hit is: the direction it is
)"
R"(    // reached along, turned to view space for which side it shows.
    const float3 w = lp.wi;
    const float3 viewDirection = float3(toWorld.row0.x * w.x + toWorld.row1.x * w.y + toWorld.row2.x * w.z,
                                        toWorld.row0.y * w.x + toWorld.row1.y * w.y + toWorld.row2.y * w.z,
                                        toWorld.row0.z * w.x + toWorld.row1.z * w.y + toWorld.row2.z * w.z);
    Found f;
    f.s = surfaceFromWeights(uint4(instance + 1, triangle, 0, 0), weights, viewDirection);
    f.valid = true;
    f.positionWorld = at;
    f.eye = from;
    f.rayOrigin = from;
    f.rayT = lp.distance;
    f.depth = f.s.depth;
    lp.found = f;
    lp.weighPdf = emissivePdfAt(f.s, at, from, fromNormal);
    lp.valid = lp.weighPdf > 0.0;
    return lp;
}

// ---- a light chosen by what the paths have seen of it --------------------------
//
// `lightReach` is what a light would lay at a point with nothing between; in
// a room most of a dome and a sun never arrive, and a choice by reach still
// spends its samples on them. Each shadow ray says whether its light got
// through: counted a cell of space, a side the surface faces and a light
// (`seenLearn`, two words: asked, and through), the counts of the passes
// before this one (`seenShare`) weigh the reach. A light never asked for
// counts as half seen, one always stopped keeps a floor, and a tenth of the
// choice stays by power -- so every light keeps a chance wherever it can
// reach, and the estimate stays what it was, only quieter.

/// The share of a choice by what was seen that stays a choice by reach alone.
/// A cell's count is one number for all of it: where a cell that mostly sees
/// none of a light has a corner that does, that corner's samples are as
/// rare as this share and as heavy as one over it. A tenth drew 0.3 dB
/// better and left stray samples a hundred times their pixel; a quarter
/// bounds them at four times what reach alone gives.
static const float kSeenByReach = 0.25;

/// The least a light is taken to get through, however often it was stopped.
/// Raised to 0.2, with three tenths left to reach, the picture loses 3 dB
/// and its brightest stray samples weigh the same (docs/decisions.md, 4 Dec).
static const float kSeenFloor = 0.02;

/// Whether this kernel chooses by reach at all. Not the kernel with media:
/// it stands at what a thread's memory bears on Metal (docs/decisions.md, 18
/// Nov), and with these functions in it two runs of a frame through a fog
/// parted in thousands of floats. There the choice is by power, as it was.
/// Nor a frame of one light, where there is nothing to choose: a share of
/// one came out an ulp under it or not by what a cell had counted, and a
/// frame that must not change by a bit did (the shadow link's test).
bool reachOn() { return !kVolumes && path.chooseLights == 3u && lightCount > 1u && lightCount <= kReachLimit; }

bool seenOn() { return path.seenCells != 0u && reachOn(); }

/// The cell of the counts for a point p on a surface facing n.
uint seenCellOf(float3 p, float3 n) {
    const int3 q = int3(floor(p / max(path.seenCell, 1.0e-6)));
    const float3 a = abs(n);
    uint face = 6u;
    if (dot(n, n) > 0.0) {
        face = a.x >= a.y && a.x >= a.z ? (n.x < 0.0 ? 1u : 0u) : a.y >= a.z ? (n.y < 0.0 ? 3u : 2u) : (n.z < 0.0 ? 5u : 4u);
    }
    const uint h = (uint(q.x) * 73856093u) ^ (uint(q.y) * 19349663u) ^ (uint(q.z) * 83492791u) ^ (face * 2654435761u);
    return (h ^ (h >> 15u)) & (path.seenCells - 1u);
}

/// How much of light k got through at that cell, by the passes before.
float seenShare(uint cell, uint k) {
    const uint at = path.seenBase + (cell * kReachLimit + k) * 2u;
    const float asked = float(moments[at]);
    const float through = float(moments[at + 1u]);
    return max((through + 1.0) / (asked + 2.0), kSeenFloor);
}

/// A light asked for at a cell, and -- `through` 1 -- one that lit it:
/// counted for the passes to come. A light a surface turns its back on, one
/// outside its cone, one that is stopped: all are asked for and none gets
/// through, which is what the choice wants to know.
void seenLearn(uint cell, uint k, uint through) {
    const uint at = path.seenBase + (path.seenCells * kReachLimit + cell * kReachLimit + k) * 2u;
    InterlockedAdd(moments[at + through], 1u);
}

/// Light k's weight at p, n: its reach, by what was seen of it.
float seenWeight(uint cell, uint k, float3 p, float3 n) {
    return lightReach(lights[k], p, n) * seenShare(cell, k);
}

float seenProbability(uint k, float3 p, float3 n) {
    const uint cell = seenCellOf(p, n);
    float total = 0.0;
    float own = 0.0;
    for (uint i = 0; i < lightCount; ++i) {
        const float w = seenWeight(cell, i, p, n);
        total += w;
        if (i == k) {
            own = w;
        }
    }
    return total > 0.0 ? lerp(own / total, lightReachProbability(lights, lightCount, k, p, n), kSeenByReach)
                       : lightReachProbability(lights, lightCount, k, p, n);
}

LightChoice chooseLightSeen(float3 p, float3 n, float u) {
    LightChoice choice;
    choice.index = 0;
    choice.probability = 0.0;
    choice.valid = false;
    const float power = lightCount > 0 ? lights[lightCount - 1].cumulative : 0.0;
    if (!(power > 0.0)) {
        return choice;
    }
    const uint cell = seenCellOf(p, n);
    float total = 0.0;
    for (uint i = 0; i < lightCount; ++i) {
        total += seenWeight(cell, i, p, n);
    }
    const float pick = clamp(u, 0.0, 0.999999);
    float run = 0.0;
    for (uint k = 0; k < lightCount; ++k) {
        const float byReach = lightReachProbability(lights, lightCount, k, p, n);
        const float share = total > 0.0 ? lerp(seenWeight(cell, k, p, n) / total, byReach, kSeenByReach) : byReach;
        if (share > 0.0 && (pick < run + share || k + 1 == lightCount)) {
            choice.index = k;
            choice.probability = share;
            choice.valid = true;
            return choice;
        }
        run += share;
    }
    return choice;
}

/// Light k's probability of being chosen at p, n, as gatherLight chooses:
/// among the lights, times the lights' share against the emitting triangles.
float lightChoiceProbability(uint k, float3 p, float3 n) {
    const float lights_ = 1.0 - emissiveShare(p);
    if (path.chooseLights == 2) {
        return lights_ * lightPdfChoiceAny(iesValues, lightNodeBase, lightTreeNodes, lightUnboundedCount, lights, k, p, n);
    }
    if (seenOn()) {
        return lights_ * seenProbability(k, p, n);
    }
    if (reachOn()) {
        return lights_ * lightReachProbability(lights, lightCount, k, p, n);
    }
    const float power = lights[lightCount - 1].cumulative;
    if (!(power > 0.0)) {
        return 0.0;
    }
    const float before = k == 0 ? 0.0 : lights[k - 1].cumulative;
    return lights_ * max(lights[k].cumulative - before, 1.0e-9) / power;
}

/// Lights past this many are not met by the material's rays: each bounce
/// tests its direction against every light, and a frame of thousands would
/// pay that per vertex. Their next event estimates keep a weight of one.
static const uint kMisLightLimit = 64;

/// Whether light l is reached by both strategies and weighed between them.
/// Not for a light whose shadow ignores what a ray would stop at: one that
/// casts none, or one whose shadow links leave some occluders out -- the
/// material's ray is stopped by any surface, so the two strategies would
/// see different visibilities. Not through media: a volume between would
/// have to dim the material's ray as it dims the shadow ray.
bool misWeighs(__constref LightRecord l) {
    return path.mis != 0 && !kVolumes && lightCount <= kMisLightLimit && (l.flags & kLightShadow) != 0 &&
           l.shadowCategory == kLightUnlinked;
}

/// Whether a vertex with delta lobes counts every light but a dome its
/// delta directions meet whole, before its draw, and the drawn ray leaves
/// them out (`PathSettings::smoothLightHits`). Where the material's rays are
/// weighed against next event estimation only: not through media.
bool smoothHitsOn() {
    return !kVolumes && path.smoothHits != 0u && path.mis != 0 && lightCount <= kMisLightLimit;
}

/// LIGHT THROUGH A SOLID GLASS, COUNTED ONCE (`PathSettings::solidGlassOnce`).
/// Glass shadows let next event estimation reach a light straight through a
/// solid, tinted; the material's rays reach the same light bent, by another
/// way, and were weighed against a density next event estimation has for
/// the direction they left by -- which, the way being bent, is not the
/// light's: their weight came out one, and the light through a glass knight
/// was counted twice, once straight and once as the caustic its faces
/// focus, that second time by the rare ray that found an 8 cm lamp through
/// two refractions. Each path is now counted by one estimator (MuTracer's
/// partition, docs/technical/caustics.md): a light whose shadow ray passed
/// a solid's face is next event estimation's at a weight of one, and a light
/// the material's rays meet after leaving a vertex by a lobe that is not a
/// delta and then only through, in and off solid glass -- crossing it at
/// least once -- adds nothing. What the eye sees through a glass from the
/// camera is not touched; a thin wall, which bends nothing, keeps the weight
/// it had (glassCarriesWeight). Off with glass shadows, and in media.
bool glassOnceOn() {
    return !kVolumes && path.glassOnce != 0u && path.glassShadows != 0u;
}

/// Whether a vertex is solid glass whose faces a shadow ray passes.
bool solidGlassAt(__constref Shaded sh) {
    return sh.valid && (sh.rowFlags & kMaterialGlassShadow) != 0u && (sh.rowFlags & kMaterialThinGlass) == 0u;
}

/// `wi`, headed through a surface whose outside `n` faces, bent into a
/// medium of index `ior` (Snell's law; going in, it never reflects whole).
float3 refractInto(float3 wi, float3 n, float ior) {
    const float cosIn = -dot(n, wi);
    const float eta = 1.0 / ior;
    const float k = max(1.0 - eta * eta * (1.0 - cosIn * cosIn), 0.0);
    return normalize(eta * wi + (eta * cosIn - sqrt(k)) * n);
}

/// WHETHER `wi` GOES THROUGH A GLASS AT THIS VERTEX: the vertex's material
/// has a dielectric lobe, and the direction crosses the surface or the
/// surface was met from inside -- where the dielectric was told so
/// (`kFlagInside`) and a reflection stays in the glass. A back face of
/// anything else, a room seen from inside its walls, is a surface like any
/// other: the closed furnace is one, and counted its bounces free.
)"
R"(
/// WHETHER A SURFACE ONLY REFLECTS: no lobe of its stack passes light
/// through (a glass's that is not reflection alone, translucency, a hair's
/// fibre). Only of such a surface is the triangle's own side the side light
/// comes from and leaves to.
bool reflectsOnly(__constref Shaded sh) {
    for (uint k = 0; k < sh.stack.count; ++k) {
        const Lobe lobe = sh.stack.lobes[k];
        if (!any(lobe.weight > float3(0.0))) {
            continue;
        }
        if ((lobe.kind == kLobeDielectric && lobe.scatter != kScatterReflect) || lobe.kind == kLobeTranslucent ||
            lobe.kind == kLobeHair) {
            return false;
        }
    }
    return true;
}

/// A DIRECTION ON THE TRIANGLE'S OTHER SIDE from the eye, off a surface that
/// only reflects. A normal map tilts the shading normal off the triangle's,
/// and a lobe built about it reflects into directions under the triangle
/// itself; a ray left that way crossed the surface, and from inside a closed
/// mesh met its inner walls and the sky beyond: energy every bounce added
/// (a normal-mapped sphere at 2.8 where the raster and Cycles read 0.6).
/// Such a direction carries nothing, as Cycles' reflection check has it. A
/// bake's point is a gaussian's, with no triangle, and keeps its own rule.
///
/// `sided` is triangleSided's answer for the vertex. reflectsOnly's walk of
/// the lobes is made once, where the vertex is shaded (kShadedReflectsOnly):
/// inlined at each of these uses, with the medium's own code, it was more
/// than a Metal thread held, and the volumes' kernel drew a frame that
/// differed from itself (8 codes at p99, a tenth of the pixels).
bool underTriangle(__constref Shaded sh, bool sided, float3 wi) {
    return sided && dot(sh.geometricNormal, wi) * dot(sh.geometricNormal, sh.toEye) <= 0.0;
}

/// Whether the triangle's own side is the side light comes from and leaves
/// to: a surface with a triangle (not a bake's point) that only reflects.
bool triangleSided(__constref Shaded sh) {
    return !kBake && (sh.rowFlags & kShadedReflectsOnly) != 0u &&
           dot(sh.geometricNormal, sh.geometricNormal) > 0.25;
}

/// The normal a ray leaving the surface keeps clear of: the triangle's,
/// where only it says which side is outside; the shading normal for a bake's
/// point and for a surface light crosses.
float3 leavingNormal(__constref Shaded sh, bool sided) {
    return sided ? sh.geometricNormal : sh.inputs.normalWorld;
}

bool throughGlass(__constref Shaded sh, float3 wi) {
    const bool crosses = dot(sh.inputs.normalWorld, wi) < 0.0;
    for (uint k = 0; k < sh.stack.count; ++k) {
        const Lobe lobe = sh.stack.lobes[k];
        // A dielectric that only reflects (OpenPBR's specular over an
        // opaque base) is no glass: a reflection under a normal map's tilted
        // normal was taken for a crossing and left on the triangle's far
        // side, inside a closed mesh.
        if (lobe.kind == kLobeDielectric && lobe.scatter != kScatterReflect && any(lobe.weight > float3(0.0)) &&
            (crosses || (lobe.flags & kFlagInside) != 0)) {
            return true;
        }
    }
    return false;
}

/// WHETHER `wi` ENTERS A GLASS BY THE TRIANGLE ITSELF: the vertex's material
/// transmits through a dielectric, and the direction leaves the triangle on
/// the other side from the eye. The same question as throughGlass asked of
/// the geometric normal, not the shading one: a bake's point carries the
/// gaussian's normal, which on a lens need not face the eye, and a ray into
/// the lens it said did not cross left by the millimetre, past the far face
/// 1.1 mm in -- the tail lamps' lens gaussians baked one tint, B/R 0.146
/// where the frame reads 0.0149.
bool entersGlass(__constref Shaded sh, float3 wi) {
    if (dot(sh.geometricNormal, wi) * dot(sh.geometricNormal, sh.toEye) >= 0.0) {
        return false;
    }
    for (uint k = 0; k < sh.stack.count; ++k) {
        const Lobe lobe = sh.stack.lobes[k];
        if (lobe.kind == kLobeDielectric && lobe.scatter != kScatterReflect && any(lobe.weight > float3(0.0))) {
            return true;
        }
    }
    return false;
}

/// WHETHER A PATH GOES ON FROM A VERTEX ALONG `wi`: while bounces are left,
/// and through a glass while free crossings are (`kFreeCrossings`).
/// `charged` is the bounces spent, `crossed` the crossings that were not
/// charged.
bool pathGoesOn(uint charged, uint crossed, __constref Shaded sh, float3 wi) {
    if (!kTraces) {
        return false;
    }
    return charged < path.bounces || (crossed < kFreeCrossings && throughGlass(sh, wi));
}

/// The limits and the roulette are kept out of the kernel with media, which
/// stays the text `[repeat]` holds on Metal (docs/development.md §2): there
/// the total and the free crossings decide alone, as before.
static const bool kPathLimits = !kVolumes;

/// THE KINDS OF BOUNCE A PATH COUNTS, after Falcor's PathState
/// (Source/RenderPasses/PathTracer/PathState.slang, BSD-3, NVIDIA): a
/// direction that crosses the surface is a transmission whatever lobe drew
/// it; otherwise a diffuse lobe's is diffuse and every other lobe's --
/// glossy, specular, sheen, a fibre's -- glossy. A medium's scattering is a
/// volume bounce. `taken` holds the four counts in that order.
static const uint kBounceDiffuse = 0;
static const uint kBounceGlossy = 1;
static const uint kBounceTransmission = 2;
static const uint kBounceVolume = 3;
static const uint kBounceUnlimited = 0xFFFFFFFFu;

uint bounceLimit(uint kind) {
    switch (kind) {
    case kBounceDiffuse: return path.diffuseBounces;
    case kBounceGlossy: return path.glossyBounces;
    case kBounceTransmission: return path.transmissionBounces;
    default: return path.volumeBounces;
    }
}

/// Whether any kind has a limit of its own; without one, the total and the
/// free crossings decide alone and nothing below costs a thing.
bool kindsLimited() {
    return kPathLimits && (path.diffuseBounces & path.glossyBounces & path.transmissionBounces) != kBounceUnlimited;
}

uint bounceKindOf(__constref Lobe lobe, bool crosses) {
    if (crosses) {
        return kBounceTransmission;
    }
    const bool diffuse = lobe.kind == kLobeOrenNayar || lobe.kind == kLobeBurley || lobe.kind == kLobeTranslucent;
    return diffuse ? kBounceDiffuse : kBounceGlossy;
}

/// The lobes a path may still leave `sh` by along `wi`, bit k for lobe k.
uint lobesGoingOn(__constref Shaded sh, float3 wi, uint4 taken) {
    const bool crosses = dot(sh.inputs.normalWorld, wi) < 0.0;
    uint lobes = 0;
    for (uint k = 0; k < sh.stack.count; ++k) {
        const uint kind = bounceKindOf(sh.stack.lobes[k], crosses);
        if (taken[kind] < bounceLimit(kind)) {
            lobes |= 1u << k;
        }
    }
    return lobes;
}

/// THE MATERIAL'S DENSITY FOR `wi`, COUNTING ONLY WHAT GOES ON: zero where
/// the path is out of bounces that way, the density of the lobes still under
/// their kind's limit otherwise. It is the density with which the material's
/// strategy reaches a light along `wi`, so it is what next event estimation
/// is weighed against (and what misMaterial weighs the other side by). With
/// no limit of a kind this is stackPdf, and the weights are the power
/// heuristic as before.
float pdfGoingOn(__constref Shaded sh, float3 wi, uint charged, uint crossed, uint4 taken) {
    if (!pathGoesOn(charged, crossed, sh, wi)) {
        return 0.0;
    }
    if (!kindsLimited()) {
        return stackPdf(sh.stack, sh.toEye, wi);
    }
    const uint lobes = lobesGoingOn(sh, wi, taken);
    if (lobes == 0) {
        return 0.0;
    }
    return stackPdfMasked(sh.stack, sh.toEye, wi, lobes);
}

/// THE WEIGHT OF A LIGHT THE MATERIAL'S RAY MET, drawn with density `pdf`
/// of which `goingOn` was allowed to go on, against next event estimation's
/// `other`. With no limit of a kind, goingOn is pdf and this is the power
/// heuristic. With one, the lobes still going on stand in for the direct
/// light the others would have reached: the light next event estimation
/// leaves to the material is counted once, whole, as it is at a vertex that
/// is out of bounces altogether (where next event estimation keeps it all).
/// What the limits cut is what lies beyond that light, never the light.
float misMaterial(float pdf, float goingOn, float other) {
    if (!kPathLimits) {
        return pdf * pdf / (pdf * pdf + other * other);
    }
    const float denominator = goingOn * goingOn + other * other;
    return denominator > 0.0 ? pdf * goingOn / denominator : 0.0;
}

/// RUSSIAN ROULETTE, after pbrt-v4 (`rrBeta`, Apache-2.0) and Falcor's
/// PathTracer: past `rouletteDepth` bounces, a path whose throughput has
/// fallen below one survives with that probability -- its largest channel --
/// and is weighed up by its inverse. Unbiased: the mean of what survives,
/// weighed, is the mean of what would have gone on. A path at or above one
/// is never cut, so a furnace's white paths run their whole length.
bool rouletteSurvives(inout float3 throughput, uint bounce, uint2 pixel, uint sample) {
    if (!kPathLimits || path.rouletteDepth == 0 || bounce < path.rouletteDepth) {
        return true;
    }
    const float keep = max(max(throughput.x, throughput.y), throughput.z);
    if (keep >= 1.0) {
        return true;
    }
    if (!(keep > 0.0) || random(pixel, sample, bounce, 97u) >= keep) {
        return false;
    }
    throughput /= keep;
    return true;
}

float3 gatherLight(__constref Shaded sh, uint2 pixel, uint sample, uint bounce, uint crossed, uint4 taken, uint mask,
                   out uint group) {
    group = 0;
)"
    R"(    if (lightCount == 0) {
        // A stage without lights is lit as the raster lights it, when the
        // engine asks: the headlight, unit radiance from the eye, at the
        // first vertex alone. Paths go on and find nothing more, so both
        // techniques draw one image of an unlit stage rather than rt drawing
        // it black. Not otherwise: a scene lit by its emission alone is lit
        // by that.
        return bounce == 0 && path.headlight != 0 ? kPi * stackEval(sh.stack, sh.toEye, sh.toEye) : float3(0.0);
    }
    // The choice's first part is the emitting triangles' (the caller takes
    // those); what is left of the number chooses among the lights.
    const float share = emissiveShare(sh.inputs.positionWorld);
    const float pick = (random(pixel, sample, bounce, 11u) - share) / max(1.0 - share, 1.0e-9);
    const LightChoice choice = path.chooseLights == 2
                                   ? chooseLightAny(iesValues, lightNodeBase, lightTreeNodes, lightUnboundedCount,
                                                    sh.inputs.positionWorld, sh.inputs.normalWorld, saturate(pick))
                                   : seenOn()
                                         ? chooseLightSeen(sh.inputs.positionWorld, sh.inputs.normalWorld, saturate(pick))
                                   : reachOn()
                                         ? chooseLightReach(lights, lightCount, sh.inputs.positionWorld,
                                                            sh.inputs.normalWorld, saturate(pick))
                                         : chooseLight(lights, lightCount, saturate(pick));
    if (!choice.valid) {
        return float3(0.0);
    }
    const bool seen = seenOn();
    const uint seenAt = seen ? seenCellOf(sh.inputs.positionWorld, sh.inputs.normalWorld) : 0u;
    if (seen) {
        seenLearn(seenAt, choice.index, 0u);
    }
    const LightRecord light = lightFor(choice.index, pixel, sample);
    group = light.group;
    if (!lightLinked(light.lightCategory, sh.categoriesLo, sh.categoriesHi)) {
        return float3(0.0);
    }
    const LightSample ls =
        sampleLightImaged(light, sh.inputs.positionWorld, sh.inputs.normalWorld, random2(pixel, sample, bounce, 3u));
    if (!ls.valid) {
        return float3(0.0);
    }
    const float3 f = stackEval(sh.stack, sh.toEye, ls.wi);
    if (!any(f > float3(0.0))) {
        return float3(0.0);
    }
    const bool sided = triangleSided(sh);
    if (underTriangle(sh, sided, ls.wi)) {
        return float3(0.0);
    }
    // What stands between this point and the light, as the light's ShadowAPI
    // has its shadow: a mesh stops all of it, a cloud what it is dense enough
    // to, a glass what it does not let through (pathShadow), and the shadow
    // is then tinted by `shadow:color`, gone past `shadow:distance`, or --
    // `shadow:enable` off -- not there at all. What gets through is a colour
    // where glass is tinted, and the shadow's own tint goes as far, a
    // channel at a time: lerp(full shadow, none, through).
    float3 tint = float3(1.0);
    if ((light.flags & kLightShadow) != 0) {
        gShadowSolid = false;
        float3 through = pathShadow(sh.inputs.positionWorld, leavingNormal(sh, sided), ls.wi, ls.distance,
                                    light.shadowCategory, mask);
        if (kSplatShadows && any(through > float3(0.0))) {
            through *= splatVisibility(sh.inputs.positionWorld, leavingNormal(sh, sided), ls.wi, ls.distance);
        }
        tint = lerp(shadowTint(light, 0.0, ls.distance), float3(1.0), saturate(through));
        if (!any(tint > float3(0.0))) {
            return float3(0.0);
        }
    }
    // Through whatever medium lies between: a transmittance of one without,
    // and for a light that casts no shadows -- a volume is an occluder like
    // any other, and `shadow:enable` off means none dims it.
    float transmittance = 1.0;
    if (kVolumes && (light.flags & kLightShadow) != 0) {
        uint2 rng = mediumSeed(pixel, sample, bounce, 21u);
        transmittance = mediumTransmittanceAny(sh.inputs.positionWorld, ls.wi, path.leave * max(1.0, length(sh.inputs.positionWorld)),
                                               ls.distance, rng);
    }
    const float density = ls.pdf * choice.probability * (1.0 - share);
    // Weighed against the material's strategy by the power heuristic where
    // that strategy reaches this light too: at a vertex the path leaves by
    // sampling its material, whose ray gathers what it meets of the lights
    // (lightHit) with the complementary weight. A delta light, a light the
    // material's ray does not weigh (misWeighs), and the last vertex, which
    // samples no material, keep a weight of one. The weight was once taken
    // with no complement at all, and a white furnace under an imageless dome
    // -- the dome's density and the Lambert lobe's the same function -- read
    // 0.5453 of what it should; the complement is what makes it whole.
    // The material's density here is only what goes on from this vertex
    // (pdfGoingOn): out of bounces of the kind a lobe would take, its share
    // reaches no light and weighs nothing.
    float weight = 1.0;
    if (!ls.delta && misWeighs(light) && !(gShadowSolid && glassOnceOn())) {
        const float other = pdfGoingOn(sh, ls.wi, bounce - crossed, crossed, taken);
        if (other > 0.0) {
            weight = density * density / (density * density + other * other);
        }
    }
    // Lit: as much of it as got through, drawn as one number so that the
    // count is whole.
    if (seen && random(pixel, sample, bounce, 29u) < saturate(dot(tint, float3(0.2126, 0.7152, 0.0722)))) {
        seenLearn(seenAt, choice.index, 1u);
    }
    return f * ls.radiance * transmittance * tint * weight / density;
}

/// The same at a point inside a medium: the phase function for the lobes,
/// no surface to offset from, the lights chosen by power -- in what is left
/// of the choice after the emitting triangles' `share` (the caller takes
/// those, as at a surface). A linked light lights the medium only where the
/// volume is in its categories, as it lights a surface.
float3 gatherLightMedium(float3 p, float3 wo, float g, float share, uint2 categories, uint2 pixel, uint sample,
                         uint bounce, uint mask, out uint group) {
    group = 0;
    if (lightCount == 0) {
        return float3(0.0);
    }
    const float pick = (random(pixel, sample, bounce, 11u) - share) / max(1.0 - share, 1.0e-9);
    const LightChoice choice = chooseLight(lights, lightCount, saturate(pick));
    if (!choice.valid) {
        return float3(0.0);
    }
    const LightRecord light = lightFor(choice.index, pixel, sample);
    group = light.group;
    if (!lightLinked(light.lightCategory, categories.x, categories.y)) {
        return float3(0.0);
    }
    LightSample ls;
    if (light.kind == kLightDome && !domeHasImage(light)) {
        // A point in a medium faces no hemisphere: the dome's cosine
        // sampling about a normal would never draw the half behind it, and
        // flipping between the two halves weighs a sample near their
        // horizon by one over its cosine. Uniform over the sphere instead,
        // which for an isotropic phase weighs every sample the same.
        const float2 u = random2(pixel, sample, bounce, 3u);
        const float z = 1.0 - 2.0 * u.x;
        const float r = sqrt(max(0.0, 1.0 - z * z));
        const float phi = 2.0 * 3.14159265358979 * u.y;
        ls.wi = float3(r * cos(phi), r * sin(phi), z);
        ls.distance = 1.0e30;
        ls.pdf = 1.0 / (4.0 * 3.14159265358979);
        ls.radiance = lightEmission(light) * domeImage(light, ls.wi);
        ls.delta = false;
        ls.valid = true;
    } else {
        ls = sampleLightImaged(light, p, wo, random2(pixel, sample, bounce, 3u));
    }
    if (!ls.valid) {
        return float3(0.0);
    }
    const float f = hgPhase(dot(wo, ls.wi), g);
    if (f <= 0.0) {
        return float3(0.0);
    }
    // The shadow as the light's ShadowAPI has it, as gatherLight above.
    float3 tint = float3(1.0);
    if ((light.flags & kLightShadow) != 0) {
        float3 through = pathShadow(p, ls.wi, ls.wi, ls.distance, light.shadowCategory, mask);
        if (kSplatShadows && any(through > float3(0.0))) {
            through *= splatVisibility(p, ls.wi, ls.wi, ls.distance);
        }
        tint = lerp(shadowTint(light, 0.0, ls.distance), float3(1.0), saturate(through));
        if (!any(tint > float3(0.0))) {
            return float3(0.0);
        }
    }
    float transmittance = 1.0;
    if ((light.flags & kLightShadow) != 0) {
        uint2 rng = mediumSeed(pixel, sample, bounce, 25u);
        transmittance = mediumTransmittanceAny(p, ls.wi, 1.0e-4 * max(1.0, length(p)), ls.distance, rng);
    }
    return f * ls.radiance * transmittance * tint / (ls.pdf * choice.probability * (1.0 - share));
}

void tracePathsAt(uint2 group, uint index) {
    // A kept path's thread (kKept): its entry, and the pixel it is of.
    const bool keptThread = kKept && path.keptPhase != 0u;
    uint keptAt = 0u;
    uint2 tid;
    if (keptThread) {
        const uint slot = (group.y * path.keptAcross + group.x) * 256u + index;
        if (slot >= keptCount()) {
            return;
        }
        keptAt = keptEntryAt(slot);
        const uint pixel = moments[keptAt];
        tid = uint2(pixel % camera.width, pixel / camera.width);
    } else {
        tid = atheneaQuadPixel(group, index);
        if (tid.x >= camera.width || tid.y >= camera.height) {
            return;
        }
    }
    const uint at = tid.y * camera.width + tid.x;
    // A bake has no visibility buffer: its first hits are rays of its own,
    // and the texture bound in its place is not this size.
    const uint4 seen = kBake ? uint4(0, 0, 0, 0)
                             : visibility.Load(int3(int(tid.x), int(camera.height - 1 - tid.y), 0));
    const uint pixels = camera.width * camera.height;
    if (keptThread) {
        // its pixel's thread decided
    } else if (path.accumulated == 0) {
        moments[pixels + at] = 0;   // a frame of its own: no flag from the last one
    } else if (path.adaptive != 0 && moments[pixels + at] != 0) {
        return;   // converged: its mean stands
    }
    const uint samples = max(path.samples, 1u);
    // The camera's hit does not depend on the sample: rebuilt once, and its
    // material evaluated the first time a path reaches it, then kept, not
    // evaluated once a path. With a lens it does depend on the sample, and
    // each path casts its own.
    const bool ownRays = kTraces && path.ownRays != 0;
    Found firstFound = foundNothing();
    if (!keptThread) {
        firstFound = kBake      ? foundBaked(at, 0u, sampleMask(tid, 0u))
                     : ownRays  ? foundLensSample(tid, 0u, sampleMask(tid, 0u))
                                : foundAt(tid, seen);
        // HELD ALREADY (PathSettings::held): the first hit is where the
        // frame's owner has a surface. Its colour is the pixel's, and no path
        // is traced. Decided by the frame's first pass and kept (the flag at
        // 2): each pass moves the pixel's ray within it, and a pixel on an
        // edge that was held in one pass and traced in the next would be the
        // mean of a few paths over all the passes.
        if (!kBake && !ownRays && path.heldBase != 0u) {
            if (path.accumulated != 0) {
                if (moments[pixels + at] >= 2u) {
                    return;
                }
            } else if (firstFound.valid) {
                const float4 held = sum[path.heldBase + at];
                if (held.w > 0.0 && abs(held.w - firstFound.depth) <= path.heldTolerance * firstFound.depth) {
                    sum[at] = float4(0.0);
                    colour[at] = float4(held.rgb, 1.0);
                    depth[at] = firstFound.depth;
                    moments[at] = 0u;
                    if (kKept && path.keptCapacity != 0u) {
                        moments[keptHeadAt(at)] = 0u;
                    }
                    moments[pixels + at] = 2u;   // and, to adaptive sampling, a pixel that has stopped
                    return;
                }
            }
        }
    }
    Shaded first;
    first.valid = false;
    first.depth = 0.0;
)"
R"(    bool firstShaded = false;
    float3 total = float3(0.0);
    // A bake fits every harmonic in the one pass: the paths are the same for
    // all of them and only the weight differs, so tracing them once and
    // weighing them sixteen ways is sixteen times less work than tracing them
    // sixteen times. Measured before this, the pawn took 5m43 at degree 2.
    float3 coefficients[16];
    // With the bake split: the indirect half of the same sums, the direct
    // half being the whole less it.
    float3 indirectCoefficients[16];
    // A TX transfer's closed directions, projected as the field is (task TX):
    // one where the first ray met something, over the same samples and by
    // the same measure, so the field over it is the radiance the closed
    // directions show, not that radiance diluted by the open ones and by the
    // half that was never drawn (m2sTransferInto).
    float  closedCoefficients[16];
    // And what says how noisy each half is, and how much a path cost:
    // sums of each half's luminance and of its square, of their product,
    // and of the steps the paths took.
    float  lumDirect = 0.0;
    float  lumDirect2 = 0.0;
    float  lumIndirect = 0.0;
    float  lumIndirect2 = 0.0;
    float  lumCross = 0.0;
    float  pathCost = 0.0;
    const bool splitMode = kBake && path.bakeSplit != 0 && path.transfer == 0;
    // The brightest sample a bake point saw: what its fit may not exceed.
    float3 brightest = float3(0.0);
    // Which coefficient is on which side of the fit's matrix: bakeGram says
    // why only the block between the two is worked out at all.
    uint   evens[6];
    uint   odds[10];
    uint   ne = 0;
    uint   no = 0;
    // Transfer keeps a second, scalar set: the direct half of it depends on
    // geometry alone (visibility times the cosine) while the indirect half is
    // coloured by what the light bounced off, so one is a float and the other
    // an rgb.
    const bool transferMode = kBake && path.transfer != 0;
    // What the material is under the point, where the caller asked
    // (BakePoints::material): a sample of it at each path's first vertex.
    const bool materialMode = transferMode && path.bakeMaterial != 0;
    MaterialSums materialSums = materialSumsZero();
    float transferDirect[16];
    // WHICH WAYS OUT ARE OPEN, one bit a direction of an 8 x 8 octahedral
    // grid over the whole sphere: what a sun needs to know to cast a shadow,
    // which nine coefficients of a smooth visibility cannot say.
    uint shadowBits0 = 0u;
    uint shadowBits1 = 0u;
    // AND SIXTEEN TIMES FINER, where the caller asked (`path.transfer` 2):
    // 256 bits of a 16 x 16 octahedral grid over the whole sphere, the far
    // half of it as well, since a glass sends the eye through it and a sheet
    // is seen from both sides. What a reflection's lobe reads its occlusion
    // from, not only where a sun is shadowed.
    const bool cellsMode = transferMode && path.transfer >= 2u;
    const uint cellSide = path.transfer >= 3u ? 32u : 16u;
    // Four words a plane after the coverage, written as each is traced; a
    // point whose first sample never reaches its surface leaves them zero,
    // not whatever the last pass left there.
    const uint cellPlanes = cellSide * cellSide / 128u;
    if (cellsMode) {
        for (uint plane = 0; plane < cellPlanes; ++plane) {
            colour[(min(path.bakeCount, 16u) + 1u + plane) * (camera.width * camera.height) + at] = float4(0.0);
        }
    }
    if (kBake) {
        for (uint c = 0; c < 16; ++c) {
            coefficients[c] = float3(0.0);
            transferDirect[c] = 0.0;
            indirectCoefficients[c] = float3(0.0);
            closedCoefficients[c] = 0.0;
        }
        for (uint c = 0; c < min(path.bakeCount, 16u); ++c) {
            if ((bakeBand(c) & 1u) == 0u) {
                evens[ne++] = c;
            } else {
                odds[no++] = c;
            }
        }
    }
    float  alpha = 0.0;
    float  hitDepth = 0.0;
    float  squares = 0.0;   // sum of each sample's luminance squared
    uint group = 0;
    Groups groups = groupsZero();
    // The pixel's kept paths, newest first (entry + 1).
    uint keptHead = 0u;
    // A kept path's thread traces that one sample, from the hit it was kept at.
    const uint sampleFirst = keptThread ? (moments[keptAt + 1u] & 0xFFFFu) : 0u;
    const uint sampleEnd = keptThread ? sampleFirst + 1u : samples;
    for (uint sample = sampleFirst; sample < sampleEnd && (keptThread || firstFound.valid || ownRays || kVolumes); ++sample) {
        const uint mask = sampleMask(tid, sample);
        // The hit `found` was rebuilt from, where a ray of the path found it:
        // what an entry keeps of it.
        PathHit foundBy;
        foundBy.seen = uint4(0);
        foundBy.t = 0.0;
        foundBy.barycentrics = float2(0.0);
        float3 foundFrom = float3(0.0);
        float3 foundAlong = float3(0.0, 0.0, 1.0);
        bool   foundByRay = false;
        // A bake looks from a new direction every sample (foundBaked says
        // why); a frame's first hit is the same one for all of them unless a
        // lens moves it.
        Found found;
        if (keptThread) {
            foundBy.seen = uint4(moments[keptAt + 20u], moments[keptAt + 21u], 0u, 0u);
            foundBy.t = asfloat(moments[keptAt + 22u]);
            foundBy.barycentrics = float2(asfloat(moments[keptAt + 23u]), asfloat(moments[keptAt + 24u]));
            foundFrom = keptGet3(keptAt + 25u);
            foundAlong = keptGet3(keptAt + 28u);
            found = foundHit(foundBy, foundFrom, foundAlong);
        } else {
            found = kBake ? (sample == 0 ? firstFound : foundBaked(at, sample, mask))
                    : ownRays && sample > 0 ? foundLensSample(tid, sample, mask)
                                            : firstFound;
        }
        // The ray to the first vertex: from the surface it found, or the
        // pixel's ray to nothing -- along which a volume may still lie.
        float3 o;
        float3 d;
        float tHit;
        if (found.valid) {
            o = found.rayOrigin;
            d = normalize(found.positionWorld - found.rayOrigin);
            tHit = found.rayT;
        } else if (kVolumes) {
            primaryRay(tid, sample, o, d);
            tHit = 1.0e30;
        } else {
            continue;   // a lens ray that found nothing: transparent, and counted
        }
        uint2 rng = mediumSeed(tid, sample, 0u, 23u);
        float3 carried = float3(0.0);
        // WHAT IS DIRECT. Everything the path gathered before it left its
        // first vertex -- emission there, next event estimation from it, the
        // lights its own sample met -- and the emission that sample found on
        // a surface, which is the other half of the same multiple importance
        // sampling. Everything after is indirect.
        float3 directPart = float3(0.0);
        float3 throughput = float3(1.0);
        // A transfer's first direction and what it weighed (the field's).
        float3 firstDirection = float3(0.0, 0.0, 1.0);
        float  firstWeight = 1.0;
        // THE FAR HALF, where the material lets light through (task TX, step
        // 5): a TX transfer at a transmitting gaussian draws its first
        // direction over the whole sphere, so the field holds what stands
        // behind the glass -- a cabin, a reflector -- as well as in front. A
        // sample drawn behind feeds the field alone; the two transfer halves
        // keep their estimator, over the front, from the samples drawn there.
        bool   firstTransmits = false;
        bool   backSample = false;
        // The index a sample drawn behind enters by: one where the glass is a
        // thin wall, which does not bend what crosses it.
        float  firstIor = 1.0;
        float  firstMeasure = 2.0 * 3.14159265358979;
        // The first vertex's opacity is the pixel's, and its depth; a
        // medium's collision is opaque.
        float  opacity = 0.0;
        float  depthHere = 0.0;
        bool   vertexSeen = false;
        // The vertices, each either a surface the ray met or a collision in
        // a medium before it: each gathers its light through what the path
        // has kept, and sends the path on -- through a lobe or the phase.
        // Steps, not bounces: a step shades either a vertex of the path or a
        // point next event estimation chose on an emitting triangle, whose
        // emission is its material's -- evaluated at the same one call as
        // every surface's (Found says why there is one). A vertex that chose
        // such a point waits while it is shaded, then goes on. The trip count
        // is a uniform's, so the compiler cannot unroll the call into copies.
        uint bounce = 0;
        uint crossed = 0;  // bounces that went through a surface and were not charged
        uint passed = 0;   // surfaces this sample's lot saw through
        Shaded cur;
        cur.valid = false;
        bool   lightStep = false;     // the next step shades the light point, not the path
        uint   lightStepBounce = 0;   // and the bounce of the vertex that chose it
)"
R"(
        // Declared and not written: it is read only on a step a vertex
        // chose a point for. Zeroed here it is a struct more in the thread's
        // memory -- Slang no longer lends its storage to a temporary -- and
        // the kernel with media drew garbage (docs/decisions.md, 18 Nov,
        // "What a thread's memory bears").
        Found  lightPoint;
        float3 lightScale = float3(0.0);
        bool   mediumResume = false;   // the light point was a medium collision's, and the path goes on from it
        bool   mediumEnds = false;     // or ends there
        float  previousPdf = 0.0;     // the material's density for the direction that reached `found`
        float  previousGoingOn = 0.0; // and the part of it that was allowed to go on (pdfGoingOn)
        uint4  taken = uint4(0, 0, 0, 0);   // bounces by kind: diffuse, glossy, transmission, volume
        bool   previousBroad = false;  // and whether it was drawn from a broad lobe: what it meets may be read from the cache
        bool   previousWeighs = false;   // and whether emission met there is weighed against it
        // Where that direction was drawn: the last vertex that sampled its
        // material with a density, and its normal. A path that has gone on
        // from there straight through glass a shadow ray passes is still that
        // vertex's draw (glassCarriesWeight), and the light it meets is
        // weighed against next event estimation from there; `glassLayers`
        // counts the faces, as the shadow ray does.
        float3 previousFrom = float3(0.0);
        float3 previousNormal = float3(0.0, 0.0, 1.0);
        uint   previousLo = 0;        // and its categories, for a light's link
        uint   previousHi = 0;
        uint   glassLayers = 0;
        // Since the last vertex left by a lobe that is not a delta: only
        // delta vertices of solid glass (solidChain), at least one of them
        // crossed (solidCrossed). Both: the lights met are next event
        // estimation's (glassOnceOn). Never from the camera's first vertex.
        bool   solidChain = false;
        bool   solidCrossed = false;
        const uint steps = 2 * (path.bounces + kFreeCrossings) + 3;
        uint stepsTaken = 0;   // what the path cost, for a bake that shares its paths out
        // KEPT (kKept). `resumed`: this thread takes a kept path up at the
        // step it stopped at, past what its pixel's thread did of that step;
        // `keptSlot`: the entry this path is to be written into, once the
        // loop is left -- a buffer written inside it is what the Metal
        // compiler does not get through (kGroups).
        bool resumed = false;
        bool keptOut = false;
        uint keptSlot = 0u;
        uint keptStep = 0u;
        uint stepFirst = 0u;
        if (keptThread) {
            const uint w1 = moments[keptAt + 1u];
            const uint w2 = moments[keptAt + 2u];
            stepFirst = w1 >> 16u;
            bounce = w2 & 0xFFu;
            crossed = (w2 >> 8u) & 0xFFu;
            passed = (w2 >> 16u) & 0xFFu;
            glassLayers = (w2 >> 24u) & 0xFu;
            previousBroad = (w2 & 0x10000000u) != 0u;
            previousWeighs = (w2 & 0x20000000u) != 0u;
            solidChain = (w2 & 0x40000000u) != 0u;
            solidCrossed = (w2 & 0x80000000u) != 0u;
            throughput = keptGet3(keptAt + 4u);
            carried = keptGet3(keptAt + 7u);
            opacity = asfloat(moments[keptAt + 10u]);
            previousPdf = asfloat(moments[keptAt + 11u]);
            previousFrom = keptGet3(keptAt + 12u);
            previousNormal = keptGet3(keptAt + 15u);
            previousLo = moments[keptAt + 18u];
            previousHi = moments[keptAt + 19u];
            const uint kinds = moments[keptAt + 31u];
            taken = uint4(kinds & 0xFFu, (kinds >> 8u) & 0xFFu, (kinds >> 16u) & 0xFFu, kinds >> 24u);
            previousGoingOn = asfloat(moments[keptAt + 32u]);
            vertexSeen = true;
            foundByRay = true;
            resumed = true;
        }
        for (uint step = stepFirst; step < steps; ++step) {
            stepsTaken = step + 1;
            if (!lightStep && !resumed) {
                float tS;
                float3 albedo;
                float g;
                float3 glow;
                uint2 mediumCategories;
                const float tMin = bounce == 0 && found.valid && !ownRays ? camera.nearZ : 0.0;
                if (kVolumes && mediumScatterAny(o, d, tMin, tHit, rng, tS, albedo, g, glow, mediumCategories)) {
                    const float3 p = o + d * tS;
                    if (!vertexSeen) {
                        vertexSeen = true;
                        opacity = 1.0;
                        depthHere = found.valid ? found.depth : tS;
                    }
                    // A collision absorbs 1 - albedo of the path, and what is
                    // absorbed is where a glowing medium emits: sigma_a L_e
                    // over the sigma_t the collision was drawn with. An
                    // absorbing medium of optical depth tau then reads
                    // L_e (1 - exp(-tau)), as a glowing gas does.
                    carried += throughput * glow * (float3(1.0) - albedo);
                    throughput *= albedo;
                    // A scattering is a volume bounce, and stops at that kind's limit.
                    bool mediumGoesOn = bounce - crossed < path.bounces && kTraces &&
                                        (!kPathLimits || taken[kBounceVolume] < path.volumeBounces);
                    // THE EMITTING TRIANGLES FROM A MEDIUM, as from a surface:
                    // their share of the choice draws a point on one, the
                    // phase stands for the lobes, and the shadow ray is
                    // dimmed by the media it crosses as a light's is. The
                    // point is shaded on the next step (lightStep), and the
                    // path then goes on from here (mediumResume). Weighed
                    // against the phase's own draw, whose ray meets the same
                    // emitter: the phase's density is the other strategy's.
                    // A point in a medium has no normal: the tree's choice
                    // is then by distance and orientation alone.
                    const float share = emissiveShare(p);
                    const float pickEmitter = random(tid, sample, bounce, 11u);
                    bool towardEmitter = false;
                    if (share > 0.0 && pickEmitter < share) {
                        const LightPoint lp = sampleEmissive(p, float3(0.0), pickEmitter / share,
                                                             float3(random2(tid, sample, bounce, 3u),
                                                                    random(tid, sample, bounce, 23u)));
                        const float phase = lp.valid ? hgPhase(dot(-d, lp.wi), g) : 0.0;
                        const float shortOf = 10.0 * rayMargin(length(p));
                        if (phase > 0.0 && lp.distance > 2.0 * shortOf) {
                            float3 through = pathShadow(p, lp.wi, lp.wi, lp.distance - shortOf, kLightUnlinked, mask);
                            if (kSplatShadows && any(through > float3(0.0))) {
                                through *= splatVisibility(p, lp.wi, lp.wi, lp.distance);
                            }
                            if (any(through > float3(0.0))) {
                                uint2 lightRng = mediumSeed(tid, sample, bounce, 27u);
                                const float transmittance =
                                    mediumTransmittanceAny(p, lp.wi, 1.0e-4 * max(1.0, length(p)), lp.distance - shortOf, lightRng);
                                float weight = 1.0;
                                if (mediumGoesOn && path.mis != 0) {
                                    weight = lp.weighPdf * lp.weighPdf / (lp.weighPdf * lp.weighPdf + phase * phase);
                                }
                                lightScale = throughput * phase * through * transmittance * weight / lp.pdf;
                                lightPoint = lp.found;
                                lightStepBounce = bounce;
                                towardEmitter = any(lightScale > float3(0.0));
                                lightStep = towardEmitter;
                            }
                        }
                    } else {
                        const float3 direct = gatherLightMedium(p, -d, g, share, mediumCategories, tid, sample, bounce, mask, group);
                        carried += throughput * direct;
                        if (kLightGroups && path.groupsIndirect == 0u) {
                            if (path.groupsIndirect == 0u) addGroup(groups, group, throughput * direct * opacity);
                        }
                    }
                    // A dim path past the roulette's depth ends here as one
                    // out of bounces does: what next event estimation gathered
                    // above stands, weighed as it was, since what survives is
                    // weighed up by what the roulette cut.
                    if (mediumGoesOn && !rouletteSurvives(throughput, bounce, tid, sample)) {
                        mediumGoesOn = false;
                    }
                    if (!mediumGoesOn) {
                        if (towardEmitter) {
                            mediumResume = true;
                            mediumEnds = true;
                            continue;
                        }
                        break;
                    }
                    if (kPathLimits) {
                        taken[kBounceVolume] += 1;
                    }
                    const float3 wo = -d;
                    d = hgSample(wo, g, float2(mediumRandom(rng), mediumRandom(rng)));
                    o = p;
                    const PathHit hit = traceNearestFrom(o, d, 1.0e-4 * max(1.0, length(o)), mask, true);
                    found = foundHit(hit, o, d);
                    foundBy = hit;
                    foundFrom = o;
                    foundAlong = d;
                    foundByRay = true;
                    tHit = hit.seen.x == 0 ? 1.0e30 : hit.t;
                    // What the phase's ray meets of the emitters is weighed
                    // against the draw above, where that drew any.
                    previousWeighs = share > 0.0;
                    previousPdf = hgPhase(dot(wo, d), g);
                    previousGoingOn = previousPdf;
                    previousFrom = p;
                    previousNormal = float3(0.0);
                    if (bounce == 0) {
                        directPart = carried;
                    }
                    ++bounce;
                    mediumResume = towardEmitter;
                    continue;
                }
                if (!found.valid) {
                    // THE ESCAPE IS WHERE A TRANSFER PATH PAYS.
                    //
                    // A path that leaves and meets nothing has reached the
                    // environment, and what it carries is how much of that
                    // direction arrives here: the basis read there, weighed
                    // by the throughput. Leaving the surface it is the
                    // cosine alone (the direct half, a scalar); after a
                    // bounce it carries the colour of whatever it bounced
                    // off, which is the indirect half.
                    if (transferMode && bounce > 0) {
                        // A sample drawn behind a glass feeds the field alone.
                        for (uint c = 0; c < min(path.bakeCount, 16u) && !backSample; ++c) {
                            const float basis = shBasisValue(c, d);
                            if (bounce == 1) {
                                // With the cells the direct half is their
                                // quadrature (above), not these samples.
                                transferDirect[c] += cellsMode ? 0.0 : throughput.x * basis;
                            } else {
                                coefficients[c] += throughput * basis;
                            }
                        }
                        // THE REFLECTED FIELD (task TX): what arrived along
                        // the path's first direction after it met the scene,
                        // under a white sky of radiance one -- the throughput
                        // past the first vertex -- projected onto degree 3 of
                        // that direction, uniform over the hemisphere it was
                        // drawn from. In the split's sums, which a transfer
                        // does not keep.
                        if (cellsMode && bounce >= 2) {
                            const float3 arrived = throughput / max(firstWeight, 1.0e-6) * firstMeasure;
                            for (uint c = 0; c < 16u; ++c) {
                                indirectCoefficients[c] += arrived * shBasisValue(c, firstDirection);
                            }
                        }
                    }
                    break;   // the ray escaped
                }
                // The first ray met something: a closed direction.
                if (kBake && transferMode && cellsMode && bounce == 1) {
                    for (uint c = 0; c < 16u; ++c) {
                        closedCoefficients[c] += firstMeasure * shBasisValue(c, firstDirection);
)"
R"(                    }
                }
            }
            // WHAT THE BOUNCE MET IS KNOWN ALREADY (path.cachePlanes): the light
            // leaving the surfaces of the cell it landed in, kept from what
            // earlier frames found. The path takes it and ends -- no material,
            // no light, no further bounce. Only for a direction drawn from a
            // broad lobe, which gathers over a hemisphere and does not see a
            // cell's edge; a mirror's ray is shaded as ever.
            if (path.cachePlanes != 0u && !lightStep && bounce >= 1u && previousBroad && found.valid && !resumed) {
                const float3 at = (found.positionWorld - float3(path.cacheMinX, path.cacheMinY, path.cacheMinZ)) / path.cacheCell;
                if (all(at >= float3(0.0)) && all(at < float3(float(path.cacheSide)))) {
                    const uint3 c = uint3(at);
                    const uint cellsIn = path.cacheSide * path.cacheSide * path.cacheSide;
                    uint slot = path.cacheBase + (c.z * path.cacheSide + c.y) * path.cacheSide + c.x;
                    if (path.cacheFacings != 0u) {
                        // The side the ray met: the triangle's normal, turned
                        // to where the ray came from.
                        float3 facing = normalize(applyRows(toWorld, found.s.geometricNormal, 0.0));
                        if (dot(facing, found.eye - found.positionWorld) < 0.0) {
                            facing = -facing;
                        }
                        const float3 a = abs(facing);
                        const uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
                        slot += (axis * 2u + (facing[axis] < 0.0 ? 1u : 0u)) * cellsIn;
                    }
                    const float4 known = sum[slot];
                    if (known.a > 0.0) {
                        carried += throughput * known.rgb;
                        for (uint g = 1u; kLightGroups && path.cacheFacings == 0u && g < path.cachePlanes; ++g) {
                            const float3 of = sum[slot + g * cellsIn].rgb;
                            carried += throughput * of;
                            addGroup(groups, g, throughput * of * opacity);
                        }
                        break;
                    }
                }
            }
            // WHAT LANDED ON GLASS IS KEPT (kKept): past the path's first
            // vertex -- the camera's hit is shaded once a pixel, by threads
            // that are all on it -- and while there is room; without, the
            // path goes on here as it always did.
            if (kKept && !keptThread && path.keptCapacity != 0u && !lightStep && vertexSeen && foundByRay && found.valid &&
                (materials[materialRowOf(found.s)].flags & kMaterialTransmits) != 0u) {
                const uint slot = keptTake();
                if (slot < path.keptCapacity) {
                    keptSlot = slot;
                    keptStep = step;
                    keptOut = true;
                    break;
                }
            }
            resumed = false;
            // The one place materials are evaluated; the camera's hit once a pixel.
            const Found target = lightStep ? lightPoint : found;
            // A bake looks at its point from a new direction every sample, so
            // its first vertex is not the one hit a pixel shades once: cached,
            // every sample would answer with sample zero's eye and the
            // harmonics past the constant would come back as noise about zero.
            const bool cameraHit = !lightStep && bounce == 0 && passed == 0 && !ownRays && !kBake;
            // Into `cur`, where the path keeps its vertex: a state of its
            // own for the step was one more lobe stack in the thread's
            // memory, and a copy of it a step (docs/decisions.md, 18 Nov,
            // "What a thread's memory bears"). A light point leaves `cur` as
            // it is and gives its emission alone. A surface the sample's lot
            // sees through is written here as well: the next step shades
            // what is behind it before anything reads `cur`.
            float3 lit = float3(0.0);
            if (cameraHit && firstShaded) {
                copyShaded(cur, first);
            } else {
                shadeFound(tid, target, lightStep, cameraHit, cur, lit);
                if (cameraHit) {
                    copyShaded(first, cur);
                    firstShaded = true;
                }
            }
            if (lightStep) {
                // The light point's emission, back to the vertex that chose it,
                // and into its emission group's output where it is in one.
                carried += lightScale * lit;
                // Gathered as indirect only where a bounce came before the
                // vertex that chose it (groupsIndirect).
                if (kLightGroups && (path.groupsIndirect == 0u || lightStepBounce >= 1u)) {
                    addGroup(groups, meshGroupAov(iesValues, meshLightWords, meshInstanceGroup(target.s.instance.flags)),
                             lightScale * lit * opacity);
                }
                lightStep = false;
                // A collision in a medium chose that point: the path goes on
                // from where the collision sent it, or ends there.
                if (mediumResume) {
                    mediumResume = false;
                    if (mediumEnds) {
                        break;
                    }
                    if (bounce == 1) {
                        directPart = carried;
                    }
                    continue;
                }
            } else {
                // TRANSPARENT OPACITY (UsdPreviewSurface 2.6, opacityMode 0).
                //
                // The specification: the diffuse goes down in favour of what
                // is behind, the specular and the emission stay whole. A lot
                // that keeps the surface with probability p and weighs what
                // it shades by 1/p for the specular and opacity/p for the
                // diffuse -- with the ray that passes weighed (1 - opacity) /
                // (1 - p) -- has exactly that expectation, and p is held off
                // zero so a window at opacity 0 still reflects the sky, five
                // samples in a hundred at twenty times the weight.
                const float o = cur.stack.opacity;
                const float keep = cur.transparent ? max(o, 0.05) : o;
                if (kTraces && cur.coverage && o < 1.0 && passed < 64 &&
                    random(tid, sample, bounce, 29u + passed) >= keep) {
                    if (cur.transparent) {
                        // What goes straight through is what the surface
                        // neither covers nor reflects: the specular it keeps
                        // at full weight is light that does not also pass.
                        throughput *= (1.0 - o) / (1.0 - keep) *
                                      transparentPasses(cur.stack, cur.toEye);
                    }
                    // Coverage: for this sample the surface is not there.
                    // The ray goes on from the hit along its own direction,
                    // and that is neither a bounce nor a step: a belly is
                    // dozens of cards deep, most of each card clear. A feather's
                    // soft edge is the card behind it as often as the edge;
                    // escaping, the sample is transparent and the background
                    // is composited behind it, as a lens ray's that found
                    // nothing. Barely off the hit: a card lies on the body it
                    // covers, and a bounce's margin skipped the body.
                    const float3 o = target.positionWorld;
                    const float3 d = normalize(o - target.rayOrigin);
                    const PathHit hit = traceNearestFrom(o, d, 1.0e-5 * max(1.0e-2, length(o)), mask, true);
                    if (hit.seen.x == 0) {
                        // Nothing behind: the sample sees the sky through
                        // the surface. The background is drawn only where
                        // the visibility pass found nothing, so this pixel's
                        // sky is gathered here -- the lights the ray meets
                        // at infinity, as a bounce that escapes gathers
                        // them, at a weight of one since no lobe drew it.
                        // The sample's opacity first: a group's share is
                        // weighed by it as it is added, the colour at the end.
                        if (!vertexSeen) {
                            vertexSeen = true;
                            opacity = 1.0;
                            depthHere = target.depth;
                        }
                        if (lightCount <= kMisLightLimit) {
                            for (uint k = 0; k < lightCount; ++k) {
                                const LightRecord light = lightFor(k, tid, sample);
                                if (!lightLinked(light.lightCategory, cur.categoriesLo, cur.categoriesHi)) {
                                    continue;
                                }
                                const LightHit lh = lightHitImaged(light, o, d);
                                if (lh.valid && !(solidChain && solidCrossed && glassOnceOn() && misWeighs(light))) {
                                    // A bounce's ray that went on through is
                                    // still the draw of the vertex before
                                    // it, whose next event estimation reached
                                    // this light through the same surface
                                    // (shadowPassesThrough): weighed against
                                    // it, as a ray that escapes is below. The
                                    // camera's own ray keeps a weight of one.
                                    float weight = 1.0;
                                    if (previousWeighs && misWeighs(light)) {
                                        const float other = lightChoiceProbability(k, previousFrom, previousNormal) *
                                                            lightPdfImaged(light, previousFrom, previousNormal, d);
                                        weight = misMaterial(previousPdf, previousGoingOn, other);
                                    }
                                    const float3 reachedLight = throughput * lh.radiance * weight;
                                    carried += reachedLight;
                                    // Into the light's group, as the light a
                                    // material's ray meets is (below): this
                                    // was the one gathering of a light's
                                    // radiance that no group took.
                                    if (kLightGroups) {
                                        addGroup(groups, light.group, reachedLight * opacity);
                                    }
                                }
                            }
                        }
                        break;
                    }
                    found = foundHit(hit, o, d);
                    foundBy = hit;
                    foundFrom = o;
                    foundAlong = d;
                    foundByRay = true;
                    ++passed;
                    --step;
                    continue;
                }
                if (cur.transparent && o < 1.0) {
                    // Kept by the lot: the specular at 1/p, the diffuse at
                    // opacity/p, which with the lot's p is the whole specular
                    // and opacity of the diffuse.
                    for (uint k = 0; k < cur.stack.count; ++k) {
                        const uint kind = cur.stack.lobes[k].kind;
                        const bool diffuse = kind == kLobeOrenNayar || kind == kLobeBurley || kind == kLobeTranslucent;
                        cur.stack.lobes[k].weight *= (diffuse ? o : 1.0) / keep;
                    }
                    cur.stack.emission /= keep;
                }
                if (cellsMode && bounce == 0) {
                    // Before the body is kept: a glass's transmission is
                    // its dielectric, which the body drops as polish.
                    for (uint k = 0; k < cur.stack.count; ++k) {
                        const Lobe lobe = cur.stack.lobes[k];
                        const bool passes = lobe.scatter != kScatterReflect && any(lobe.weight > float3(0.0));
                        firstTransmits = firstTransmits || passes;
                        if (passes && lobe.kind == kLobeDielectric && (lobe.flags & kFlagThinWalled) == 0u &&
                            lobe.ior > 1.0) {
                            firstIor = lobe.ior;
                        }
                    }
                }
                if (kBake && bounce == 0 && materialMode) {
)"
R"(
                    // The whole material, before the body is kept: the
                    // conversion reads its coat and its metal back as well.
                    bakeMaterialAdd(materialSums, cur.stack, at);
                }
                if (kBake && bounce == 0) {
                    // The body of the material, never its polish (bakeBody
                    // says why). Baking the polish into harmonics was tried:
                    // a reflection off a surface of roughness 0.1 is far too
                    // sharp for sixteen coefficients, and the pawn came back
                    // silver -- 0.276 where the mesh reads 0.085. What the
                    // harmonics hold is how the body's own light changes with
                    // the direction; the reflection stays a lobe, which knows
                    // where the eye is.
                    // Seen from one place, the whole material: the polish
                    // is what that camera sees, and one direction holds it.
                    if (!bakeTowardFaces(at)) {
                        bakeBody(cur.stack, at);
                    }
                }
                if (!vertexSeen) {
                    vertexSeen = true;
                    // A covered sample is there whole; the pixel's alpha is
                    // the share of its samples that met something.
                    opacity = cur.coverage ? 1.0 : cur.stack.opacity;
                    depthHere = cur.depth;
                }
                // Emission met by the material's ray, weighed against next event
                // estimation where that could have chosen this point.
                float emissionWeight = 1.0;
                if (previousWeighs && any(cur.stack.emission > float3(0.0))) {
                    const float other = emissivePdfAt(found.s, found.positionWorld, previousFrom, previousNormal);
                    emissionWeight = misMaterial(previousPdf, previousGoingOn, other);
                }
                if (!transferMode) {
                    carried += throughput * cur.stack.emission * emissionWeight;
                    if (kLightGroups && (path.groupsIndirect == 0u || bounce >= 2u)) {
                        addGroup(groups,
                                 meshGroupAov(iesValues, meshLightWords, meshInstanceGroup(found.s.instance.flags)),
                                 throughput * cur.stack.emission * emissionWeight * opacity);
                    }
                    if (bounce == 1) {
                        directPart += throughput * cur.stack.emission * emissionWeight;
                    }
                }
                // A transfer measures what reaches a point, so nothing is
                // gathered along the way: no next event estimation, no
                // emission, no light of any kind. What it is after is the
                // path's own weight when it finally leaves.
                const float share = transferMode ? 0.0 : emissiveShare(cur.inputs.positionWorld);
                if (share > 0.0 && random(tid, sample, bounce, 11u) < share) {
                    // An emitting triangle: sampled here, shaded next step.
                    const LightPoint lp = sampleEmissive(cur.inputs.positionWorld, cur.inputs.normalWorld,
                                                         random(tid, sample, bounce, 11u) / share,
                                                         float3(random2(tid, sample, bounce, 3u),
                                                                random(tid, sample, bounce, 23u)));
                    if (lp.valid) {
                        const float3 f = stackEval(cur.stack, cur.toEye, lp.wi);
                        // The shadow ray stops short of the emitting triangle, or it
                        // meets the triangle itself and every sample is its own
                        // shadow: by ten rayMargins, now that it is aimed at a point
                        // on the line from here to the sampled one (shadowWalk). It
                        // stopped 3e-3 of the scale short when its end rode on its
                        // origin, and a lamp 5 mm behind its lens lit the ground
                        // through one face of two.
                        const float shortOf = 10.0 * rayMargin(length(cur.inputs.positionWorld));
                        // Through glass where the frame lets it (pathShadow): a
                        // lamp behind its lens lights what stands in front.
                        const float3 glassThrough =
                            any(f > float3(0.0)) && lp.distance > 2.0 * shortOf
                                ? pathShadow(cur.inputs.positionWorld, cur.inputs.normalWorld, lp.wi,
                                             lp.distance - shortOf, kLightUnlinked, mask)
                                : float3(0.0);
                        if (any(glassThrough > float3(0.0))) {
                            float weight = 1.0;
                            if (path.mis != 0) {
                                const float other = pdfGoingOn(cur, lp.wi, bounce - crossed, crossed, taken);
                                if (other > 0.0) {
                                    weight = lp.weighPdf * lp.weighPdf / (lp.weighPdf * lp.weighPdf + other * other);
                                }
                            }
                            const float throughSplats =
                                kSplatShadows ? splatVisibility(cur.inputs.positionWorld,
                                                                cur.inputs.normalWorld, lp.wi, lp.distance)
                                              : 1.0;
                            if (!(throughSplats > 0.0)) {
                                continue;
                            }
                            // And through the media between, as a light's
                            // shadow ray is (1 without).
                            float throughMedia = 1.0;
                            if (kVolumes) {
                                uint2 lightRng = mediumSeed(tid, sample, bounce, 27u);
                                throughMedia = mediumTransmittanceAny(cur.inputs.positionWorld, lp.wi,
                                                                      path.leave * max(1.0, length(cur.inputs.positionWorld)),
                                                                      lp.distance - shortOf, lightRng);
                            }
                            lightScale = throughput * f * glassThrough * weight * throughSplats * throughMedia / lp.pdf;
                            lightPoint = lp.found;
                            lightStep = true;
                            lightStepBounce = bounce;
                            continue;
                        }
                    }
                } else if (!transferMode) {
                    const float3 direct = gatherLight(cur, tid, sample, bounce, crossed, taken, mask, group);
                    carried += throughput * direct;
                    if (kLightGroups) {
                        if (path.groupsIndirect == 0u) addGroup(groups, group, throughput * direct * opacity);
                    }
                }
            }
            // The path goes on from `cur`: while bounces are left, or while
            // it may still go through a surface for free.
            if (!kTraces || (bounce - crossed >= path.bounces && crossed >= kFreeCrossings)) {
                break;
            }
            // THE FIRST STEP OF A TRANSFER PATH IS NOT THE MATERIAL'S.
            //
            // What is measured is how much of the environment reaches this
            // point, so the surface is taken as a white Lambert and the
            // direction is the sample's own -- the stratified set the bake
            // already draws, which covers the hemisphere evenly where random
            // directions leave one gaussian in the sun and its neighbour
            // beside it. Uniform over the hemisphere with density 1/2pi, and
            // what the estimator wants is cos/pi, so the weight is 2 cos.
            //
            // A SMOOTH VERTEX'S LIGHTS, COUNTED WHOLE (smoothHitsOn). Each
            // direction a delta lobe of `cur` can leave by -- a mirror, a
            // glass's reflection and its refraction, a thin wall's straight
            // way through -- is followed here as far as its first surface, and
            // every light but a dome it meets before that surface is added
            // at the weight the lobe gives that direction times the chance of
            // drawing it: what the drawn ray below adds of those lights on
            // average, which it then leaves out. Drawn, a lamp seen in a glass
            // was a reflection taken four times in a hundred at twenty-five
            // times its weight; whole, it is the reflection's own value every
            // path. The way a direction goes on is the drawn ray's, test for
            // test (the bounce limits, the triangle's side, where it leaves
            // from), so the two count the same paths; roulette is left out,
            // whose survivors are weighed to the same mean. A dome stays the
            // drawn ray's: any escape meets it, so counting it here would
            // trace every delta direction twice, and it is not what a glass
            // shows as a spark.
            if (!transferMode && smoothHitsOn()) {
                const bool sidedHere = triangleSided(cur);
                for (uint k = 0; k < cur.stack.count; ++k) {
                    const Lobe lobe = cur.stack.lobes[k];
                    if (lobe.kind != kLobeDielectric && lobe.kind != kLobeConductor && lobe.kind != kLobeSchlick) {
                        continue;
                    }
                    for (uint branch = 0; branch < 2u; ++branch) {
                        if (branch == 1u && lobe.kind == kLobeConductor) {
                            continue;
                        }
                        // Reflect at u.z = 0 and pass at its top: the lobe's
                        // own choice, made each way in turn.
                        const LobeSample ls = lobeSample(lobe, cur.toEye,
                                                         float3(0.5, 0.5, branch == 0u ? 0.0 : 0.99999994));
                        if (!ls.valid || !ls.delta || !(ls.pdf > 0.0)) {
                            continue;
                        }
                        const bool reflects = dot(lobe.normal, ls.wi) * dot(lobe.normal, cur.toEye) > 0.0;
                        if (reflects != (branch == 0u)) {
                            continue;   // the other branch's, which it was forced into
                        }
                        const float3 wd = ls.wi;
                        const float3 along = throughput * lobe.weight * ls.weight * ls.pdf;
                        if (!any(along > float3(0.0))) {
                            continue;
                        }
                        const bool throughHere = throughGlass(cur, wd);
                        if (!pathGoesOn(bounce - crossed, crossed, cur, wd)) {
                            continue;
                        }
                        const uint kindHere = bounceKindOf(lobe, dot(cur.inputs.normalWorld, wd) < 0.0);
                        if (kPathLimits && taken[kindHere] >= bounceLimit(kindHere)) {
                            continue;
                        }
                        if (!throughHere && underTriangle(cur, sidedHere, wd)) {
                            continue;
                        }
                        const float3 ph = cur.inputs.positionWorld;
                        const bool crossingHere = throughHere || entersGlass(cur, wd);
                        const float marginHere = crossingHere
                                                     ? rayMargin(max(length(ph), length(ph - cur.inputs.viewPosition)))
                                                     : path.leave * max(1.0, length(ph));
                        float3 oh;
                        if (crossingHere) {
                            oh = leaveSurface(ph, cur.geometricNormal, wd, marginHere);
                        } else {
                            const float3 clear = leavingNormal(cur, sidedHere);
                            oh = ph + ((dot(clear, wd) < 0.0 ? -clear : clear) + wd) * marginHere;
                        }
                        // Lights first, the ray only if one lies that way.
                        bool lit = false;
                        for (uint j = 0; j < lightCount && !lit; ++j) {
                            const LightRecord light = lightFor(j, tid, sample);
                            const LightHit lh = lightHitImaged(light, ph, wd);
                            lit = misWeighs(light) && light.kind != kLightDome && lh.valid;
                        }
                        if (!lit) {
                            continue;
                        }
                        const PathHit hitHere = traceNearestFrom(oh, wd, marginHere, mask, !crossingHere);
                        const bool escapedHere = hitHere.seen.x == 0;
                        const float reachedHere = hitHere.t + dot(oh - ph, wd);
                        const bool carriedHere = previousWeighs && glassLayers < kGlassLayers && glassCarriesWeight(cur, wd);
                        const bool ownedHere = glassOnceOn() && solidChain && solidGlassAt(cur) &&
                                               (solidCrossed || crossingHere);
                        for (uint j = 0; j < lightCount; ++j) {
                            const LightRecord light = lightFor(j, tid, sample);
                            if (!misWeighs(light) ||
                                !lightLinked(light.lightCategory, carriedHere ? previousLo : cur.categoriesLo,
                                             carriedHere ? previousHi : cur.categoriesHi)) {
                                continue;
                            }
                            if (light.kind == kLightDome || ownedHere) {
                                continue;
                            }
                            const LightHit lh = lightHitImaged(light, ph, wd);
                            const bool infiniteHere = lh.t >= 1.0e29;
                            if (!lh.valid || (!escapedHere && (infiniteHere || lh.t >= reachedHere))) {
                                continue;
                            }
                            float weight = 1.0;
                            if (carriedHere) {
                                const float other = lightChoiceProbability(j, previousFrom, previousNormal) *
                                                    lightPdfImaged(light, previousFrom, previousNormal, wd);
                                weight = misMaterial(previousPdf, previousGoingOn, other);
                            }
                            const float3 reachedLight = along * lh.radiance * weight;
                            carried += reachedLight;
                            if (kLightGroups) {
                                addGroup(groups, light.group, reachedLight * opacity);
                            }
                        }
                    }
                }
            }
            LobeSample ms;
            if (transferMode && bounce == 0 && sample == 0) {
                // Sixty-four rays, one a cell centre, each asking only whether
                // anything is in the way: no shading, no bounce, the first hit
                // ends it. A direction below the surface is closed without a
                // ray, since the body facing away from it receives nothing.
)";
const char* kBodyRest = R"(                const float3 np = cur.inputs.normalWorld;
                const float3 pp = cur.inputs.positionWorld;
                const bool selfTransmits = stackTransmits(cur.stack);
                // The cells over the footprint: cell c from origin c % 4
                // (bakeCellOrigin), the centre's normal where an origin
                // stands at the centre.
                float3 cellFrom[kCellOrigins];
                float3 cellNormal[kCellOrigins];
                for (uint k = 0; k < kCellOrigins; ++k) {
                    float3 p;
                    float3 n;
                    const bool moved = bakeCellOrigin(at, k, mask, pp, p, n);
                    cellFrom[k] = moved ? p : pp;
                    cellNormal[k] = moved ? n : np;
                }
                // 256 cells over the whole sphere: `pathOccluded` starts a ray
                // below the surface from its far side, so a direction behind
                // a solid meets the solid and one behind a sheet leaves.
                // Four words at a time, one plane, so nothing the size of the
                // grid is held in registers.
                for (uint plane = 0; cellsMode && plane < cellPlanes; ++plane) {
                    uint4 words = uint4(0u, 0u, 0u, 0u);
                    for (uint w = 0; w < 4u; ++w) {
                        uint word = 0u;
                        for (uint b = 0; b < 32u; ++b) {
                            const uint cell = (plane * 4u + w) * 32u + b;
                            const float2 uv = (float2(float(cell % cellSide), float(cell / cellSide)) + 0.5) /
                                              float(cellSide);
                            const float3 wd = octDecode(uv);
                            // Past what lets light through (pathThrough): the
                            // cell is open where at least half gets through.
                            const uint origin = (cell + cell / cellSide) % kCellOrigins;
                            const float through =
                                cellThrough(cellFrom[origin], cellNormal[origin], wd, mask, selfTransmits);
                            if (through > 0.0) {
                                if (through >= 0.5) {
                                    word |= 1u << b;
                                }
                                // THE DIRECT HALF BY QUADRATURE (proposal 032):
                                // the same rays, each worth its cell's solid
                                // angle -- the octahedral map's own, 4 / side^2
                                // over |p|^3 for the point p of the octahedron
                                // it decodes from -- times the cosine over pi.
                                // No grain: what the sampled direct half had
                                // is gone, and it is not summed below.
                                const float cosine = dot(np, wd);
                                if (cosine > 0.0) {
                                    const float l1 = abs(wd.x) + abs(wd.y) + abs(wd.z);
                                    const float solid = 4.0 / float(cellSide * cellSide) * l1 * l1 * l1;
                                    const float worth =
                                        through * cosine * solid / 3.14159265358979 * float(samples);
                                    for (uint c = 0; c < min(path.bakeCount, 16u); ++c) {
                                        transferDirect[c] += worth * shBasisValue(c, wd);
                                    }
                                }
                            }
                        }
                        words[w] = word;
                    }
                    colour[(min(path.bakeCount, 16u) + 1u + plane) * (camera.width * camera.height) + at] =
                        asfloat(words);
                }
                for (uint cell = 0; !cellsMode && cell < 64u; ++cell) {
                    const float2 uv = (float2(float(cell % 8u), float(cell / 8u)) + 0.5) / 8.0;
                    const float3 wd = octDecode(uv);
                    if (dot(np, wd) <= 0.0) {
                        continue;
                    }
                    const uint origin = (cell + cell / 8u) % kCellOrigins;
                    if (cellThrough(cellFrom[origin], cellNormal[origin], wd, mask, selfTransmits) >= 0.5) {
                        if (cell < 32u) {
                            shadowBits0 |= 1u << cell;
                        } else {
                            shadowBits1 |= 1u << (cell - 32u);
                        }
                    }
                }
            }
            if (transferMode && bounce == 0) {
                const float3 n = cur.inputs.normalWorld;
                const bool sphere = cellsMode && firstTransmits;
                const float3 wi = sphere ? bakeSphereDirection(at, sample) : bakeDirection(at, sample);
                const float cosine = dot(n, wi);
                backSample = sphere && cosine < 0.0;
                if (!(cosine > 0.0) && !backSample) {
                    break;
                }
                // Over the sphere the density is 1/4pi, so the front's
                // estimator is 4 cos where it was 2 cos; behind, the weight is
                // one and the path carries the radiance that arrives.
                const float weight = backSample ? 1.0 : (sphere ? 4.0 : 2.0) * cosine;
                ms.valid = true;
                // BEHIND, THE WAY IN BENDS. The field is read along the eye's
                // ray through the glass (splat_relight's `through`), and what
                // stands there for a solid is what that ray finds once the
                // near face has bent it by the index. Sent on unbent, a ray
                // met the far face of a ball as steeply as it entered, past
                // the critical angle for most of the ball, and was held
                // inside: the ball validated at half the path traced one
                // (0.265 against 0.541 under a white dome), with the sky
                // where a lens shows it upside down missing. Bent here, the
                // path the tracer continues is the one a camera ray takes.
                ms.wi = backSample && firstIor > 1.0 ? refractInto(wi, n, firstIor) : wi;
                ms.pdf = 1.0;
                ms.delta = false;
                ms.weight = float3(weight);
                firstDirection = wi;
                firstWeight = weight;
                firstMeasure = (sphere ? 4.0 : 2.0) * 3.14159265358979;
            } else {
                ms = stackSample(cur.stack, cur.toEye, float3(random2(tid, sample, bounce, 5u),
                                                              random(tid, sample, bounce, 7u)));
            }
            if (!ms.valid || ms.pdf <= 0.0) {
                break;
            }
            // Out of bounces, the path goes on only through a glass.
            const bool through = throughGlass(cur, ms.wi);
)"
    R"(            if (!pathGoesOn(bounce - crossed, crossed, cur, ms.wi)) {
                break;
            }
            // And only while the kind of bounce the lobe takes is under its
            // limit. A transfer's first step is a white Lambert's.
            const uint kind = transferMode && bounce == 0
                                  ? kBounceDiffuse
                                  : bounceKindOf(cur.stack.lobes[ms.lobe], dot(cur.inputs.normalWorld, ms.wi) < 0.0);
            if (kPathLimits && taken[kind] >= bounceLimit(kind)) {
                break;
            }
            // What of the material's density goes on this way, for the weight
            // a light or an emitter this ray meets is given: ms.pdf itself
            // unless a kind has a limit.
            const float goingOn = ms.delta || !kindsLimited() || (transferMode && bounce == 0)
                                      ? ms.pdf
                                      : pdfGoingOn(cur, ms.wi, bounce - crossed, crossed, taken);
            // A reflection under the triangle (underTriangle) goes nowhere.
            const bool sided = triangleSided(cur);
            if (!through && underTriangle(cur, sided, ms.wi)) {
                break;
            }
            // BELOW THE FLAT SURFACE IS THE RELIEF. A raised gaussian is
            // shaded as the relief faces, and a direction its tilt opens
            // under the flat mesh would meet that mesh from above, lit, a
            // hair away -- light the relief, which stands in the way there,
            // does not let through. Measured on a plane: facing 40 degrees
            // over, it baked 4% over the same plane really turned, and
            // within 1% with no bounce at all. So that direction is closed.
            if (kBake && bounce == 0 && bakeRaised(at) && dot(ms.wi, bakeSurfaceNormal(at)) < 0.0) {
                break;
            }
            // LobeSample.weight is already f |cos| / pdf (lobes.slang); dividing
            // by the pdf again turned rho into rho pi / cos, and the closed box
            // read 5 pi times its geometric series.
            throughput *= ms.weight;
            if (!any(throughput > float3(0.0))) {
                break;
            }
            if (!rouletteSurvives(throughput, bounce, tid, sample)) {
                break;
            }
            if (kPathLimits) {
                taken[kind] += 1;
            }
            const float3 p = cur.inputs.positionWorld;
            const float3 n = cur.inputs.normalWorld;
            // A RAY THAT CROSSES LEAVES BY A HAIR: off the triangle's own
            // plane, on the side it goes to, by rayMargin of what the position
            // was computed at (world, and the view space it was rebuilt in).
            // By the millimetre a ray into a lens 1.1 mm thick started past
            // its far face (leaveSurface). Every other ray leaves by the
            // millimetre still: a bake's point and a transfer's are a
            // gaussian's, not a hit's, and by a hair one transfer point of 32
            // read 60% off its bake.
            // A ray into a glass by the triangle itself (entersGlass) crosses
            // as well, whatever the shading normal says.
            const bool crossing = through || entersGlass(cur, ms.wi);
            const float scale = max(1.0, length(p));
            const float margin = crossing ? rayMargin(max(length(p), length(p - cur.inputs.viewPosition)))
                                          : path.leave * scale;
            if (crossing) {
                o = leaveSurface(p, cur.geometricNormal, ms.wi, margin);
            } else {
                // Clear of the triangle, where it says which side is out:
                // along a tilted shading normal the origin could start on
                // the far side of it.
                const float3 clear = leavingNormal(cur, sided);
                const float3 away = dot(clear, ms.wi) < 0.0 ? -clear : clear;
                o = p + (away + ms.wi) * margin;
            }
            d = ms.wi;
            // A RAY THAT WENT THROUGH SEES BACK FACES. Back faces are culled
            // for a ray that bounced off a surface, which is what a
            // single-sided mesh asks; a ray that crossed one -- into a glass
            // ball -- or that is already inside one meets the solid's far
            // face from behind, and with it culled the ray left the ball
            // without its second bend: a thick lens drawn as one interface,
            // the pawn's glass head showing the room barely turned.
            const PathHit hit = traceNearestFrom(o, d, margin, mask, !crossing);
            // STRAIGHT THROUGH GLASS A SHADOW RAY PASSES, the path is still
            // the draw of the vertex before (glassCarriesWeight): what it
            // meets of the lights is weighed against next event estimation
            // from there, which reached the same light through the same
            // glass. Past kGlassLayers faces the shadow ray stops, and the
            // weight is one again.
            const bool glassCarried = ms.delta && previousWeighs && glassLayers < kGlassLayers &&
                                 glassCarriesWeight(cur, ms.wi);
            // The material's strategy for the lights: what of each light this
            // direction meets before the surface it found (or, escaping, a
            // dome's or a distant light's), weighed against the density next
            // event estimation would have drawn it with.
            bool chainNext = solidChain;
            bool crossedNext = solidCrossed;
            if (!ms.delta) {
                chainNext = true;
                crossedNext = false;
            } else if (chainNext) {
                chainNext = solidGlassAt(cur);
                crossedNext = crossedNext || (chainNext && crossing);
            }
            const bool owned = ms.delta && chainNext && crossedNext && glassOnceOn();
            if (path.mis != 0 && !kVolumes && !transferMode && lightCount <= kMisLightLimit) {
                const bool escaped = hit.seen.x == 0;
                const float reached = hit.t + dot(o - p, d);
                for (uint k = 0; k < lightCount; ++k) {
                    const LightRecord light = lightFor(k, tid, sample);
                    if (!misWeighs(light) || !lightLinked(light.lightCategory, glassCarried ? previousLo : cur.categoriesLo,
                                                          glassCarried ? previousHi : cur.categoriesHi)) {
                        continue;
                    }
                    const LightHit lh = lightHitImaged(light, p, d);
                    // A dome or a distant light (t infinite) only where the ray
                    // escapes; a light at a distance, if nothing is before it.
                    // (Comparing an escape's infinity with the light's own once
                    // dropped every dome here: 1e30 is not less than 1e30.)
                    const bool infinite = lh.t >= 1.0e29;
                    if (!lh.valid || (infinite && !escaped) || (!infinite && !escaped && lh.t >= reached)) {
                        continue;
                    }
                    // Counted whole before the draw (smoothHitsOn), or next
                    // event estimation's through the solid (glassOnceOn).
                    if ((ms.delta && light.kind != kLightDome && smoothHitsOn()) || owned) {
                        continue;
                    }
                    float weight = 1.0;
                    if (!ms.delta) {
                        const float other = lightChoiceProbability(k, p, n) * lightPdfImaged(light, p, n, d);
                        weight = misMaterial(ms.pdf, goingOn, other);
                    } else if (glassCarried) {
                        const float other = lightChoiceProbability(k, previousFrom, previousNormal) *
                                            lightPdfImaged(light, previousFrom, previousNormal, d);
                        weight = misMaterial(previousPdf, previousGoingOn, other);
                    }
                    const float3 reachedLight = throughput * lh.radiance * weight;
                    carried += reachedLight;
                    if (kLightGroups) {
                        addGroup(groups, light.group, reachedLight * opacity);
                    }
                }
            }
            // Rebuilt from where the ray met the triangle, its eye where the
            // bounce left from; shaded when the next step comes to it.
            found = foundHit(hit, p, d);
            foundBy = hit;
            foundFrom = p;
            foundAlong = d;
            foundByRay = true;
            tHit = hit.seen.x == 0 ? 1.0e30 : hit.t;
            solidChain = chainNext;
            solidCrossed = crossedNext;
            if (glassCarried) {
                ++glassLayers;   // the draw, its density and where it was made stand
            } else {
                previousPdf = ms.pdf;
                previousGoingOn = goingOn;
                previousBroad = !ms.delta && ms.pdf < 1.0;
                previousWeighs = path.mis != 0 && !ms.delta;
                previousFrom = p;
                previousNormal = n;
                previousLo = cur.categoriesLo;
                previousHi = cur.categoriesHi;
                glassLayers = 0;
            }
            // A CROSSING IS NOT A BOUNCE. A solid glass ball is two crossings
)"
R"(            // deep before the ray is out again, and at the default of one
            // bounce it drew black once its far face stopped being culled:
            // the ray met the far face with no bounce left to leave by.
            // Crossings are free up to `kFreeCrossings`, as a renderer's
            // transmission depth is separate from its diffuse one.
            if (through && crossed < kFreeCrossings) {
                ++crossed;
            }
            if (bounce == 0) {
                directPart = carried;
            }
            ++bounce;
        }
        if (keptOut) {
            // Kept: what the rest of the path needs, and the pixel's list.
            // Its opacity and its depth are the first vertex's, known here;
            // its colour is added when it has gone on (pathResolve).
            const uint e = keptEntryAt(keptSlot);
            moments[e] = at;
            moments[e + 1u] = sample | (keptStep << 16u);
            moments[e + 2u] = (bounce & 0xFFu) | ((crossed & 0xFFu) << 8u) | ((passed & 0xFFu) << 16u) |
                              ((glassLayers & 0xFu) << 24u) | (previousBroad ? 0x10000000u : 0u) |
                              (previousWeighs ? 0x20000000u : 0u) | (solidChain ? 0x40000000u : 0u) |
                              (solidCrossed ? 0x80000000u : 0u);
            moments[e + 3u] = keptHead;
            keptPut3(e + 4u, throughput);
            keptPut3(e + 7u, carried);
            moments[e + 10u] = asuint(opacity);
            moments[e + 11u] = asuint(previousPdf);
            keptPut3(e + 12u, previousFrom);
            keptPut3(e + 15u, previousNormal);
            moments[e + 18u] = previousLo;
            moments[e + 19u] = previousHi;
            moments[e + 20u] = foundBy.seen.x;
            moments[e + 21u] = foundBy.seen.y;
            moments[e + 22u] = asuint(foundBy.t);
            moments[e + 23u] = asuint(foundBy.barycentrics.x);
            moments[e + 24u] = asuint(foundBy.barycentrics.y);
            keptPut3(e + 25u, foundFrom);
            keptPut3(e + 28u, foundAlong);
            moments[e + 31u] = min(taken.x, 255u) | (min(taken.y, 255u) << 8u) | (min(taken.z, 255u) << 16u) |
                               (min(taken.w, 255u) << 24u);
            moments[e + 32u] = asuint(previousGoingOn);
            keptHead = keptSlot + 1u;
            hitDepth = depthHere;
            alpha += opacity;
            continue;
        }
        if (keptThread) {
            // A kept path at its end: its colour, the square of its
            // luminance and what it added to the groups, left in its entry.
            const float3 c = carried * opacity;
            const float lum = dot(c, kPathLuminance);
            keptPut3(keptAt + 4u, c);
            moments[keptAt + 7u] = asuint(lum * lum);
            for (uint k = 0; kLightGroups && k < 8u; ++k) {
                keptPut3(keptAt + 8u + 3u * k, groupOf(groups, k));
            }
            return;
        }
        if (!vertexSeen) {
            continue;   // nothing along the ray at all: transparent, and counted
        }
        hitDepth = depthHere;
        alpha += opacity;
        // A bake fits harmonics: each sample is weighed by the basis where it
        // looked from, in linear light, which is the space a cloud is
        // blended in (frame.slang) and so what the renderer reads back.
        //
        // The samples of one point are estimates of the same radiance, so
        // their mean is the estimate. (Encoding each one first and averaging
        // the encodings, as when clouds were blended in sRGB, sank the mean
        // towards the dark samples: a point beside a wall was fitted a third
        // under the light on it.)
        const float3 sampleColour = carried;
        if (kBake) {
            // A path that never left its first vertex is all direct.
            const float3 sampleIndirect = bounce == 0 ? float3(0.0) : carried - directPart;
            for (uint c = 0; c < min(path.bakeCount, 16u); ++c) {
                const float basis = bakeBasisAt(at, sample, c);
                coefficients[c] += sampleColour * opacity * basis;
                if (splitMode) {
                    indirectCoefficients[c] += sampleIndirect * opacity * basis;
                }
            }
            brightest = max(brightest, sampleColour * opacity);
            if (splitMode) {
                const float ld = dot((sampleColour - sampleIndirect) * opacity, kPathLuminance);
                const float li = dot(sampleIndirect * opacity, kPathLuminance);
                lumDirect += ld;
                lumDirect2 += ld * ld;
                lumIndirect += li;
                lumIndirect2 += li * li;
                lumCross += ld * li;
                pathCost += float(stepsTaken);
            }
        }
        total += sampleColour * opacity;
        const float lum = dot(sampleColour * opacity, kPathLuminance);
        squares += lum * lum;
    }
    if (keptThread) {
        return;   // a kept path's thread writes its entry, never a pixel
    }
    // A mean of products, not a product of means: `total` already carries each
    // sample's colour times that sample's opacity, so the sum is the sum. The
    // two are the same while every sample is opaque -- which is every test
    // there is today -- and differ as soon as opacity varies per sample, and
    // the product form also broke the invariant that 256 paths in one pass
    // must equal 64 in each of four.
    // A frame wants the mean of its samples; a bake wants the coefficient,
    // which is the same sum over the basis against itself rather than over
    // the count. The constant term is shifted to where a cloud keeps its DC.
    float4 added = float4(total, alpha) / float(samples);
    if (transferMode) {
        // NO FIT HERE. The accumulation is the projection: each sample is a
        // direction drawn from a density the estimator knows, so the sum over
        // samples is the coefficient, and there is no matrix to solve and no
        // pivot to floor. The two halves travel in one plane a coefficient --
        // the indirect in its rgb, the direct in its alpha -- and the plane
        // after the last carries the coverage, which every other plane's
        // alpha carries in a bake.
        const float over = 1.0 / float(samples);
        const uint count = min(path.bakeCount, 16u);
        for (uint c = 0; c < count; ++c) {
            colour[c * pixels + at] = float4(coefficients[c] * over, transferDirect[c] * over);
        }
        colour[count * pixels + at] = float4(0.0, 0.0, 0.0, alpha / float(samples));
        // The bits, carried as the floats they are the bits of: the host
        // reads them back and never does arithmetic on them.
        // With the cells, the planes after the coverage were written as they
        // were traced, and the reflected field's sixteen follow them.
        if (!cellsMode) {
            colour[(count + 1) * pixels + at] = float4(asfloat(shadowBits0), asfloat(shadowBits1), 0.0, 0.0);
        } else {
            for (uint c = 0; c < 16u; ++c) {
                colour[(count + 1 + cellPlanes + c) * pixels + at] = float4(indirectCoefficients[c] * over,
                                                                             closedCoefficients[c] * over);
            }
        }
        // AND THE MATERIAL, six planes after everything else
        // (technique::kBakeMaterialPlanes).
        if (materialMode) {
            const uint after = count + (cellsMode ? 1u + cellPlanes + 16u : 2u);
            float4 p0;
            float4 p1;
            float4 p2;
            float4 p3;
            float4 p4;
            float4 p5;
            materialSumsPlanes(materialSums, p0, p1, p2, p3, p4, p5);
            colour[after * pixels + at] = p0;
            colour[(after + 1u) * pixels + at] = p1;
            colour[(after + 2u) * pixels + at] = p2;
            colour[(after + 3u) * pixels + at] = p3;
            colour[(after + 4u) * pixels + at] = p4;
            colour[(after + 5u) * pixels + at] = p5;
        }
        return;
    }
    if (splitMode) {
        // THE SUMS, UNFITTED (PathParams.bakeSplit): the direct half's
)"
    R"(        // planes, the indirect's, then the brightest sample with the opacity
        // summed, the luminance's moments, and the cost with the count.
        const uint count = min(path.bakeCount, 16u);
        for (uint c = 0; c < count; ++c) {
            colour[c * pixels + at] = float4(coefficients[c] - indirectCoefficients[c], 0.0);
            colour[(count + c) * pixels + at] = float4(indirectCoefficients[c], 0.0);
        }
        colour[(2 * count) * pixels + at] = float4(brightest, alpha);
        colour[(2 * count + 1) * pixels + at] = float4(lumDirect, lumDirect2, lumIndirect, lumIndirect2);
        colour[(2 * count + 2) * pixels + at] = float4(lumCross, pathCost, float(samples), 0.0);
        return;
    }
    if (kBake) {
        // Each coefficient into a plane of its own, and the first one shifted
        // to where a cloud keeps its DC: it stores the constant term the way
        // 3DGS trains it, `colour = 0.5 + kSH0 * dc`, while a projection gives
        // `colour = c0 * kSH0`.
        // The samples are a fit, not a projection: bakeFit says what that
        // changes and why the matrix it solves is small, and bakeGram why the
        // matrix costs no rays.
        float e[6][10];
        bakeGram(bakeNormalAt(at), e, evens, ne, odds, no);
        bakeFit(coefficients, e, evens, ne, odds, no, kBakeMeasure / float(samples));
        // Bounded and made whole: bakeEncode says why this is a second fit.
        bakeEncode(coefficients, min(path.bakeCount, 16u), bakeNormalAt(at), brightest);
        for (uint c = 0; c < min(path.bakeCount, 16u); ++c) {
            float3 value = coefficients[c];
            if (c == 0) {
                value -= float3(kShDcOffset);
            }
            colour[c * pixels + at] = float4(value, alpha / float(samples));
        }
        // The emission groups' light at the point, each its own mean over
        // these paths (BakeRequest::lightGroups): unfitted, as a colour.
        endGroups(at, pixels, groups, alpha, float(samples));
        return;
    }
    const float before = float(path.accumulated);
    const float4 kept = path.accumulated != 0 ? sum[at] : float4(0.0);
    const float4 now = kept + added * float(samples);
    sum[at] = now;
    const float total_samples = before + float(samples);
    colour[at] = total_samples > 0.0 ? now / total_samples : float4(0.0);
    // The depth a pass found, or -- a pass whose samples all passed through
    // (a medium's pixel often is one) -- the one the frame had. Written as
    // found, a pixel whose last pass met nothing read as uncovered however
    // many passes before it had: the composite took its depth for its
    // coverage, and a thin medium's frame stopped converging with its path
    // count -- which pixels showed depended on what the last pass drew.
    depth[at] = hitDepth > 0.0 || path.accumulated == 0 ? hitDepth : depth[at];
    endGroups(at, pixels, groups, alpha, total_samples);
    // The luminance's second moment. Whether the pixel stops is decided by
    // pathDecide, after the pass, where its neighbours' spread can be read
    // without a race.
    const float keptSquares = path.accumulated != 0 ? asfloat(moments[at]) : 0.0;
    moments[at] = asuint(keptSquares + squares);
    if (kKept && path.keptCapacity != 0u) {
        moments[keptHeadAt(at)] = keptHead;
    }
}

// The kept paths added to their pixels (kKept), one thread a pixel, after the
// dispatch that took them to their ends: the pixel's list, newest first, into
// the sums its own thread wrote, and the means made again. The first thread
// clears the count for the next pass.
[shader("compute")]
[numthreads(256, 1, 1)]
void pathResolve(uint3 tid: SV_DispatchThreadID) {
    const uint at = tid.x;
    const uint pixels = camera.width * camera.height;
    if (at >= pixels) {
        return;
    }
    if (at == 0u) {
        moments[keptCountAt()] = 0u;
    }
    uint next = moments[keptHeadAt(at)];
    if (next == 0u) {
        return;
    }
    moments[keptHeadAt(at)] = 0u;
    float3 colourSum = float3(0.0);
    float  squares = 0.0;
    Groups groups = groupsZero();
    for (uint k = 0; k < 4096u && next != 0u; ++k) {
        const uint e = keptEntryAt(next - 1u);
        colourSum += keptGet3(e + 4u);
        squares += asfloat(moments[e + 7u]);
        if (kLightGroups) {
            groupsAdd(groups, keptGet3(e + 8u), keptGet3(e + 11u), keptGet3(e + 14u), keptGet3(e + 17u),
                      keptGet3(e + 20u), keptGet3(e + 23u), keptGet3(e + 26u), keptGet3(e + 29u));
        }
        next = moments[e + 3u];
    }
    const float totalSamples = float(path.accumulated) + float(max(path.samples, 1u));
    const float4 now = sum[at] + float4(colourSum, 0.0);
    sum[at] = now;
    colour[at] = now / totalSamples;
    moments[at] = asuint(asfloat(moments[at]) + squares);
    resolveGroups(at, pixels, groups, totalSamples);
}

// The adaptive stop rule, one thread a pixel, after a pass. A pixel stops when
// the relative standard error of its mean has fallen below the target after
// minSamples paths -- with its variance taken as the larger of its own and
// the mean of its 3x3 neighbours'. A pixel's own sample variance cannot see
// an event that has not happened to it yet: under a rare bright bounce the
// first N paths may all miss it, and the spread they show is the direct
// light's alone, a hundred times too small. A neighbour that did see it
// stands in. Measured without this, at min 16: 526 of 4212 stopped pixels
// beyond three of their own sigma, worst 133 sigma, all of them below the
// reference.
RWStructuredBuffer<uint> progress;   // [covered, converged], by atomics; cleared by the host

float pixelVariance(uint at, out float mean, out float n) {
    n = max(sum[at].w, 1.0);
    mean = dot(sum[at].rgb, kPathLuminance) / n;
    const float second = asfloat(moments[at]) / n;
    return max(second - mean * mean, 0.0) / n;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void pathDecide(uint3 tid: SV_DispatchThreadID) {
    const uint at = tid.x;
    if (at >= camera.width * camera.height) {
        return;
    }
    const uint x = at % camera.width;
    const uint y = at / camera.width;
    const uint4 seen = visibility.Load(int3(int(x), int(camera.height - 1 - y), 0));
    const uint pixels = camera.width * camera.height;
    if (seen.x == 0) {
        if (moments[pixels + at] < 2u) {   // 2: held by the frame's owner (PathSettings::held), and stays so
            moments[pixels + at] = 1;   // nothing drawn converges at once, and is not counted
        }
        return;
    }
    InterlockedAdd(progress[0], 1u);
    if (moments[pixels + at] != 0) {
        InterlockedAdd(progress[1], 1u);
        return;
    }
    float mean;
    float n;
    const float own = pixelVariance(at, mean, n);
    if (n < float(path.minSamples)) {
        return;
    }
    float around = 0.0;
    uint count = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = int(x) + dx;
            const int ny = int(y) + dy;
            if (nx < 0 || ny < 0 || nx >= int(camera.width) || ny >= int(camera.height)) {
                continue;
            }
            const uint4 nseen = visibility.Load(int3(nx, int(camera.height) - 1 - ny, 0));
            if (nseen.x == 0) {
                continue;
            }
            float nmean;
            float nn;
            // The neighbour's per-sample spread, scaled to this pixel's count.
            around += pixelVariance(uint(ny) * camera.width + uint(nx), nmean, nn) * nn / n;
            ++count;
        }
    }
    const float variance = max(own, count > 0 ? around / float(count) : 0.0);
    const float relative = sqrt(variance) / max(mean, 1.0e-3);
    if (relative < path.errorTarget) {
        moments[pixels + at] = 1;
        InterlockedAdd(progress[1], 1u);
    }
}

)";

/// The pixel's own entry, where the device runs a compute kernel.
const char* kEntryCompute = R"(
[shader("compute")]
[numthreads(16, 16, 1)]
void tracePaths(uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
    tracePathsAt(group.xy, index);
}
)";

/// And where it runs a ray generation program instead. A dispatch of rays has
/// no thread groups, so the launch index is cut into the group and the index
/// within it -- the same 16 x 16 block, walked in the same quad order, since
/// the material's derivatives are read across the quad's lanes and those are
/// consecutive launch indices here.
const char* kEntryRays = R"(
[shader("raygeneration")]
void tracePathsGen() {
    const uint flat = DispatchRaysIndex().x;
    const uint groupsAcross = (camera.width + 15u) / 16u;
    const uint group = flat / 256u;
    tracePathsAt(uint2(group % groupsAcross, group / groupsAcross), flat % 256u);
}
)";

/// The denoiser's guides (kAux says why they are a kernel of their own): the
/// camera's hit as the paths find it -- the visibility pair, or with a lens
/// the first sample's own ray -- its material evaluated, and the lobes'
/// albedo toward the eye and the shading normal written; zeros where nothing
/// is hit. A transparent surface's diffuse counts at its opacity, as the
/// paths weigh it on average. Walked in quad order, as the paths are, for the
/// material's derivatives.
const char* kEntryGuides = R"(
[shader("compute")]
[numthreads(16, 16, 1)]
void pathGuides(uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
    const uint2 tid = atheneaQuadPixel(group.xy, index);
    if (tid.x >= camera.width || tid.y >= camera.height) {
        return;
    }
    const uint at = tid.y * camera.width + tid.x;
    const uint pixels = camera.width * camera.height;
    const uint4 seen = visibility.Load(int3(int(tid.x), int(camera.height - 1 - tid.y), 0));
    const bool ownRays = kTraces && path.ownRays != 0;
    const Found found = ownRays ? foundLensSample(tid, 0u, sampleMask(tid, 0u)) : foundAt(tid, seen);
    Shaded sh;
    float3 gives;
    shadeFound(tid, found, false, true, sh, gives);
    float4 albedo = float4(0.0);
    float4 normal = float4(0.0);
    if (sh.valid) {
        const float o = sh.stack.opacity;
        if (sh.transparent && o < 1.0) {
            for (uint k = 0; k < sh.stack.count; ++k) {
                const uint kind = sh.stack.lobes[k].kind;
                if (kind == kLobeOrenNayar || kind == kLobeBurley || kind == kLobeTranslucent) {
                    sh.stack.lobes[k].weight *= o;
                }
            }
        }
        albedo = float4(stackAlbedo(sh.stack, sh.toEye), 1.0);
        normal = float4(sh.inputs.normalWorld, 1.0);
    }
    aux[at] = albedo;
    aux[pixels + at] = normal;
    // WHAT THE SURFACE IS MADE OF, for whoever makes something of the frame
    // other than a picture (render::Discovery: a gaussian a pixel, of the
    // pixel's material): the metal's share, the roughness and how much goes
    // through; the material's row, whether it is a sheet, and its index.
    float4 made = float4(0.0);
    float4 row = float4(0.0);
    // AND WHAT STANDS BEHIND IT WHERE IT LETS THE EYE THROUGH: the first
    // surface that does not, along the pixel's own ray bent at each face as
    // a path's is, and what the faces crossed let through between them. The
    // pixel's colour is that surface's seen through this one; a gaussian made
    // of the pixel at this one's depth would carry a picture of the other.
    float4 behind = float4(0.0);
    float4 passed = float4(0.0);
    float4 tint = float4(0.0);   // what this surface itself lets through a crossing, before Fresnel
    float4 flat = float4(0.0);   // the triangle's own normal, world, facing the eye: where the surface is, whatever a normal map says
    if (sh.valid) {
        flat = float4(dot(sh.geometricNormal, sh.toEye) < 0.0 ? -sh.geometricNormal : sh.geometricNormal, 1.0);
        const MaterialRecord m = materials[materialRowOf(found.s)];
        const MaterialSample ms = materialSampleOf(sh.stack, false);
        const bool transmits = (m.flags & kMaterialTransmits) != 0u;
        const bool sheer = sh.transparent && sh.stack.opacity < 1.0;
        const float3 firstTint = transmits ? transmissionTint(m) : sheer ? float3(1.0 - sh.stack.opacity) : float3(0.0);
        const bool thin = (m.flags & kMaterialThinGlass) != 0u || !transmits;
        made = float4(ms.metallic, ms.roughnessSeen > 0.0 ? ms.roughness : 1.0, max(firstTint.x, max(firstTint.y, firstTint.z)), 1.0);
        // WHAT IS OPAQUE KEEPS ITS BASE COLOUR HERE, apart from the light the pixel saw leave it: what its
        // matt lobes return of the light that reaches them (a lobe's weight is its colour times its share),
        // or, of a metal, which has none, what the stack returns towards the eye -- what a mirror made of
        // the gaussian needs, and what a lamp added to a found scene is multiplied by.
        float3 matt = float3(0.0);
        for (uint k = 0; k < sh.stack.count; ++k) {
            const uint kind = sh.stack.lobes[k].kind;
            if (kind == kLobeOrenNayar || kind == kLobeBurley || kind == kLobeTranslucent) {
                matt += sh.stack.lobes[k].weight * lobeAlbedo(sh.stack.lobes[k], sh.toEye);
            }
        }
        const float3 base = any(matt > float3(0.0)) ? matt : albedo.rgb;
        tint = float4(!transmits && !sheer ? saturate(base) : firstTint, 1.0);
        row = float4(float(materialRowOf(found.s) + 1u), transmits && !thin ? 0.0 : 1.0, transmits ? transmissionIndex(m) : 1.0, 1.0);
        if (kTraces && (transmits || sheer)) {
            const uint mask = sampleMask(tid, 0u);
            float3 through = float3(1.0);
            // Along the way the eye looks at it: `toEye`, which every route to a first hit fills; a hit read
            // from the visibility buffer has no `eye` of its own, and a ray sent on from the world's origin
            // found what stands behind glass somewhere off to its side.
            float3 d = -sh.toEye;
            Found cur = found;
            for (uint face = 0; face < 8u; ++face) {
                const MaterialRecord mc = materials[materialRowOf(cur.s)];
                const bool lets = (mc.flags & kMaterialTransmits) != 0u;
                if (face > 0u && !lets) {
                    // Sheer rows past the first are taken as solid: what one
                    // lets through is its opacity's, which only shading it says.
                    behind = float4(cur.positionWorld, 1.0);
                    passed = float4(through, 1.0);
                    break;
                }
                float3 n = normalize(applyRows(toWorld, cur.s.geometricNormal, 0.0));
                const bool entering = dot(n, d) < 0.0;
                n = entering ? n : -n;
                float3 on = d;
                if (lets) {
                    const float index = transmissionIndex(mc);
                    const bool sheet = (mc.flags & kMaterialThinGlass) != 0u;
                    const float cosine = abs(dot(n, d));
                    const float R = index > 1.001 ? fresnelDielectric(max(cosine, 1.0e-3), index) : 0.0;
                    through *= transmissionTint(mc) * (1.0 - (sheet ? 2.0 * R / (1.0 + R) : R));
                    if (!sheet && index > 1.001) {
                        const float eta = entering ? 1.0 / index : index;
                        const float k = 1.0 - eta * eta * (1.0 - cosine * cosine);
                        if (k < 0.0) {
                            break;   // turned back whole inside the glass: nothing behind by this ray
                        }
                        on = normalize(eta * d + (eta * cosine - sqrt(k)) * n);
                    }
                } else {
                    through *= firstTint;
                }
                const float3 p = cur.positionWorld;
                const float margin = rayMargin(max(length(p), cur.depth));
                const float3 from = p - n * margin;
                const PathHit hit = traceNearestFrom(from, on, margin, mask, false);
                cur = foundHit(hit, from, on);
                d = on;
                if (!cur.valid) {
                    break;   // the sky, which is no surface to make anything of
                }
            }
        }
    }
    aux[2u * pixels + at] = made;
    aux[3u * pixels + at] = row;
    aux[4u * pixels + at] = behind;
    aux[5u * pixels + at] = passed;
    aux[6u * pixels + at] = tint;
    aux[7u * pixels + at] = flat;
}
)";

}   // namespace

Result<PathTracer> PathTracer::create(gpu::ShaderLibrary& library) {
    PathTracer tracer;
    tracer.library_ = &library;
    tracer.device_ = &library.device();
    return tracer;
}

Result<void> PathTracer::setPrograms(const MaterialPrograms& programs) {
    // NOTHING IS COMPILED HERE: what kernel a frame wants -- a bake's or a
    // frame's, through the compute BVH or the pipeline -- is known only when
    // it is traced, and `trace` builds that one. Compiled here, with the last
    // frame's variants, a CUDA device that has OptiX built the frame's OptiX
    // pipeline before every first bake and threw it away: minutes of a cold
    // run, and on a machine without OptiX's headers a bake that failed.
    if (programs.module() != module_) {
        kernel_.reset();
        rayKernel_.reset();
    }
    return ok();
}

Result<void> PathTracer::setPrograms(const MaterialPrograms& programs, bool groups, bool volumes, bool splats,
                                    bool aux) {
    // `bake_` is set by the caller before this, and it is a variant like the
    // rest: left out of this test, a frame that turned it on ran the kernel
    // compiled without it -- which has no rays to read and is the frame's own
    // size, so exactly one point of the bake came back (the camera's pixel).
    // The guides are a kernel apart: asking for them builds that one alone.
    aux_ = aux;
    if (programs.module() == module_ && groups == groups_ && volumes == volumes_ && splats == splats_ &&
        bake_ == bakeBuilt_ && bvhRays_ == bvhRaysBuilt_ &&
        (kernel_.has_value() || rayKernel_.has_value())) {
        return aux ? setGuides(programs) : ok();
    }
    bakeBuilt_ = bake_;
    bvhRaysBuilt_ = bvhRays_;
    splats_ = splats;
    // Where rays are not inline, the compute BVH when the frame brings one
    // (MaterialFrame::bvh): a compute kernel like the inline route's. Where
    // they are, only when asked (PathSettings::computeBvh).
    const bool bvhRays = bvhRays_;
    const bool traces = !bvhRays && device_->caps().rayQuery && device_->caps().accelerationStructure;
    const std::string name = programs.module() +
                             (traces ? "_path_traced" : bvhRays ? "_path_bvh" : "_path_direct") +
                             (groups ? "_groups" : "") + (volumes ? "_volumes" : "") +
                             (traces && splats ? "_splatshadows" : "") + (bake_ ? "_bake" : "");
    // Three ways to trace, and the module carries exactly one: inline rays in
    // a compute kernel, a ray tracing pipeline where there are no inline rays
    // (CUDA, through OptiX), or no rays at all -- direct light alone, which
    // the tracer says of itself.
    const bool pipeline =
        !traces && !bvhRays && device_->caps().rayTracing && device_->caps().accelerationStructure;
    // Splats shadow meshes only where the rays are inline: the pipeline route
    // would need the traversal again as an any hit program, and it carries two.
    const bool withSplats = traces && splats;
    // The keeping is in the kernel only where paths are kept (Metal, below):
    // compiled in and never taken it cost Vulkan a fifth of a frame with no
    // bounce and two fifths with three (docs/decisions.md, 18-19 Nov, the RTX 3070 laptop).
    const bool keepsHere = device_->backend() == gpu::Backend::Metal;
    const std::string source = "import " + programs.module() + ";\n" +
                               (volumes ? std::string("import athenea.volume.medium;\n") : std::string()) +
                               (withSplats ? std::string("import athenea.rt.rt_shadow_packed;\n") : std::string()) +
                               (bvhRays ? std::string("import athenea.technique.bvh_rays;\n") : std::string()) + kPrelude +
                               (groups ? kGroups : kNoGroups) + (volumes ? kVolumes : kNoVolumes) +
                               (traces ? kRays : bvhRays ? kRaysBvh : pipeline ? kRaysPipeline : kNoRays) +
                               (withSplats ? kSplats : kNoSplats) +
                               (bake_ ? kBake : kNoBake) + (traces && keepsHere ? kKept : kNoKept) + kBody +
                               kBodyRest +
                               (pipeline ? kEntryRays : kEntryCompute);
    // Paths are kept where the rays are inline, the kernel draws a frame and
    // has no medium (kKept): `pathResolve` adds them to their pixels. On
    // Metal, where it was measured; Vulkan would take the same kernel and has
    // not been run with it.
    const bool keeps = traces && !bake_ && !volumes && keepsHere;
    std::vector<std::string> entries{pipeline ? "tracePathsGen" : "tracePaths", "pathDecide"};
    if (keeps) {
        entries.emplace_back("pathResolve");
    }
    if (pipeline) {
        entries.insert(entries.end(), {"pathNearestMiss", "pathNearestHit", "pathShadowMiss", "pathShadowAnyHit"});
    }
    // The kernel with media is compiled with its locals defined, as every
    // kernel of a stage with media is (docs/decisions.md, "A stage with
    // media has every kernel compiled with its locals defined"): two loads
    // of a frame through a fog part otherwise, on Metal. `[repeat]` holds it.
    auto program = library_->loadSource(name, source, entries, {}, volumes);
    if (!program) return std::move(program).error();
    if (pipeline) {
        gpu::RayTracingDesc desc;
        desc.module = name;
        desc.rayGen = "tracePathsGen";
        desc.misses = {"pathNearestMiss", "pathShadowMiss"};
        desc.hitGroups = {{"nearest", "pathNearestHit", "", ""}, {"shadow", "", "pathShadowAnyHit", ""}};
        desc.maxRecursion = 1;
        desc.payloadBytes = 64;
        // OptiX compiles the pipeline from the PTX on the CPU, and the path
        // tracer's with a bake and every material is megabytes of it: the
        // first time on a machine took 750 s and 15 GB on Windows (QA21),
        // in silence, and it is cached after (27 s). Said before, timed after.
        log::info("path tracer: building its ray tracing pipeline ({}); the first time a set of materials is seen "
                  "this takes minutes, and it is cached after",
                  name);
        const auto started = std::chrono::steady_clock::now();
        auto rays = gpu::RayTracingKernel::create(*library_, desc);
        if (!rays) return std::move(rays).error();
        log::info("path tracer: pipeline built in {:.1f} s",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        rayKernel_.emplace(std::move(*rays));
        kernel_.reset();
    } else {
        auto kernel = gpu::ComputeKernel::create(*library_, name, "tracePaths");
        if (!kernel) return std::move(kernel).error();
        kernel_.emplace(std::move(*kernel));
        rayKernel_.reset();
    }
    auto progressKernel = gpu::ComputeKernel::create(*library_, name, "pathDecide");
    if (!progressKernel) return std::move(progressKernel).error();
    progressKernel_.emplace(std::move(*progressKernel));
    resolveKernel_.reset();
    if (keeps) {
        auto resolveKernel = gpu::ComputeKernel::create(*library_, name, "pathResolve");
        if (!resolveKernel) return std::move(resolveKernel).error();
        resolveKernel_.emplace(std::move(*resolveKernel));
    }
    module_ = programs.module();
    groups_ = groups;
    volumes_ = volumes;
    accumulated_ = 0;
    return aux ? setGuides(programs) : ok();
}

Result<void> PathTracer::setGuides(const MaterialPrograms& programs) {
    if (guidesKernel_.has_value() && guidesModule_ == programs.module()) {
        return ok();
    }
    // None of the frame's variants touch the camera's hit, so the guides
    // carry none of them. Where the device traces only in a pipeline its rays
    // are not a compute kernel's, and the guides go without: a lens's own
    // rays need inline ones.
    const bool traces = device_->caps().rayQuery && device_->caps().accelerationStructure;
    const std::string name = programs.module() + (traces ? "_path_guides_traced" : "_path_guides");
    const std::string source = "import " + programs.module() + ";\n" + kPrelude + kNoGroups + kNoVolumes +
                               (traces ? kRays : kNoRays) + kNoSplats + kAux + kNoBake + kNoKept + kBody + kBodyRest +
                               kEntryGuides;
    auto program = library_->loadSource(name, source, {"pathGuides"});
    if (!program) return std::move(program).error();
    auto kernel = gpu::ComputeKernel::create(*library_, name, "pathGuides");
    if (!kernel) return std::move(kernel).error();
    guidesKernel_.emplace(std::move(*kernel));
    guidesModule_ = programs.module();
    return ok();
}

Result<void> PathTracer::bake(gpu::CommandBatch& batch, const VisibilityTargets& targets,
                              const render::Projection& projection, const MaterialFrame& frame,
                              const PathSettings& settings, const BakePoints& points,
                              render::RenderTargets& out) {
    if (points.rays == nullptr || !points.rays->valid() || points.count == 0 || points.width == 0) {
        return Error(ErrorCode::InvalidArgument, "path tracer: nothing to bake");
    }
    return trace(batch, targets, projection, frame, settings, out, nullptr, &points);
}

Result<void> PathTracer::trace(gpu::CommandBatch& batch, const VisibilityTargets& targets,
                               const render::Projection& projection, const MaterialFrame& frame,
                               const PathSettings& settings, render::RenderTargets& out, PathAux* aux,
                               const BakePoints* bake) {
    if (!kernel_.has_value() && !rayKernel_.has_value() && frame.programs == nullptr) {
        return Error(ErrorCode::InvalidArgument, "path tracer: no materials set");
    }
    // A bake is dispatched over its points, not over the frame's pixels, and
    // every buffer below is that size.
    const uint32_t width = bake != nullptr ? bake->width : targets.width;
    const uint32_t height = bake != nullptr ? bake->height : targets.height;
    const bool groups = frame.groups.count > 0;
    const bool volumes = frame.volumes != nullptr && frame.volumeCount > 0 && frame.volumes->valid();
    // A cloud that shadows meshes is another kernel: compiled when one
    // arrives, and the kernel without it again when the frame has none.
    // The denoiser's guides are a kernel of their own (kAux), so they no
    // longer take a cloud's shadows away on Metal for want of a buffer.
    const bool wantAux = aux != nullptr;
    const bool splats = frame.splatShadows != nullptr && frame.splatShadows->valid();
    const bool wantBake = bake != nullptr;
    const bool wantBvh = frame.bvh != nullptr && (settings.computeBvh || !(device_->caps().rayQuery &&
                                                                          device_->caps().accelerationStructure));
    if ((groups != groups_ || volumes != volumes_ || splats != splats_ || wantAux != aux_ ||
         wantBake != bake_ || wantBvh != bvhRays_ || (!kernel_.has_value() && !rayKernel_.has_value())) &&
        frame.programs != nullptr) {
        bake_ = wantBake;
        bvhRays_ = wantBvh;
        ATHENEA_TRY(setPrograms(*frame.programs, groups, volumes, splats, wantAux));
    }
    if (wantAux && frame.programs != nullptr) {
        ATHENEA_TRY(setGuides(*frame.programs));
    }
    if (wantAux && (!guidesKernel_.has_value() || guidesModule_ != module_)) {
        return Error(ErrorCode::InvalidArgument, "path tracer: the denoiser's guides have no kernel for these materials");
    }
    const uint32_t groupCount = std::min(frame.groups.count, kMaxLightGroups);
    const uint64_t pixels = uint64_t{width} * height;
    // A bake writes one plane a coefficient into the same buffer.
    // A transfer writes two planes more than it has coefficients: the
    // coverage, since the others' alpha is the direct half, and then the
    // sixty-four bits of which ways out are open.
    // A bake kept as sums writes each harmonic twice, direct and indirect, and
    // three planes after them (BakePoints::split).
    const uint32_t bakeCoefficients = bake != nullptr ? std::clamp(bake->coefficients, 1u, 16u) : 1u;
    const uint64_t planesOut = bake == nullptr ? 1u
                               : bake->split && !bake->transfer ? 2u * bakeCoefficients + 3u
                                                                : bakeCoefficients + transferPlanes(*bake) +
                                                                      bakeMaterialPlanes(*bake);
    const bool resized = out.width != width || out.height != height || !out.colour.valid() ||
                         out.colour.bytes() < pixels * 16 * planesOut;
    if (resized) {
        gpu::BufferDesc colour;
        colour.bytes = pixels * 16 * planesOut;
        colour.elementBytes = 16;
        colour.label = "path.colour";
        auto madeColour = gpu::Buffer::create(*device_, colour);
        if (!madeColour) return std::move(madeColour).error();
        gpu::BufferDesc depth;
        depth.bytes = pixels * 4;
        depth.elementBytes = 4;
        depth.label = "path.depth";
        auto madeDepth = gpu::Buffer::create(*device_, depth);
        if (!madeDepth) return std::move(madeDepth).error();
        out.colour = std::move(*madeColour);
        out.depth = std::move(*madeDepth);
        out.width = width;
        out.height = height;
    }
    // The sum holds the colour's plane and, with light groups, their sums
    // and their means after it.
    const uint32_t planes = 1 + 2 * groupCount;
    // And, after them, the cells of what a bounce meets (PathSettings::sceneCache): this kernel is at the
    // number of buffers a Metal kernel binds, so they ride in this one.
    const bool cached = settings.sceneCache != nullptr && settings.sceneCache->valid() && settings.cacheSide > 0 &&
                        settings.cachePlanes > 0 && settings.cacheCell > 0.0F;
    const uint64_t cacheEntries =
        cached ? uint64_t{settings.cacheSide} * settings.cacheSide * settings.cacheSide * settings.cachePlanes : 0;
    // And after those, what the frame's owner holds a pixel (PathSettings::held), for the same reason.
    const bool heldAsked = bake == nullptr && settings.held != nullptr && settings.held->valid() &&
                           settings.heldTolerance > 0.0F && settings.held->bytes() >= uint64_t{width} * height * 16;
    const uint64_t heldEntries = heldAsked ? uint64_t{width} * height : 0;
    // THE PATHS KEPT (kKept): room for them after the moments' planes, where
    // this kernel keeps any.
    // A quarter of a pass's paths, and no more than half a gigabyte of
    // entries (the flat Sponza with a glass knight over a ninth of the frame
    // keeps an eighth); a path that finds no room goes on where it is. An
    // accumulation under way keeps the room it has: making more would start
    // its sums again.
    uint32_t keptCapacity = 0;
    if (settings.keepPaths && resolveKernel_.has_value() && kernel_.has_value() && bake == nullptr) {
        keptCapacity = static_cast<uint32_t>(
            std::min<uint64_t>(pixels * std::max(settings.samples, 1u) / 4, uint64_t{1} << 22));
        if (settings.accumulate && accumulated_ != 0 && width_ == width && height_ == height) {
            keptCapacity = std::min(keptCapacity, keptRoom_);
        }
    }
    // WHAT THE PATHS HAVE SEEN OF EACH LIGHT (light_seen.slang): a cell's
    // counts for each of kReachLimit lights, two words a light, the ones a
    // pass reads and then the ones it adds to, after all else the moments
    // hold. A cell's side is a sixty-fourth of the scene's reach: from a
    // twelfth to a third it draws the same (docs/decisions.md, 4 Dec).
    constexpr uint32_t kSeenCells = 1u << 18;
    constexpr uint32_t kSeenLights = 16;   // kReachLimit
    const bool lightTree = frame.chooseLights && frame.lightBvh && frame.lights != nullptr && frame.lights->hasBvh();
    float seenCell = 0.0F;
    if (frame.pathLightChoice >= 2 && !lightTree && !volumes && bake == nullptr && frame.lights != nullptr &&
        frame.lights->count() > 1 && frame.lights->count() <= kSeenLights && frame.lights->sceneRadius() > 0.0F) {
        seenCell = frame.lights->sceneRadius() / 64.0F;
    }
    const uint64_t seenWords = seenCell > 0.0F ? uint64_t{kSeenCells} * kSeenLights * 2 : 0;
    if (resized || width_ != width || height_ != height || !sum_.valid() || planes != sumPlanes_ ||
        cacheEntries != cacheEntries_ || heldEntries != heldEntries_ || keptCapacity > keptRoom_ ||
        seenWords != seenWords_) {
        seenWords_ = seenWords;
        cacheEntries_ = cacheEntries;
        cacheRevision_ = 0;
        heldEntries_ = heldEntries;
        heldRevision_ = 0;
        gpu::BufferDesc sum;
                sum.bytes = pixels * 16 * planes + cacheEntries * 16 + heldEntries * 16;
        sum.elementBytes = 16;
        sum.label = "path.sum";
        auto made = gpu::Buffer::create(*device_, sum);
        if (!made) return std::move(made).error();
        sum_ = std::move(*made);
        sumPlanes_ = planes;
        gpu::BufferDesc moments;
        moments.bytes = pixels * 4 * 2;
        if (keptCapacity != 0) {
            // The heads' plane, the count, the entries (kKeptWords).
            moments.bytes = (pixels * 3 + 1 + uint64_t{keptCapacity} * kKeptEntryWords) * 4;
        }
        moments.bytes += seenWords * 2 * 4;
        moments.elementBytes = 4;
        moments.label = "path.moments";
        auto madeMoments = gpu::Buffer::create(*device_, moments);
        if (!madeMoments) return std::move(madeMoments).error();
        moments_ = std::move(*madeMoments);
        keptRoom_ = keptCapacity;
        if (keptCapacity != 0) {
            const uint32_t none = 0;
            ATHENEA_TRY(moments_.write(*device_, pixels * 3 * 4, sizeof(none), &none));
        }
        if (!progress_.valid()) {
            gpu::BufferDesc progress;
            progress.bytes = 2 * 4;
            progress.elementBytes = 4;
            progress.label = "path.progress";
            auto madeProgress = gpu::Buffer::create(*device_, progress);
            if (!madeProgress) return std::move(madeProgress).error();
            progress_ = std::move(*madeProgress);
        }
        width_ = width;
        height_ = height;
        accumulated_ = 0;
    }
    if (!settings.accumulate) {
        accumulated_ = 0;
    }
    if (cached && settings.cacheRevision != cacheRevision_) {
        // The cells copied in after the planes, by a kernel, in the frame's batch before the paths read them.
        if (!cacheCopy_.has_value()) {
            auto made = gpu::ComputeKernel::create(*library_, "athenea/technique/exposure", "copyScaled");
            if (!made) return std::move(made).error();
            cacheCopy_.emplace(std::move(*made));
        }
        cacheCopy_->dispatch(batch, {static_cast<uint32_t>(cacheEntries), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["source"].setBinding(settings.sceneCache->rhi());
            cursor["sourceBase"].setData(uint32_t{0});
            cursor["colourBase"].setData(static_cast<uint32_t>(pixels * planes));
            cursor["colour"].setBinding(sum_.rhi());
            cursor["params"]["scale"].setData(1.0F);
            cursor["params"]["pixels"].setData(static_cast<uint32_t>(cacheEntries));
        });
        cacheRevision_ = settings.cacheRevision;
    }
    if (heldAsked && settings.heldRevision != heldRevision_) {
        if (!cacheCopy_.has_value()) {
            auto made = gpu::ComputeKernel::create(*library_, "athenea/technique/exposure", "copyScaled");
            if (!made) return std::move(made).error();
            cacheCopy_.emplace(std::move(*made));
        }
        cacheCopy_->dispatch(batch, {static_cast<uint32_t>(heldEntries), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["source"].setBinding(settings.held->rhi());
            cursor["sourceBase"].setData(uint32_t{0});
            cursor["colourBase"].setData(static_cast<uint32_t>(pixels * planes + cacheEntries));
            cursor["colour"].setBinding(sum_.rhi());
            cursor["params"]["scale"].setData(1.0F);
            cursor["params"]["pixels"].setData(static_cast<uint32_t>(heldEntries));
        });
        heldRevision_ = settings.heldRevision;
    }
    const uint64_t seenBase = keptRoom_ != 0 ? pixels * 3 + 1 + uint64_t{keptRoom_} * kKeptEntryWords : pixels * 2;
    if (seenWords != 0) {
        if (!seenStep_.has_value()) {
            auto made = gpu::ComputeKernel::create(*library_, "athenea/technique/light_seen", "lightSeenStep");
            if (!made) return std::move(made).error();
            seenStep_.emplace(std::move(*made));
        }
    }
    if (aux != nullptr && (aux->width != width || aux->height != height || !aux->valid())) {
        gpu::BufferDesc desc;
        desc.bytes = pixels * 16 * PathAux::kPlanes;
        desc.elementBytes = 16;
        desc.label = "path.aux";
        auto planes = gpu::Buffer::create(*device_, desc);
        if (!planes) return std::move(planes).error();
        aux->planes = std::move(*planes);
        aux->width = width;
        aux->height = height;
    }
    auto ids = targets.ids.view(0);
    if (!ids) return std::move(ids).error();
    // A call's paths, and those the image held before it. With the counts of
    // what was seen the call is drawn in parts (below), and these are a
    // part's: what binds them reads them as they then stand.
    uint32_t samples = std::max(settings.samples, 1u);
    uint32_t already = accumulated_;
    const auto bindPath = [&](rhi::ShaderCursor cursor) {
        bindMaterialFrame(cursor, frame, projection);
        if (frame.lights != nullptr) {
            frame.lights->bind(cursor);
        }
        // The guides' kernel carries none of the frame's variants, nor rays
        // where the device traces only in a pipeline, and a cursor to a name
        // it does not declare is empty: slang-rhi binds through it without
        // looking, so each of these asks first.
        if (const rhi::ShaderCursor scene = cursor["scene"]; frame.shadows != nullptr && scene.isValid()) {
            scene.setBinding(frame.shadows);
        }
        // Only the compute BVH route's kernel declares the trees.
        if (const rhi::ShaderCursor top = cursor["rayTopBoxes"]; top.isValid() && frame.bvh != nullptr) {
            top.setBinding(frame.bvh->topBoxes().rhi());
            cursor["rayTopChildren"].setBinding(frame.bvh->topChildren().rhi());
            cursor["rayTopLeaves"].setBinding(frame.bvh->topLeaves().rhi());
            cursor["rayMeshBoxes"].setBinding(frame.bvh->meshBoxes().rhi());
            cursor["rayMeshChildren"].setBinding(frame.bvh->meshChildren().rhi());
            cursor["rayMeshLeaves"].setBinding(frame.bvh->meshLeaves().rhi());
            cursor["rayBvh"]["instances"].setData(frame.scene != nullptr ? frame.scene->instanceCount() : 0u);
        }
        if (splats_ && frame.splatShadows != nullptr && frame.splatShadows->valid() &&
            cursor["splatPacked"].isValid()) {
            const PackedShadowLayout& where = frame.splatShadows->layout();
            cursor["splatPacked"].setBinding(frame.splatShadows->packed().rhi());
            cursor["splatScene"].setBinding(frame.splatShadows->topLevel());
            cursor["path"]["splatFrames"].setData(where.frames);
            cursor["path"]["splatColours"].setData(where.colours);
            cursor["path"]["splatInstances"].setData(where.instances);
            cursor["path"]["splatIndices"].setData(where.indices);
            cursor["path"]["splatInstanceCount"].setData(where.instanceCount);
            cursor["path"]["splatCut"].setData(frame.splatShadowCut);
        }
        cursor["visibility"].setBinding((*ids).get());
        // Only the bake's own kernel declares the rays.
        if (const rhi::ShaderCursor rays = cursor["bakeRays"]; rays.isValid() && bake != nullptr) {
            rays.setBinding(bake->rays->rhi());
        }
        cursor["sum"].setBinding(sum_.rhi());
        cursor["colour"].setBinding(out.colour.rhi());
        cursor["depth"].setBinding(out.depth.rhi());
        cursor["moments"].setBinding(moments_.rhi());
        if (const rhi::ShaderCursor count = cursor["groupCount"]; groups && count.isValid()) {
            count.setData(groupCount);
        }
        if (const rhi::ShaderCursor words = cursor["volumeWords"]; volumes && words.isValid()) {
            words.setBinding(frame.volumes->rhi());
        }
        cursor["path"]["adaptive"].setData(uint32_t{settings.adaptive ? 1u : 0u});
        cursor["path"]["bakeCount"].setData(bake != nullptr ? std::clamp(bake->coefficients, 1u, 16u) : 1u);
        cursor["path"]["transfer"].setData(uint32_t{
            bake == nullptr || !bake->transfer ? 0u : bake->cellSide >= 32 ? 3u : bake->cellSide >= 16 ? 2u : 1u});
        cursor["path"]["headlight"].setData(uint32_t{settings.headlight ? 1u : 0u});
        cursor["path"]["groupsIndirect"].setData(uint32_t{settings.groupsIndirect ? 1u : 0u});
        cursor["path"]["cachePlanes"].setData(cached ? settings.cachePlanes : 0u);
        cursor["path"]["cacheBase"].setData(static_cast<uint32_t>(pixels * planes));
        cursor["path"]["heldBase"].setData(heldAsked ? static_cast<uint32_t>(pixels * planes + cacheEntries) : 0u);
        cursor["path"]["heldTolerance"].setData(settings.heldTolerance);
        cursor["path"]["cacheSide"].setData(settings.cacheSide);
        cursor["path"]["cacheMinX"].setData(settings.cacheMin[0]);
        cursor["path"]["cacheMinY"].setData(settings.cacheMin[1]);
        cursor["path"]["cacheMinZ"].setData(settings.cacheMin[2]);
        cursor["path"]["cacheCell"].setData(cached ? settings.cacheCell : 1.0F);
        cursor["path"]["cacheFacings"].setData(uint32_t{cached && settings.cacheFacings ? 1u : 0u});
        cursor["path"]["seenBase"].setData(static_cast<uint32_t>(seenBase));
        cursor["path"]["seenCells"].setData(uint32_t{seenWords != 0 ? kSeenCells : 0u});
        cursor["path"]["seenCell"].setData(seenCell > 0.0F ? seenCell : 1.0F);
        cursor["path"]["keptCapacity"].setData(keptCapacity);
        cursor["path"]["keptPhase"].setData(uint32_t{0});
        cursor["path"]["keptAcross"].setData(uint32_t{256});
        cursor["path"]["mis"].setData(uint32_t{settings.mis ? 1u : 0u});
        cursor["path"]["shadowCutouts"].setData(uint32_t{frame.cutouts ? 1u : 0u});
        cursor["path"]["glassShadows"].setData(uint32_t{settings.glassShadows && frame.glass ? 1u : 0u});
        // ATHENEA_SMOOTH_HITS=0 draws them as before: a comparison's other half.
        const bool smoothHits = settings.smoothLightHits && bake == nullptr && platform::env("ATHENEA_SMOOTH_HITS") != "0";
        cursor["path"]["smoothHits"].setData(uint32_t{smoothHits ? 1u : 0u});
        // ATHENEA_SOLID_GLASS_ONCE=0: the light through a solid glass counted by both strategies, as before.
        const bool glassOnce = settings.solidGlassOnce && platform::env("ATHENEA_SOLID_GLASS_ONCE") != "0";
        cursor["path"]["glassOnce"].setData(uint32_t{glassOnce ? 1u : 0u});
        cursor["path"]["leave"].setData(settings.rayMargin);
        cursor["path"]["bakeSplit"].setData(uint32_t{bake != nullptr && bake->split ? 1u : 0u});
        cursor["path"]["bakeMaterial"].setData(uint32_t{bake != nullptr && bake->transfer && bake->material ? 1u : 0u});
        const bool toward = bake != nullptr && bake->toward && !bake->transfer;
        cursor["path"]["bakeToward"].setData(uint32_t{toward ? 1u : 0u});
        cursor["path"]["bakeSampleBase"].setData(bake != nullptr ? bake->sampleBase : 0u);
        cursor["path"]["towardX"].setData(toward ? bake->towardPoint[0] : 0.0F);
        cursor["path"]["towardY"].setData(toward ? bake->towardPoint[1] : 0.0F);
        cursor["path"]["towardZ"].setData(toward ? bake->towardPoint[2] : 0.0F);
        cursor["path"]["towardRadius"].setData(toward ? bake->towardRadius : 0.0F);
        // The emitting triangles, where the kernel samples them: their table,
        // or a word to bind in its place.
        if (const rhi::ShaderCursor table = cursor["emissiveTable"]; table.isValid()) {
            const bool on = frame.emissive != nullptr && frame.emissive->valid() && frame.emissivePower > 0.0F;
            table.setBinding(on ? frame.emissive->rhi() : moments_.rhi());
            cursor["emissiveOn"].setData(uint32_t{on ? 1u : 0u});
        }
        // A moving camera: its view to world at the two samples, for the rays.
        cursor["path"]["cameraMoves"].setData(uint32_t{projection.cameraMoves ? 1u : 0u});
        {
            const std::array<float, 12> start = projection.viewToWorldStart.rows3x4();
            const std::array<float, 12> end = projection.viewToWorldEnd.rows3x4();
            static constexpr const char* kStart[3] = {"cameraStart0", "cameraStart1", "cameraStart2"};
            static constexpr const char* kEnd[3] = {"cameraEnd0", "cameraEnd1", "cameraEnd2"};
            for (size_t r = 0; r < 3; ++r) {
                cursor["path"][kStart[r]].setData(start.data() + r * 4, sizeof(float) * 4);
                cursor["path"][kEnd[r]].setData(end.data() + r * 4, sizeof(float) * 4);
            }
            cursor["path"]["cameraTime0"].setData(static_cast<float>(projection.cameraTimeStart));
            cursor["path"]["cameraTime1"].setData(static_cast<float>(projection.cameraTimeEnd));
            cursor["path"]["shutterOpen"].setData(static_cast<float>(frame.scene != nullptr ? frame.scene->shutterOpen() : 0.0));
            cursor["path"]["shutterClose"].setData(static_cast<float>(frame.scene != nullptr ? frame.scene->shutterClose() : 1.0));
        }
        cursor["path"]["errorTarget"].setData(settings.errorTarget);
        cursor["path"]["minSamples"].setData(settings.minSamples);
        const uint32_t buckets = frame.scene != nullptr ? frame.scene->buckets() : 1u;
        const bool ownRays = (!projection.orthographic &&
                              (projection.lensRadius > 0.0 || projection.distortionK1 != 0.0 ||
                               projection.distortionK2 != 0.0)) ||
                             buckets > 1 || projection.cameraMoves;
        cursor["path"]["ownRays"].setData(uint32_t{ownRays ? 1u : 0u});
        cursor["path"]["buckets"].setData(buckets);
        cursor["path"]["lensRadius"].setData(static_cast<float>(projection.lensRadius));
        cursor["path"]["focusDistance"].setData(static_cast<float>(projection.focusDistance));
        cursor["path"]["distortionK1"].setData(static_cast<float>(projection.distortionK1));
        cursor["path"]["distortionK2"].setData(static_cast<float>(projection.distortionK2));
        setCamera(cursor["camera"], projection, width, height);
        cursor["path"]["samples"].setData(samples);
        cursor["path"]["bounces"].setData(settings.bounces);
        cursor["path"]["rouletteDepth"].setData(settings.limits.rouletteDepth);
        cursor["path"]["diffuseBounces"].setData(settings.limits.diffuse);
        cursor["path"]["glossyBounces"].setData(settings.limits.glossy);
        cursor["path"]["transmissionBounces"].setData(settings.limits.transmission);
        cursor["path"]["volumeBounces"].setData(settings.limits.volume);
        cursor["path"]["seed"].setData(settings.seed);
        cursor["path"]["accumulated"].setData(already);
        const bool tree = frame.chooseLights && frame.lightBvh && frame.lights != nullptr && frame.lights->hasBvh();
        // By what each light lays at the point, where the frame has few
        // enough to read them all at a vertex and no tree was asked for.
        const bool reach = !tree && frame.pathLightChoice >= 1 && frame.lights != nullptr;
        cursor["path"]["chooseLights"].setData(uint32_t{tree ? 2u : reach ? 3u : frame.chooseLights ? 1u : 0u});
    };
    // WITH THE COUNTS OF WHAT WAS SEEN, AN IMAGE'S FIRST PATHS ARE DRAWN IN
    // PARTS: 1, 1, 2, 4 a pixel and so on -- each no more than the image
    // already holds -- with the counts handed on between them, so that all but
    // the first path are chosen by what the ones before saw. A call still adds
    // the paths it was asked for; past the first of an image it is one part.
    for (uint32_t left = std::max(settings.samples, 1u); left != 0; left -= samples, already += samples) {
    samples = seenWords != 0 ? std::min(left, std::max(already, 1u)) : left;
    if (seenWords != 0) {
        // Before a part's paths: nothing seen at an image's first, and after
        // it what the paths so far counted.
        seenStep_->dispatch(batch, {static_cast<uint32_t>(seenWords), 1, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["moments"].setBinding(moments_.rhi());
            cursor["seen"]["base"].setData(static_cast<uint32_t>(seenBase));
            cursor["seen"]["words"].setData(static_cast<uint32_t>(seenWords));
            cursor["seen"]["clear"].setData(uint32_t{already == 0 ? 1u : 0u});
        });
    }
    if (aux != nullptr && already == accumulated_) {
        // The guides' kernel reads the camera's hit as the paths do, so it
        // takes the paths' own bindings; those it may not declare are asked
        // for first (bindPath), since binding through an empty cursor is a
        // null dereference in slang-rhi.
        guidesKernel_->dispatch(batch, {width, height, 1}, [&](rhi::ShaderCursor cursor) {
            bindPath(cursor);
            cursor["aux"].setBinding(aux->planes.rhi());
        });
    }
    if (rayKernel_.has_value()) {
        // A dispatch of rays has no groups: the launch is one ray a pixel of
        // the 16 x 16 blocks the body still walks in quad order.
        const uint32_t groupsAcross = (width + 15) / 16;
        const uint32_t groupsDown = (height + 15) / 16;
        rayKernel_->dispatch(batch, groupsAcross * groupsDown * 256, 1, 1, bindPath);
    } else {
        kernel_->dispatch(batch, {width, height, 1}, bindPath);
        if (keptCapacity != 0) {
            // The kept paths to their ends, a thread an entry: as many as
            // there is room for, a thread past the count leaving at once
            // (the count is the device's, and nothing waits to read it).
            const uint32_t rows = (keptCapacity + 65535) / 65536;
            kernel_->dispatch(batch, {4096, rows * 16, 1}, [&](rhi::ShaderCursor cursor) {
                bindPath(cursor);
                cursor["path"]["keptPhase"].setData(uint32_t{1});
            });
            resolveKernel_->dispatch(batch, {static_cast<uint32_t>(pixels), 1, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["sum"].setBinding(sum_.rhi());
                cursor["colour"].setBinding(out.colour.rhi());
                cursor["moments"].setBinding(moments_.rhi());
                setCamera(cursor["camera"], projection, width, height);
                cursor["path"]["samples"].setData(samples);
                cursor["path"]["accumulated"].setData(already);
                cursor["path"]["keptCapacity"].setData(keptCapacity);
                if (const rhi::ShaderCursor count = cursor["groupCount"]; groups && count.isValid()) {
                    count.setData(groupCount);
                }
            });
        }
    }
    }
    accumulated_ = already;
    lastErrorTarget_ = settings.errorTarget;
    lastMinSamples_ = settings.minSamples;
    return ok();
}

Result<PathProgress> PathTracer::progress(const VisibilityTargets& targets) {
    if (!progressKernel_.has_value() || !moments_.valid()) {
        return Error(ErrorCode::InvalidArgument, "path tracer: nothing traced yet");
    }
    auto ids = targets.ids.view(0);
    if (!ids) return std::move(ids).error();
    const uint32_t zero[2] = {0, 0};
    ATHENEA_TRY(progress_.write(*device_, 0, sizeof(zero), zero));
    gpu::CommandBatch batch(*device_);
    progressKernel_->dispatch(batch, {targets.width * targets.height, 1, 1}, [&](rhi::ShaderCursor cursor) {
        cursor["visibility"].setBinding((*ids).get());
        cursor["sum"].setBinding(sum_.rhi());
        cursor["moments"].setBinding(moments_.rhi());
        cursor["progress"].setBinding(progress_.rhi());
        setCamera(cursor["camera"], render::Projection{}, targets.width, targets.height);
        cursor["path"]["errorTarget"].setData(lastErrorTarget_);
        cursor["path"]["minSamples"].setData(lastMinSamples_);
    });
    ATHENEA_TRY(batch.submit(true));
    uint32_t counts[2] = {0, 0};
    ATHENEA_TRY(progress_.read(*device_, 0, sizeof(counts), counts));
    PathProgress out;
    out.covered = counts[0];
    out.converged = counts[1];
    return out;
}

}   // namespace athenea::technique
