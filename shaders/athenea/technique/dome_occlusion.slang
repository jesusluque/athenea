// Copyright (c) 2026 jesus luque.
//
// WHAT STANDS BETWEEN A SURFACE AND THE SKY (athenea:skyOcclusion).
//
// A dome read prefiltered (dome_shade.slang) lights a surface as if nothing
// stood over it: a floor under a wall takes the whole sky. One sample a pixel
// with a shadow ray takes the sky away and gives nothing back, and grains.
// Between the two: a few rays a texel of a half-size image, over the
// hemisphere by the cosine, each asking what it meets --
//
//   nothing            the sky was already counted: no change
//   a surface on screen what the frame shaded there takes the sky's place
//                       along that ray (one bounce, from the frame itself)
//   a surface elsewhere a grey lit by the sky from where the ray came; behind
//                       what the frame holds, that pixel's albedo for the grey
//
// -- and what the frame added for the domes' diffuse light is corrected by
// the mean of those differences, gathered over the texels around a pixel
// that lie on its plane and face its way.
//
// The glossy lobes took the sky along the mirror's way. A sharp one sends one
// ray that way, a pixel, and what it meets takes that sky's place; a rough
// one takes the correction gathered for the diffuse light, its lobe being
// near as wide; between the two, a mix by the roughness.
module dome_occlusion;
import athenea.light.lights_image;
import athenea.light.environment;
import athenea.technique.camera;
import athenea.common.octahedral;
import athenea.world.scene_types;

struct SkyAffine {
    float4 row0;
    float4 row1;
    float4 row2;
};

ConstantBuffer<CameraParams> camera;        // the frame's, full size
ConstantBuffer<SkyAffine>    toView;        // world to view
RaytracingAccelerationStructure scene;
/// A material's row as material_lookup.slang lays it: what a ray reads of a
/// glass without evaluating it.
struct SkyMaterial {
    uint function;
    uint blob;
    uint flags;
    uint pad0;   // a transmitting row's tint, three bytes, and its index over 1 to 4 in the fourth
};
StructuredBuffer<InstanceRecord> instances;
StructuredBuffer<LightRecord>    lights;
uniform uint                     lightCount;
StructuredBuffer<SkyMaterial>    materials;
Texture2D<float4>            domeDiffuse;   // (diffuse albedo, coverage)
Texture2D<float4>            domeGlossy;    // (glossy albedo, GGX alpha)
Texture2D<float4>            domePoint;     // (where it stands, normal)
Texture2D<float4>            domeLighting;  // Environment::meshView
RWStructuredBuffer<float4>   colour;
RWStructuredBuffer<float>    depth;
RWTexture2D<float4>          skyDelta;      // half size: (radiance in the sky's place less the sky, 1 where traced)
RWTexture2D<float4>          skyAt;         // half size: the point and normal it was traced from
Texture2D<float4>            skyGloss;      // full size: the sky the glossy lobes took (dome_shade.slang)
RWTexture2D<float4>          skyMirrored;   // full size: (what the mirror's ray met, 1), (0, 0.5) where it escaped, 0 where none was sent
uniform uint                 halfWidth;
uniform uint                 halfHeight;

static const uint  kSkyRows = 4;
static const uint  kSkyRays = 4;
static const int   kSkyReach = 3;        // texels each way the correction is gathered over
static const float kSkyUnseen = 0.35;    // what a surface off the screen gives back of the sky it faces
static const int   kSkyMirrorReach = 2;  // pixels each way the mirror rays are gathered over
static const float kSkyMirror = 0.005;   // GGX alpha up to which a lobe is a mirror's, its rays gathered narrowly
static const float kSkyNarrow = 0.03;    // and from which they are gathered at their full width
static const float kSkySharp = 0.35;     // GGX alpha up to which a glossy lobe is its mirror ray alone
static const float kSkyRough = 0.7;      // and from which it is the diffuse light's correction alone
static const uint  kSkyGlassShadow = 16u;  // kMaterialGlassShadow: a ray passes it, tinted
static const uint  kSkyThinGlass = 32u;    // kMaterialThinGlass: one face is the whole glass
static const uint  kSkyGlassFaces = 6;     // faces of glass a ray passes before the next stops it
static const float kSkySeen = 0.12;      // GGX alpha as wide as the sky a covered ray is read over
static const float kSkyPi = 3.14159265358979;

float3 skyApply(float3 x, float w) {
    return float3(dot(toView.row0.xyz, x) + toView.row0.w * w, dot(toView.row1.xyz, x) + toView.row1.w * w,
                  dot(toView.row2.xyz, x) + toView.row2.w * w);
}

float3 skyNormalOf(float4 at) {
    const uint packed = asuint(at.w);
    return octDecode(float2(float(packed & 0xFFFFu), float(packed >> 16u)) / 65534.0);
}

/// Every prepared dome's radiance along d, and the irradiance facing n.
float3 skyRadiance(float3 d) {
    float3 sum = float3(0.0);
    for (uint r = 0; r < kSkyRows; ++r) {
        if (!(domeLighting.Load(int3(11, int(r), 0)).x > 0.5)) {
            continue;
        }
        for (uint k = 0; k < kEnvIrradianceCoefficients; ++k) {
            sum += domeLighting.Load(int3(int(k), int(r), 0)).rgb * envBasisValue(k, d);
        }
    }
    return max(sum, float3(0.0));
}

/// The sky a ray along d would have brought: every prepared dome's own
/// image there, at the mip a lobe kSkySeen wide reads. The harmonics the
/// diffuse light was taken from hold none of a window's or a lamp's place in
/// the sky, and what a surface loses when one is covered is that place's
/// radiance: over the cosine the image's mean is the harmonics' irradiance,
/// so the two agree where nothing is covered.
float3 skySeen(float3 d) {
    float3 sum = float3(0.0);
    for (uint k = 0; k < lightCount; ++k) {
        const LightRecord l = lights[k];
        if (l.kind != kLightDome) {
            continue;
        }
        bool prepared = false;
        for (uint r = 0; r < kSkyRows && !prepared; ++r) {
            prepared = uint(domeLighting.Load(int3(11, int(r), 0)).x + 0.5) == k + 1u;
        }
        if (!prepared) {
            continue;
        }
        float3 image = float3(1.0);
        if (l.texture != 0xFFFFFFFFu) {
            const TextureRecord record = gTextures.records[l.texture];
            if ((record.flags & 1u) != 0u) {
                const float side = sqrt(max(record.width * record.height, 1.0));
                const float top = ceil(log2(max(max(record.width, record.height), 1.0)));
                image = gTextures.textures[record.slot]
                            .SampleLevel(gTextures.samplers[l.sampler], domeUv(l, d), clamp(log2(kSkySeen * side), 0.0, top))
                            .rgb;
            }
        }
        sum += lightEmission(l) * image;
    }
    return sum;
}

float3 skyIrradiance(float3 n) {
    float3 sum = float3(0.0);
    for (uint r = 0; r < kSkyRows; ++r) {
        if (!(domeLighting.Load(int3(11, int(r), 0)).x > 0.5)) {
            continue;
        }
        for (uint k = 0; k < kEnvIrradianceCoefficients; ++k) {
            sum += domeLighting.Load(int3(int(k), int(r), 0)).rgb * (envBandWeight(k) * envBasisValue(k, n));
        }
    }
    return max(sum, float3(0.0));
}

/// Interleaved gradient noise: a pixel's own number, its neighbours' far from it.
float skyNoise(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

/// What a ray along d brings from the surface it met at `hit`: what the frame
/// shaded there where the frame holds it, a grey under the sky of the ray's
/// side where it does not.
float3 skyMet(float3 hit, float3 d, float scale, float3 n, float3 back) {
    const float3 hv = skyApply(hit, 1.0);
    if (hv.z > camera.nearZ) {
        const float over = camera.orthographic != 0 ? 1.0 : hv.z;
        const float2 px = float2(hv.x / over * camera.focalX + camera.centreX,
                                 hv.y / over * camera.focalY + camera.centreY);
        // Past the frame's edge the nearest pixel of the edge is asked: a
        // wall that goes on above the frame is the wall the top row holds.
        const float2 held2 = clamp(px, float2(0.0), float2(float(camera.width) - 1.0, float(camera.height) - 1.0));
        const bool inside = all(held2 == px);
        const int3 there = int3(int(held2.x), int(held2.y), 0);
        const uint index = uint(there.y) * camera.width + uint(there.x);
        // The frame holds the point where the pixel's own surface passes
        // through it: by its plane where the pixel kept one (a floor seen
        // along itself spans more depth in a pixel than any margin of
        // depth allows), by its depth where it did not.
        const float gap = abs(depth[index] - hv.z);
        if (domeDiffuse.Load(there).w > 0.0) {
            const float4 held = domePoint.Load(there);
            if (abs(dot(skyNormalOf(held), hit - held.xyz)) < 4.0e-3 * scale && (!inside || gap < 0.15 * hv.z)) {
                return colour[index].rgb;
            }
        } else if (inside && gap < 0.02 * hv.z + 2.0e-3 * scale) {
            return colour[index].rgb;
        }
        // Behind what the frame holds there: most often the far side of the
        // piece itself, so the piece's own albedo stands for the grey.
        if (inside && hv.z > depth[index]) {
            const float4 before = domeDiffuse.Load(there);
            if (before.w > 0.0) {
                // That side faces back along the ray, and the surface the
                // ray left lies before it: as a plane, it covers (1 + cos) / 2
                // of what the side sees by the cosine, the ray's own cosine,
                // and gives it what the frame shaded where the ray left; the
                // sky has the rest.
                const float covered = 0.5 * (1.0 + saturate(dot(n, d)));
                return (before.rgb + domeGlossy.Load(there).rgb) *
                       lerp(skyIrradiance(-d) * (1.0 / kSkyPi), back, covered);
            }
        }
    }
    return kSkyUnseen * skyIrradiance(-d) * (1.0 / kSkyPi);
}

/// What a ray brings: the sky where it escaped, what it met where it did
/// not, through the glass it passed.
float3 through0(bool met, float3 hit, float3 d, float scale, float3 through, float3 sky, float3 n, float3 back) {
    return through * (met ? skyMet(hit, d, scale, n, back) : sky);
}

/// Whether a ray from p along d meets a mesh that stops it, and where; and
/// what the faces of glass on its way let through (the path tracer's
/// glassPasses, straight on, with the Fresnel of a ray along the normal: the
/// instance's own row, not a GeomSubset's).
bool skyRay(float3 p, float3 n, float3 d, float scale, out float3 hit, out float3 through) {
    through = float3(1.0);
    hit = float3(0.0);
    RayDesc ray;
    ray.Origin = p + (n + d) * (1.0e-3 * scale);
    ray.Direction = d;
    ray.TMin = 1.0e-3 * scale;
    ray.TMax = 1.0e30;
    for (uint face = 0; face <= kSkyGlassFaces; ++face) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            return false;
        }
        const float t = query.CommittedRayT();
        const SkyMaterial m = materials[(instances[query.CommittedInstanceID()].flags >> 8) & 0xFFFFu];
        if ((m.flags & kSkyGlassShadow) == 0u || face == kSkyGlassFaces) {
            hit = ray.Origin + d * t;
            return true;
        }
        const float index = 1.0 + 3.0 * float(m.pad0 >> 24) / 255.0;
        const float root = (index - 1.0) / (index + 1.0);
        const float R = root * root;
        const float reflected = (m.flags & kSkyThinGlass) != 0u ? 2.0 * R / (1.0 + R) : R;
        through *= saturate(float3(float(m.pad0 & 0xffu), float((m.pad0 >> 8) & 0xffu), float((m.pad0 >> 16) & 0xffu)) /
                            255.0 * (1.0 - reflected));
        ray.TMin = t + max(1.0e-4, t * 1.0e-5);
    }
    return false;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void skyTrace(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= halfWidth || tid.y >= halfHeight) {
        return;
    }
    // The first of the texel's four pixels the domes are read prefiltered at.
    int3 texel = int3(0, 0, 0);
    bool found = false;
    for (uint k = 0; k < 4 && !found; ++k) {
        const uint2 at = min(tid.xy * 2 + uint2(k & 1u, k >> 1u), uint2(camera.width - 1, camera.height - 1));
        texel = int3(int(at.x), int(at.y), 0);
        found = domeDiffuse.Load(texel).w > 0.0;
    }
    if (!found) {
        skyDelta[tid.xy] = float4(0.0);
        return;
    }
    const float4 at = domePoint.Load(texel);
    const float3 p = at.xyz;
    const float3 n = skyNormalOf(at);
    const float3 back = colour[uint(texel.y) * camera.width + uint(texel.x)].rgb;
    const float3 up = abs(n.z) < 0.99 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    const float3 tx = normalize(cross(up, n));
    const float3 ty = cross(n, tx);
    const float r1 = skyNoise(float2(tid.xy) + 0.5);
    const float r2 = skyNoise(float2(tid.yx) + float2(17.5, 43.5));
    const float scale = max(1.0, length(p));
    float3 sum = float3(0.0);
    for (uint i = 0; i < kSkyRays; ++i) {
        const float u = (float(i) + r1) / float(kSkyRays);
        const float v = frac(r2 + float(i) * 0.61803399);
        const float radius = sqrt(u);
        const float phi = 2.0 * kSkyPi * v;
        const float3 d = normalize(tx * (radius * cos(phi)) + ty * (radius * sin(phi)) + n * sqrt(max(1.0 - u, 0.0)));
        float3 hit;
        float3 through;
        const float3 sky = skySeen(d);
        // Through glass alone the sky comes tinted; past it, what was met does.
        sum += through0(skyRay(p, n, d, scale, hit, through), hit, d, scale, through, sky, n, back) - sky;
    }
    skyDelta[tid.xy] = float4(sum / float(kSkyRays), 1.0);
    skyAt[tid.xy] = at;
}

/// The mirror's ray of a sharp glossy lobe, a pixel: what it met.
[shader("compute")]
[numthreads(16, 16, 1)]
void skyMirror(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= camera.width || tid.y >= camera.height) {
        return;
    }
    const int3 texel = int3(int(tid.x), int(tid.y), 0);
    const float4 glossy = domeGlossy.Load(texel);
    if (!(domeDiffuse.Load(texel).w > 0.0) || !any(glossy.rgb > float3(0.0)) || glossy.w >= kSkyRough) {
        skyMirrored[tid.xy] = float4(0.0);
        return;
    }
    const float4 at = domePoint.Load(texel);
    const float3 p = at.xyz;
    const float3 n = skyNormalOf(at);
    // The eye in the world, from the view's own rows.
    const float size = dot(toView.row0.xyz, toView.row0.xyz);
    const float3 eye = -(toView.row0.xyz * toView.row0.w + toView.row1.xyz * toView.row1.w +
                         toView.row2.xyz * toView.row2.w) / size;
    const float3 look = camera.orthographic != 0 ? normalize(toView.row2.xyz) : normalize(p - eye);
    // One direction of the lobe: the eye reflected about a facet drawn from
    // the GGX distribution, the pixel's own of the 5 x 5 that are gathered.
    float3 facet = n;
    if (glossy.w > 1.0e-3) {
        const float r1 = skyNoise(float2(tid.xy) + 0.5);
        const float r2 = skyNoise(float2(tid.yx) + float2(17.5, 43.5));
        const float cosine = sqrt((1.0 - r1) / (1.0 + (glossy.w * glossy.w - 1.0) * r1));
        const float sine = sqrt(max(1.0 - cosine * cosine, 0.0));
        const float3 up = abs(n.z) < 0.99 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
        const float3 tx = normalize(cross(up, n));
        const float3 ty = cross(n, tx);
        const float phi = 2.0 * kSkyPi * r2;
        facet = normalize(tx * (sine * cos(phi)) + ty * (sine * sin(phi)) + n * cosine);
    }
    const float3 d = reflect(look, facet);
    const float scale = max(1.0, length(p));
    float3 hit;
    float3 through;
    if (!(dot(d, n) > 0.0)) {
        // Under the surface: the lobe sends nothing there, and nothing was asked.
        skyMirrored[tid.xy] = float4(0.0);
        return;
    }
    const bool met = skyRay(p, n, d, scale, hit, through);
    if (!met && all(through > float3(0.999))) {
        // The sky stays: no change, and a neighbour gathering knows it was asked.
        skyMirrored[tid.xy] = float4(0.0, 0.0, 0.0, 0.5);
        return;
    }
    skyMirrored[tid.xy] = float4(through0(met, hit, d, scale, through, skyGloss.Load(texel).rgb, n, colour[uint(texel.y) * camera.width + uint(texel.x)].rgb), 1.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void skyApplyDelta(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= camera.width || tid.y >= camera.height) {
        return;
    }
    const int3 texel = int3(int(tid.x), int(tid.y), 0);
    const float4 diffuse = domeDiffuse.Load(texel);
    const float4 glossy = domeGlossy.Load(texel);
    if (!(diffuse.w > 0.0) || !(any(diffuse.rgb > float3(0.0)) || any(glossy.rgb > float3(0.0)))) {
        return;
    }
    const float4 at = domePoint.Load(texel);
    const float3 p = at.xyz;
    const float3 n = skyNormalOf(at);
    const uint index = tid.y * camera.width + tid.x;
    // How far a texel of the half image spans on the surface here.
    const float span = 4.0 * max(depth[index], camera.nearZ) / camera.focalX;
    const int2 centre = int2(tid.xy / 2);
    float3 sum = float3(0.0);
    float total = 0.0;
    for (int dy = -kSkyReach; dy <= kSkyReach; ++dy) {
        for (int dx = -kSkyReach; dx <= kSkyReach; ++dx) {
            const int2 q = centre + int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(halfWidth) || q.y >= int(halfHeight)) {
                continue;
            }
            const float4 delta = skyDelta[q];
            if (!(delta.w > 0.0)) {
                continue;
            }
            const float4 from = skyAt[q];
            const float facing = max(dot(n, skyNormalOf(from)), 0.0);
            const float off = abs(dot(n, from.xyz - p)) / span;
            const float w = pow(facing, 16.0) * exp(-off * off);
            sum += delta.rgb * w;
            total += w;
        }
    }
    // delta is a mean of radiances over the cosine: pi times it is the
    // irradiance, and a diffuse lobe gives back its albedo over pi of that.
    const float3 spread = total > 1.0e-4 ? sum / total : float3(0.0);
    // The mirror's rays of the pixels around that face the same way, taken
    // together: a curved mirror gathers into one pixel more of the frame
    // than one ray reads, and a fine pattern met by one ray a pixel is grain.
    // What they met takes the place of this pixel's own sky, by the share of
    // them that met something.
    float3 mirrored = float3(0.0);
    const float rough = smoothstep(kSkySharp, kSkyRough, glossy.w);
    if (rough < 1.0 && any(glossy.rgb > float3(0.0))) {
        float3 met = float3(0.0);
        float hits = 0.0;
        float asked = 0.0;
        // A lobe near a mirror's sends its rays one way: what it gathers
        // from around is the frame's own grain alone, so it gathers narrowly
        // and what it reflects stays sharp.
        const float narrow = lerp(8.0, 0.5, smoothstep(kSkyMirror, kSkyNarrow, glossy.w));
        for (int dy = -kSkyMirrorReach; dy <= kSkyMirrorReach; ++dy) {
            for (int dx = -kSkyMirrorReach; dx <= kSkyMirrorReach; ++dx) {
                const int2 q = int2(tid.xy) + int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(camera.width) || q.y >= int(camera.height)) {
                    continue;
                }
                const float4 there = skyMirrored[q];
                if (!(there.w > 0.0)) {
                    continue;
                }
                const float facing = max(dot(n, skyNormalOf(domePoint.Load(int3(q, 0)))), 0.0);
                const float w = pow(facing, 16.0) * exp(-narrow * float(dx * dx + dy * dy));
                asked += w;
                if (there.w > 0.75) {
                    met += there.rgb * w;
                    hits += w;
                }
            }
        }
        if (hits > 1.0e-4) {
            mirrored = (met / hits - skyGloss.Load(texel).rgb) * (hits / asked);
        }
    }
    const float3 change = (diffuse.rgb * spread + glossy.rgb * lerp(mirrored, spread, rough)) * diffuse.w;
    colour[index] = float4(max(colour[index].rgb + change, float3(0.0)), colour[index].a);
}
