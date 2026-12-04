// Copyright (c) 2026 jesus luque.
//
// WHAT A BAKE'S BOUNCE MEETS, KNOWN FROM THE BAKE ITSELF
// (`StageRenderer::bakeSplitOnDevice`, BakeOptions::bounceCache).
//
// After its first pass every gaussian holds the light that leaves it, direct
// and indirect, as sums (athenea/usd/bake_resolve). Gathered into the cells
// of a cube over the stage -- six cubes, one a way a surface faces, so the
// two sides of a thin wall keep their own -- that is the path tracer's scene
// cache
// (PathSettings::sceneCache): a later pass's bounce that lands in a cell
// with gaussians takes the cell's light and ends, where it traced on for
// every bounce asked for.
//
//   bakeCacheGather   a gaussian's mean light into its cell: sums in fixed
//                     point, so they add atomically.
//   bakeCacheResolve  a cell's mean, alpha 1 where it held any.
//
// And the same cells for the allotment of a bake's added passes
// (`allotBakePasses`): a gaussian's worth is its neighbours', not its own.
//
//   bakeWeighGather   each gaussian's weight, squared, into its cell.
//   bakeWeighSpread   a gaussian's weight again: the root of its cell's mean
//                     with its own left out.
module bake_cache;

struct CacheParams {
    uint  count;          ///< gaussians
    uint  coefficients;   ///< harmonics a half of the sums holds
    uint  side;           ///< cells an axis
    float cell;           ///< a cell's side, world units
    float minX;
    float minY;
    float minZ;
    uint  least;          ///< paths a cell must have gathered to be known (bakeCacheResolve)
};

StructuredBuffer<float4>   sums;      // 2C + 3 a gaussian (bake_resolve)
StructuredBuffer<float4>   rays;      // 3 a gaussian: point, surface normal, own facing
RWStructuredBuffer<uint>   gathered;  // 4 a cell of each of the six cubes: r, g, b in fixed point, gaussians
RWStructuredBuffer<float4> cells;     // a cell: its mean light, alpha 1 where known
RWStructuredBuffer<uint>   pathsIn;   // a cell: the paths its gaussians took
RWStructuredBuffer<float>  weights;   // a gaussian's worth (bake_resolve's bakeWeigh), rewritten by bakeWeighSpread
ConstantBuffer<CacheParams> params;

/// Fixed point of a gaussian's light: 1/256, no more than 4000 a channel, so
/// 4096 gaussians a cell still fit a uint.
static const float kCacheScale = 256.0;
static const float kCacheMost = 4000.0;
/// The constant harmonic, which a sum against it is the light times.
static const float kY00 = 0.28209479;

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeCacheGather(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    if (k >= params.count) {
        return;
    }
    const uint entries = 2 * params.coefficients + 3;
    const float paths = sums[k * entries + 2 * params.coefficients + 2].z;
    if (paths <= 0.0) {
        return;
    }
    const float3 at = (rays[k * 3].xyz - float3(params.minX, params.minY, params.minZ)) / params.cell;
    if (any(at < float3(0.0)) || any(at >= float3(float(params.side)))) {
        return;
    }
    const float3 light =
        (sums[k * entries].rgb + sums[k * entries + params.coefficients].rgb) / (paths * kY00);
    if (any(isnan(light)) || any(isinf(light))) {
        return;
    }
    const uint3 fixed = uint3(clamp(light, float3(0.0), float3(kCacheMost)) * kCacheScale + 0.5);
    const uint3 c = uint3(at);
    // The cube of the way its surface faces: the normal's largest axis and
    // sign, as the path tracer picks one for the side a ray met.
    const float3 facing = rays[k * 3 + 1].xyz;
    const float3 a = abs(facing);
    const uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    const uint cube = axis * 2u + (facing[axis] < 0.0 ? 1u : 0u);
    const uint cellsIn = params.side * params.side * params.side;
    const uint slot = (cube * cellsIn + (c.z * params.side + c.y) * params.side + c.x) * 4;
    InterlockedAdd(gathered[slot], fixed.x);
    InterlockedAdd(gathered[slot + 1], fixed.y);
    InterlockedAdd(gathered[slot + 2], fixed.z);
    InterlockedAdd(gathered[slot + 3], 1u);
    InterlockedAdd(pathsIn[slot / 4], uint(paths));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeCacheResolve(uint3 tid: SV_DispatchThreadID) {
    const uint cellsIn = 6u * params.side * params.side * params.side;
    if (tid.x >= cellsIn) {
        return;
    }
    const uint n = gathered[tid.x * 4 + 3];
    // Known only with paths enough behind it: every bounce that lands in a
    // cell reads the one value, so its noise is not a gaussian's own but an
    // error all of them share, which no filter between neighbours takes out.
    if (n == 0u || pathsIn[tid.x] < params.least) {
        cells[tid.x] = float4(0.0);
        return;
    }
    const float3 total = float3(float(gathered[tid.x * 4]), float(gathered[tid.x * 4 + 1]), float(gathered[tid.x * 4 + 2]));
    cells[tid.x] = float4(total / (kCacheScale * float(n)), 1.0);
}

/// The cube and the cell gaussian `k` stands in, as bakeCacheGather picks
/// them; false outside the cubes.
bool slotOf(uint k, out uint slot) {
    slot = 0;
    const float3 at = (rays[k * 3].xyz - float3(params.minX, params.minY, params.minZ)) / params.cell;
    if (any(at < float3(0.0)) || any(at >= float3(float(params.side)))) {
        return false;
    }
    const uint3 c = uint3(at);
    const float3 facing = rays[k * 3 + 1].xyz;
    const float3 a = abs(facing);
    const uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    const uint cube = axis * 2u + (facing[axis] < 0.0 ? 1u : 0u);
    const uint cellsIn = params.side * params.side * params.side;
    slot = (cube * cellsIn + (c.z * params.side + c.y) * params.side + c.x) * 4;
    return true;
}

/// A weight squared in fixed point: 1/4096, no more than 2^18 a gaussian.
static const float kWeighScale = 4096.0;
static const float kWeighMost = 64.0;

uint weighFixed(float w) {
    return uint(min(w * w, kWeighMost) * kWeighScale + 0.5);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeWeighGather(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    uint slot;
    if (k >= params.count || !slotOf(k, slot)) {
        return;
    }
    InterlockedAdd(gathered[slot], weighFixed(weights[k]));
    InterlockedAdd(gathered[slot + 3], 1u);
}

/// A GAUSSIAN'S WORTH IS ITS NEIGHBOURS', WITH ITS OWN LEFT OUT. The paths a
/// gaussian is given must not depend on the paths it already took, which
/// then enter its mean: one whose first paths missed the light looked
/// settled, was given no more, and stayed dark (Kirk and Arvo 1991). What
/// its cell's other gaussians found says how hard the place is, and their
/// paths are not its own. Alone in its cell it keeps the mean worth of
/// nothing known: its own, which is all there is.
[shader("compute")]
[numthreads(256, 1, 1)]
void bakeWeighSpread(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    uint slot;
    if (k >= params.count || !slotOf(k, slot)) {
        return;
    }
    const uint n = gathered[slot + 3];
    if (n < 2u) {
        return;
    }
    const uint others = gathered[slot] - weighFixed(weights[k]);
    weights[k] = sqrt(float(others) / (kWeighScale * float(n - 1u)));
}
