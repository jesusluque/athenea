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
module bake_cache;

struct CacheParams {
    uint  count;          ///< gaussians
    uint  coefficients;   ///< harmonics a half of the sums holds
    uint  side;           ///< cells an axis
    float cell;           ///< a cell's side, world units
    float minX;
    float minY;
    float minZ;
    uint  pad0;
};

StructuredBuffer<float4>   sums;      // 2C + 3 a gaussian (bake_resolve)
StructuredBuffer<float4>   rays;      // 3 a gaussian: point, surface normal, own facing
RWStructuredBuffer<uint>   gathered;  // 4 a cell of each of the six cubes: r, g, b in fixed point, gaussians
RWStructuredBuffer<float4> cells;     // a cell: its mean light, alpha 1 where known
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
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeCacheResolve(uint3 tid: SV_DispatchThreadID) {
    const uint cellsIn = 6u * params.side * params.side * params.side;
    if (tid.x >= cellsIn) {
        return;
    }
    const uint n = gathered[tid.x * 4 + 3];
    if (n == 0u) {
        cells[tid.x] = float4(0.0);
        return;
    }
    const float3 total = float3(float(gathered[tid.x * 4]), float(gathered[tid.x * 4 + 1]), float(gathered[tid.x * 4 + 2]));
    cells[tid.x] = float4(total / (kCacheScale * float(n)), 1.0);
}
