// Copyright (c) 2026 jesus luque.
//
// SUBSURFACE IN THE TRANSFER, BY DIFFUSION ON A GRID (research proposal 119,
// after VolS-GS, arXiv 2610.04007; reimplemented from the paper, no code
// taken).
//
// A part whose material scatters inside (`subsurface` > 0) has its transfer
// redone after the bake: the light a gaussian receives -- its transfer,
// direct half plus indirect half, which at albedo one is exactly the
// irradiance a unit of each sky harmonic delivers there -- is injected into
// a grid over the part, diffused through the medium the material describes,
// and what leaves the surface beside each gaussian replaces the share
// `subsurface` of its own diffuse answer. The transfer is linear in the
// light, so each harmonic is a solve of its own and the frame's product is
// unchanged: no value a gaussian more, nothing a frame more.
//
// The medium, per channel, from the material alone: the mean free path is
// `subsurface_radius` times its scale, the single-scattering albedo is
// inverted from the colour that comes back out by Chiang, Kutz and Burley's
// fit (2016) -- the one Cycles' random walk takes -- and the scattering is
// isotropic. Where a graph or a map gives the colour or the radius
// (StageMaterial::kSampleSubsurface) they are the part's mean, by area, of
// what the bake read back of the material at each gaussian (sssMediumSum,
// sssMedium); otherwise the stage's constants, which the host writes. Diffusion: D = 1 / (3 sigma_t), a Robin boundary of
// A = (1 + Fdr) / (1 - Fdr) at the material's index (Groenhuis' Fdr).
//
// The grid: `grid` cells a side over the part's box with two cells of
// margin; the cells the gaussians fall in are the surface, everything the
// margin reaches without crossing one is outside, and the rest -- the
// surface included -- is the medium. The solve is red-black SOR, every
// harmonic and channel at once (sixteen times three right-hand sides).
module mesh2splat_sss;

struct SssParams {
    uint   count;         ///< the part's gaussians (`ids`)
    uint   perRecord;     ///< floats a record
    uint   coefficients;  ///< harmonics a gaussian: 9 or 16
    uint   grid;          ///< cells a side
    float  weight;        ///< `subsurface`: the share of the diffuse that scatters inside
    float  boundary;      ///< A, the Robin boundary's factor
    float  omega;         ///< SOR's relaxation
    uint   parity;        ///< sssSweep: which of the red and black cells
    uint   zeroCount;     ///< sssZero: words
    uint   phase;         ///< sssOut: 2 sums the base colour by area, 0 what it would give (sssBalance), 1 writes it
    uint   partials;      ///< sssBalance: the groups' partial sums to fold
    uint   weightRead;    ///< sssMedium: the weight is the part's mean of what the material gave (medium[4])
};

StructuredBuffer<float>     records;   // the cloud's records (mesh2splat_gather)
StructuredBuffer<uint>      ids;       // the part's gaussians, as indices into `records`
RWStructuredBuffer<float>   direct;    // the part's direct halves, `coefficients` a gaussian
RWStructuredBuffer<float>   bounced;   // the part's indirect halves, 3 x `coefficients` a gaussian
RWStructuredBuffer<uint>    box;       // six ordered keys: the part's min, then max
RWStructuredBuffer<float4>  frame;     // [0]: the grid's origin and cell size
RWStructuredBuffer<uint>    state;     // a cell: 0 not yet known, 1 surface, 2 outside
RWStructuredBuffer<int>     source;    // a cell: 3 x `coefficients` fixed-point sums of the light in
RWStructuredBuffer<uint>    hits;      // a cell: gaussians in it
RWStructuredBuffer<uint>    slant;     // a cell: the sum of its gaussians' |n|_1, fixed point (staircaseOf)
RWStructuredBuffer<float>   rhs;       // a cell: 3 x `coefficients`
RWStructuredBuffer<float>   fluence;   // a cell: 3 x `coefficients`, the unknowns
RWStructuredBuffer<uint>    counters;  // [0] cells changed (sssFlood); [1], [2] residual and source (sssResidual)
RWStructuredBuffer<uint>    zeroed;    // sssZero's target
RWStructuredBuffer<float>   partial;   // six floats a group of 64: what sssOut and sssExit sum
RWStructuredBuffer<float>   sums;      // [0..5] the gaussians' a E and a M, [6..11] the grid's in and out, [12..14] kappa, [16..19] a times base colour and a
// THE MEDIUM, per channel: [0] sigma_a (per unit length), [1] D, [2] the
// colour that comes back out, [3] the mean free path and the area it was
// averaged over (0: the stage's constants stood); [4].x the weight, the share
// of the diffuse that scatters inside (the material's constant, or the part's
// mean where a graph computes it), [4].y 1 where it was read back.
RWStructuredBuffer<float4>  medium;
StructuredBuffer<float4>    sssSampled;   // two a gaussian of the cloud (mesh2splat_bake's `sssSampled`)
ConstantBuffer<SssParams>   sss;

static const float kFixed = 1048576.0;   // 2^20: the source's fixed point

uint orderedKey(float f) {
    const uint k = asuint(f);
    return (k & 0x80000000u) != 0u ? ~k : (k | 0x80000000u);
}

float orderedValue(uint k) {
    return asfloat((k & 0x80000000u) != 0u ? (k & 0x7fffffffu) : ~k);
}

float3 positionOf(uint i) {
    const uint at = ids[i] * sss.perRecord;
    return float3(records[at], records[at + 1u], records[at + 2u]);
}

/// The gaussian's base colour (records 11-13), the albedo a frame multiplies
/// its body by.
float3 albedoOf(uint i) {
    const uint at = ids[i] * sss.perRecord;
    return float3(records[at + 11u], records[at + 12u], records[at + 13u]);
}

/// HOW MUCH MORE SURFACE THE GRID'S STAIRCASE HAS than the surface it
/// stands for: a plane of normal n crosses cells whose faces add up to
/// |n|_1 times its area (1 square on, sqrt 3 along a diagonal). The light
/// comes in through the true area and leaves through it; without this the
/// solve gave a fifth more than it was given. The normal is the gaussian's
/// thinnest axis (records: sizes at 4, the quaternion w x y z at 7).
float staircaseOf(uint i) {
    const uint at = ids[i] * sss.perRecord;
    const float3 size = float3(records[at + 4u], records[at + 5u], records[at + 6u]);
    const float4 q = normalize(float4(records[at + 8u], records[at + 9u], records[at + 10u], records[at + 7u]));
    float3 axis = size.x <= size.y && size.x <= size.z ? float3(1, 0, 0)
                : (size.y <= size.z ? float3(0, 1, 0) : float3(0, 0, 1));
    const float3 t = 2.0 * cross(q.xyz, axis);
    const float3 n = axis + q.w * t + cross(q.xyz, t);
    return clamp(abs(n.x) + abs(n.y) + abs(n.z), 1.0, 1.7320508);
}

/// A gaussian's share of the surface, up to a constant the ratio drops:
/// the product of its two wide sizes.
float areaOf(uint i) {
    const uint at = ids[i] * sss.perRecord;
    const float3 size = float3(records[at + 4u], records[at + 5u], records[at + 6u]);
    const float thin = min(size.x, min(size.y, size.z));
    return size.x * size.y * size.z / max(thin, 1e-12);
}

groupshared float gSum[64 * 6];

/// The group's six sums into `partial` (64 threads a group).
void groupSums(uint local, uint group, float v[6]) {
    [unroll] for (uint q = 0; q < 6u; ++q) gSum[local * 6u + q] = v[q];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1) {
        if (local < stride) {
            [unroll] for (uint q = 0; q < 6u; ++q) gSum[local * 6u + q] += gSum[(local + stride) * 6u + q];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (local == 0u) {
        [unroll] for (uint q = 0; q < 6u; ++q) partial[group * 6u + q] = gSum[q];
    }
}

uint3 cellOf(float3 p) {
    const float4 f = frame[0];
    const int3 c = int3(floor((p - f.xyz) / f.w));
    return uint3(clamp(c, int3(0), int3(int(sss.grid) - 1)));
}

uint cellIndex(uint3 c) {
    return (c.z * sss.grid + c.y) * sss.grid + c.x;
}

uint cells() {
    return sss.grid * sss.grid * sss.grid;
}

/// Whether the cell `step` away from `c` is outside (the grid's edge is).
bool outsideAt(uint3 c, int3 step) {
    const int3 n = int3(c) + step;
    if (any(n < int3(0)) || any(n >= int3(int(sss.grid)))) {
        return true;
    }
    return state[cellIndex(uint3(n))] == 2u;
}

static const int3 kSteps[6] = { int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0),
                                int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1) };

/// The conductance a boundary face has, per channel: what leaves through it
/// is G phi, with G = h / (h / 2D + 2A).
float boundaryConductance(uint channel) {
    const float h = frame[0].w;
    const float d = medium[1][channel];
    return h / (h / (2.0 * d) + 2.0 * sss.boundary);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sssZero(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < sss.zeroCount) {
        zeroed[tid.x] = 0u;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void sssBoxInit(uint3 tid: SV_DispatchThreadID) {
    [unroll] for (uint a = 0; a < 3u; ++a) {
        box[a] = 0xffffffffu;
        box[3u + a] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sssBox(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= sss.count) {
        return;
    }
    const float3 p = positionOf(tid.x);
    [unroll] for (uint a = 0; a < 3u; ++a) {
        InterlockedMin(box[a], orderedKey(p[a]));
        InterlockedMax(box[3u + a], orderedKey(p[a]));
    }
}

/// The grid over the box: a cube of `grid` cells, two of them margin.
[shader("compute")]
[numthreads(1, 1, 1)]
void sssFrame(uint3 tid: SV_DispatchThreadID) {
    const float3 lo = float3(orderedValue(box[0]), orderedValue(box[1]), orderedValue(box[2]));
    const float3 hi = float3(orderedValue(box[3]), orderedValue(box[4]), orderedValue(box[5]));
    const float extent = max(max(hi.x - lo.x, hi.y - lo.y), max(hi.z - lo.z, 1e-6));
    const float h = extent / float(sss.grid - 4u);
    const float3 centre = 0.5 * (lo + hi);
    frame[0] = float4(centre - 0.5 * h * float(sss.grid), h);
}

/// EVERY CELL A GAUSSIAN COVERS is surface, not only the one its centre is
/// in: where the camera does not look (a pawn's underside) the conversion
/// lays few, wide gaussians, and their centres alone left holes the outside
/// flooded in through, so the medium was a shell a cell thick -- and a
/// surface that clips a cell's corner between two samples leaves the same
/// gap. Its disc out to two sigma along the two wide axes, and every cell
/// whose centre is within 0.6 of a cell of that disc.
void markCovered(uint i, float3 p) {
    const uint at = ids[i] * sss.perRecord;
    const float3 size = float3(records[at + 4u], records[at + 5u], records[at + 6u]);
    const float h = frame[0].w;
    const float reach = 2.0 * max(size.x, max(size.y, size.z));
    const float4 q = normalize(float4(records[at + 8u], records[at + 9u], records[at + 10u], records[at + 7u]));
    const float3 axis = size.x <= size.y && size.x <= size.z ? float3(1, 0, 0)
                      : (size.y <= size.z ? float3(0, 1, 0) : float3(0, 0, 1));
    const float3 t = 2.0 * cross(q.xyz, axis);
    const float3 n = axis + q.w * t + cross(q.xyz, t);
    const int r = clamp(int(ceil(reach / h + 0.5)), 1, 6);
    const int3 c = int3(cellOf(p));
    for (int dz = -r; dz <= r; ++dz) {
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                const int3 o = c + int3(dx, dy, dz);
                if (any(o < int3(0)) || any(o >= int3(int(sss.grid)))) {
                    continue;
                }
                const float3 centre = frame[0].xyz + (float3(o) + 0.5) * h;
                const float3 d = centre - p;
                const float across = abs(dot(d, n));
                if (across <= 0.6 * h && length(d - dot(d, n) * n) <= reach + 0.6 * h) {
                    state[cellIndex(uint3(o))] = 1u;
                }
            }
        }
    }
}

/// The surface's cells, and the light each gaussian brings into its own.
[shader("compute")]
[numthreads(64, 1, 1)]
void sssInject(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= sss.count) {
        return;
    }
    const float3 p = positionOf(tid.x);
    const uint cell = cellIndex(cellOf(p));
    state[cell] = 1u;
    markCovered(tid.x, p);
    InterlockedAdd(hits[cell], 1u);
    InterlockedAdd(slant[cell], uint(staircaseOf(tid.x) * 65536.0));
    const uint k3 = sss.coefficients * 3u;
    for (uint k = 0; k < sss.coefficients; ++k) {
        const float d = direct[tid.x * sss.coefficients + k];
        [unroll] for (uint c = 0; c < 3u; ++c) {
            const float light = d + bounced[tid.x * k3 + k * 3u + c];
            InterlockedAdd(source[cell * k3 + k * 3u + c], int(clamp(light, -1000.0, 1000.0) * kFixed));
        }
    }
}

/// The grid's edge is outside where it is not surface.
[shader("compute")]
[numthreads(64, 1, 1)]
void sssSeed(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cells()) {
        return;
    }
    const uint g = sss.grid;
    const uint3 c = uint3(tid.x % g, (tid.x / g) % g, tid.x / (g * g));
    const bool edge = any(c == uint3(0u)) || any(c == uint3(g - 1u));
    if (edge && state[tid.x] == 0u) {
        state[tid.x] = 2u;
    }
}

/// Outside spreads through what is not surface; counters[0] says whether it did.
[shader("compute")]
[numthreads(64, 1, 1)]
void sssFlood(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cells() || state[tid.x] != 0u) {
        return;
    }
    const uint g = sss.grid;
    const uint3 c = uint3(tid.x % g, (tid.x / g) % g, tid.x / (g * g));
    [unroll] for (uint s = 0; s < 6u; ++s) {
        const int3 n = int3(c) + kSteps[s];
        if (all(n >= int3(0)) && all(n < int3(int(g))) && state[cellIndex(uint3(n))] == 2u) {
            state[tid.x] = 2u;
            InterlockedAdd(counters[0], 1u);
            return;
        }
    }
}

/// The right-hand side: the mean light of a surface cell's gaussians over
/// the faces it shows outside, E n h (the balance is per cell, divided by h).
[shader("compute")]
[numthreads(64, 1, 1)]
void sssRhs(uint3 tid: SV_DispatchThreadID) {
    const uint k3 = sss.coefficients * 3u;
    if (tid.x >= cells() * k3) {
        return;
    }
    const uint cell = tid.x / k3;
    if (state[cell] == 2u || hits[cell] == 0u) {
        rhs[tid.x] = 0.0;
        return;
    }
    const uint g = sss.grid;
    const uint3 c = uint3(cell % g, (cell / g) % g, cell / (g * g));
    uint faces = 0;
    [unroll] for (uint s = 0; s < 6u; ++s) {
        faces += outsideAt(c, kSteps[s]) ? 1u : 0u;
    }
    const float light = float(source[tid.x]) / kFixed / float(hits[cell]);
    const float stairs = float(slant[cell]) / 65536.0 / float(hits[cell]);
    rhs[tid.x] = light * float(max(faces, 1u)) * frame[0].w / max(stairs, 1.0);
}

/// A cell's balance, divided by h: (sigma_a h^2 + n_in D + n_out G) phi
/// - D sum(phi_in) = b. Returns the diagonal and the neighbours' sum.
void balance(uint cell, uint j, out float diagonal, out float neighbours) {
    const uint g = sss.grid;
    const uint k3 = sss.coefficients * 3u;
    const uint channel = j % 3u;
    const float h = frame[0].w;
    const float d = medium[1][channel];
    const float gOut = boundaryConductance(channel);
    const uint3 c = uint3(cell % g, (cell / g) % g, cell / (g * g));
    diagonal = medium[0][channel] * h * h;
    neighbours = 0.0;
    [unroll] for (uint s = 0; s < 6u; ++s) {
        if (outsideAt(c, kSteps[s])) {
            diagonal += gOut;
        } else {
            diagonal += d;
            neighbours += d * fluence[cellIndex(uint3(int3(c) + kSteps[s])) * k3 + j];
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sssSweep(uint3 tid: SV_DispatchThreadID) {
    const uint k3 = sss.coefficients * 3u;
    if (tid.x >= cells() * k3) {
        return;
    }
    const uint cell = tid.x / k3;
    const uint g = sss.grid;
    const uint3 c = uint3(cell % g, (cell / g) % g, cell / (g * g));
    if (((c.x + c.y + c.z) & 1u) != sss.parity || state[cell] == 2u) {
        return;
    }
    const uint j = tid.x % k3;
    float diagonal, neighbours;
    balance(cell, j, diagonal, neighbours);
    const float solved = (rhs[tid.x] + neighbours) / diagonal;
    fluence[tid.x] = lerp(fluence[tid.x], solved, sss.omega);
}

/// How far the solve is from the balance, against the source: two sums in
/// fixed point, relative to the cell size (counters[1], counters[2]).
[shader("compute")]
[numthreads(64, 1, 1)]
void sssResidual(uint3 tid: SV_DispatchThreadID) {
    const uint k3 = sss.coefficients * 3u;
    if (tid.x >= cells() * k3) {
        return;
    }
    const uint cell = tid.x / k3;
    if (state[cell] == 2u) {
        return;
    }
    float diagonal, neighbours;
    balance(cell, tid.x % k3, diagonal, neighbours);
    const float h = frame[0].w;
    const float r = abs(rhs[tid.x] + neighbours - diagonal * fluence[tid.x]) / h;
    InterlockedAdd(counters[1], uint(min(r * 1000.0, 1e6)));
    InterlockedAdd(counters[2], uint(min(abs(rhs[tid.x]) / h * 1000.0, 1e6)));
}

/// Whether a medium cell shows a face outside: where light leaves.
bool exitCell(int3 c) {
    if (any(c < int3(0)) || any(c >= int3(int(sss.grid))) || state[cellIndex(uint3(c))] == 2u) {
        return false;
    }
    [unroll] for (uint s = 0; s < 6u; ++s) {
        if (outsideAt(uint3(c), kSteps[s])) {
            return true;
        }
    }
    return false;
}

/// THE SHARE THAT LEAVES WITHIN HALF A CELL OF WHERE IT ENTERED, per
/// channel. A scattering profile is sharply peaked: much of what enters
/// leaves close by, and a grid of cell h spreads that over a cell and more,
/// which washes out what the surface's own light carries -- the cavities, a
/// normal map's relief. That share stays with the gaussian's own light, and
/// the rest is the solve's. Burley's normalised profile (2015),
/// R(r) = (e^(-r/d) + e^(-r/3d)) / (8 pi d r), whose share within r is
/// 1 - e^(-r/d)/4 - 3 e^(-r/3d)/4, with d the mean free path over
/// s = 1.9 - A + 3.5 (A - 0.8)^2 (A the colour that comes back out), the
/// searchlight fit the host's inversion takes.
float3 nearShare(float h) {
    float3 share;
    [unroll] for (uint c = 0; c < 3u; ++c) {
        const float a = clamp(medium[2][c], 0.0, 1.0);
        const float s = 1.9 - a + 3.5 * (a - 0.8) * (a - 0.8);
        const float d = max(medium[3][c] / s, 1e-9);
        const float r = 0.5 * h;
        share[c] = saturate(1.0 - 0.25 * exp(-r / d) - 0.75 * exp(-r / (3.0 * d)));
    }
    return share;
}

/// What leaves beside each gaussian, M = |n|_1 G phi / h -- phi taken
/// trilinearly among the eight cell centres around it, over those that show
/// a face outside, so that neighbours do not step at the cells' edges -- at
/// albedo one (the frame multiplies the body by the gaussian's own colour),
/// replaces the share `weight` of its diffuse answer. The direct half is
/// grey, so the colour the medium gives goes into the indirect half, which
/// the frame takes with the same sky.
[shader("compute")]
[numthreads(64, 1, 1)]
void sssOut(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID) {
    float zero6[6] = { 0, 0, 0, 0, 0, 0 };
    if (tid.x >= sss.count) {
        if (sss.phase != 1u) groupSums(lid.x, gid.x, zero6);
        return;
    }
    const float4 f = frame[0];
    const float3 g = (positionOf(tid.x) - f.xyz) / f.w - 0.5;
    const int3 c0 = int3(floor(g));
    const float3 t = g - float3(c0);
    int3 corner[8];
    float weight[8];
    float total = 0.0;
    [unroll] for (uint q = 0; q < 8u; ++q) {
        const int3 o = int3(q & 1u, (q >> 1) & 1u, (q >> 2) & 1u);
        corner[q] = c0 + o;
        const float3 w3 = lerp(1.0 - t, t, float3(o));
        weight[q] = exitCell(corner[q]) ? w3.x * w3.y * w3.z + 1e-6 : 0.0;
        total += weight[q];
    }
    if (!(total > 0.0)) {
        // No exit cell among the eight: its own cell.
        corner[0] = int3(cellOf(positionOf(tid.x)));
        weight[0] = 1.0;
        total = 1.0;
        [unroll] for (uint q = 1; q < 8u; ++q) weight[q] = 0.0;
    }
    const uint k3 = sss.coefficients * 3u;
    const float share = saturate(medium[4].x);
    const float keep = 1.0 - share;
    const float stairs = staircaseOf(tid.x);
    // The frame multiplies the body by the gaussian's own colour (its base
    // colour, records 11-13), not by the medium's: what leaves is divided by
    // the part's mean of that colour (PHASE 2, sums 16-19), so a ketchup
    // whose subsurface colour is far from its base colour comes back as the
    // solve let it out, and a texture's veins still show over it -- the
    // light that leaves takes the colour where it leaves, as a walk takes
    // the albedo where it enters.
    const float3 albedo = max(albedoOf(tid.x), float3(1e-3));
    if (sss.phase == 2u) {
        const float a = areaOf(tid.x);
        float v[6] = { a * albedo.x, a * albedo.y, a * albedo.z, a, 0.0, 0.0 };
        groupSums(lid.x, gid.x, v);
        return;
    }
    float3 meanAlbedo = albedo;
    if (sums[19] > 0.0) {
        meanAlbedo = max(float3(sums[16], sums[17], sums[18]) / sums[19], float3(1e-3));
    }
    float3 leaves;
    [unroll] for (uint c = 0; c < 3u; ++c) {
        leaves[c] = stairs * boundaryConductance(c) / f.w / meanAlbedo[c] / total;
    }
    // PHASE 0: what it would give for the constant harmonic, and what it
    // received, each by its share of the surface (sssBalance sums them).
    if (sss.phase == 0u) {
        const float a = areaOf(tid.x);
        float v[6];
        [unroll] for (uint c = 0; c < 3u; ++c) {
            float phi = 0.0;
            [unroll] for (uint q = 0; q < 8u; ++q) {
                if (weight[q] > 0.0) {
                    phi += weight[q] * fluence[cellIndex(uint3(clamp(corner[q], int3(0), int3(int(sss.grid) - 1)))) * k3 + c];
                }
            }
            v[c] = a * (direct[tid.x * sss.coefficients] + bounced[tid.x * k3 + c]);
            v[3u + c] = a * leaves[c] * albedo[c] * phi;
        }
        groupSums(lid.x, gid.x, v);
        return;
    }
    const float3 near = nearShare(f.w);
    for (uint k = 0; k < sss.coefficients; ++k) {
        const float d = direct[tid.x * sss.coefficients + k];
        direct[tid.x * sss.coefficients + k] = keep * d;
        [unroll] for (uint c = 0; c < 3u; ++c) {
            float phi = 0.0;
            [unroll] for (uint q = 0; q < 8u; ++q) {
                if (weight[q] > 0.0) {
                    phi += weight[q] * fluence[cellIndex(uint3(clamp(corner[q], int3(0), int3(int(sss.grid) - 1)))) * k3 + k * 3u + c];
                }
            }
            const uint at = tid.x * k3 + k * 3u + c;
            const float own = d + bounced[at];
            bounced[at] = keep * bounced[at]
                        + share * (near[c] * own + (1.0 - near[c]) * sums[12u + c] * leaves[c] * phi);
        }
    }
}

/// THE GRID'S OWN BALANCE for the constant harmonic: what went in (the
/// right-hand side) and what left through its outside faces, per channel.
[shader("compute")]
[numthreads(64, 1, 1)]
void sssExit(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID) {
    float v[6] = { 0, 0, 0, 0, 0, 0 };
    if (tid.x < cells() && state[tid.x] != 2u) {
        const uint g = sss.grid;
        const uint3 c = uint3(tid.x % g, (tid.x / g) % g, tid.x / (g * g));
        uint faces = 0;
        [unroll] for (uint s = 0; s < 6u; ++s) faces += outsideAt(c, kSteps[s]) ? 1u : 0u;
        const uint k3 = sss.coefficients * 3u;
        [unroll] for (uint ch = 0; ch < 3u; ++ch) {
            v[ch] = rhs[tid.x * k3 + ch];
            v[3u + ch] = float(faces) * boundaryConductance(ch) * fluence[tid.x * k3 + ch];
        }
    }
    groupSums(lid.x, gid.x, v);
}

/// THE HAND-BACK MADE TO KEEP THE ENERGY. The grid's staircase is not the
/// surface: the cells that show faces outside, and the gaussians that read
/// them, do not count area alike, and handed back as it is the light that
/// left came to 1.44 of what the solve let out (a uniform sky, the pawn).
/// So what the gaussians give, by their share of the surface, is scaled to
/// be what the solve lets out of what they received: kappa = (out / in of
/// the grid, at most the medium's colour) x (sum a E) / (sum a M), per
/// channel. One thread folds the
/// partial sums; `zeroCount` says which block of `sums` they go to.
[shader("compute")]
[numthreads(1, 1, 1)]
void sssBalance(uint3 tid: SV_DispatchThreadID) {
    float total[6] = { 0, 0, 0, 0, 0, 0 };
    for (uint g = 0; g < sss.partials; ++g) {
        [unroll] for (uint q = 0; q < 6u; ++q) total[q] += partial[g * 6u + q];
    }
    const uint at = sss.zeroCount;
    [unroll] for (uint q = 0; q < 6u; ++q) sums[at + q] = total[q];
    if (at == 6u) {
        [unroll] for (uint c = 0; c < 3u; ++c) {
            // No more than the medium's colour: Chiang, Kutz and Burley
            // invert the colour so that a thick medium sends back that share
            // of what enters it, and diffusion, which does not hold where
            // absorption wins (a ketchup's green, albedo 0.006), lets out far
            // more near the boundary.
            const float ratio = min(sums[6u + c] != 0.0 ? sums[9u + c] / sums[6u + c] : 0.0, medium[2][c]);
            sums[12u + c] = sums[3u + c] != 0.0 ? ratio * sums[c] / sums[3u + c] : 1.0;
        }
    }
}

groupshared float gMedium[64 * 8];

/// THE MEDIUM FROM THE MATERIAL ITSELF (StageMaterial::kSampleSubsurface):
/// each gaussian's colour and mean free path as the bake read them back,
/// weighed by its share of the surface and by the share of its samples that
/// met a subsurface -- eight sums a group of 64 into `partial`, a*colour,
/// a*radius, a, and a times its share of the diffuse (the weight).
[shader("compute")]
[numthreads(64, 1, 1)]
void sssMediumSum(uint3 tid: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID) {
    float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (tid.x < sss.count) {
        const uint g = ids[tid.x];
        const float4 colour = sssSampled[g * 2u];
        const float4 radius = sssSampled[g * 2u + 1u];
        const float a = areaOf(tid.x) * colour.w;
        v[0] = a * colour.x;
        v[1] = a * colour.y;
        v[2] = a * colour.z;
        v[3] = a * radius.x;
        v[4] = a * radius.y;
        v[5] = a * radius.z;
        v[6] = a;
        v[7] = a * radius.w;
    }
    [unroll] for (uint q = 0; q < 8u; ++q) gMedium[lid.x * 8u + q] = v[q];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1) {
        if (lid.x < stride) {
            [unroll] for (uint q = 0; q < 8u; ++q) gMedium[lid.x * 8u + q] += gMedium[(lid.x + stride) * 8u + q];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid.x == 0u) {
        [unroll] for (uint q = 0; q < 8u; ++q) partial[gid.x * 8u + q] = gMedium[q];
    }
}

/// The part's means, and the medium they describe (the header's: Chiang,
/// Kutz and Burley's inversion, D = 1 / (3 sigma_t)), over the host's
/// constants. One thread folds the `partials` groups; a part none of whose
/// samples met a subsurface keeps the constants.
[shader("compute")]
[numthreads(1, 1, 1)]
void sssMedium(uint3 tid: SV_DispatchThreadID) {
    float total[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint g = 0; g < sss.partials; ++g) {
        [unroll] for (uint q = 0; q < 8u; ++q) total[q] += partial[g * 8u + q];
    }
    if (!(total[6] > 0.0)) {
        return;
    }
    float4 sigmaA = float4(0.0);
    float4 diffusion = float4(1.0);
    float4 colour = float4(1.0);
    float3 radius = float3(total[3], total[4], total[5]) / total[6];
    [unroll] for (uint c = 0; c < 3u; ++c) {
        const float a = clamp(total[c] / total[6], 0.001, 0.999);
        const float alpha = 1.0 - exp(a * (-5.09406 + a * (2.61188 - a * 4.31805)));
        const float s = 1.9 - a + 3.5 * (a - 0.8) * (a - 0.8);
        const float sigmaT = 1.0 / max(radius[c] * s, 1e-9);
        sigmaA[c] = (1.0 - alpha) * sigmaT;
        diffusion[c] = 1.0 / (3.0 * sigmaT);
        colour[c] = a;
    }
    medium[0] = sigmaA;
    medium[1] = diffusion;
    medium[2] = colour;
    medium[3] = float4(radius, total[6]);
    if (sss.weightRead != 0u) {
        medium[4] = float4(saturate(total[7] / total[6]), 1.0, 0.0, 0.0);
    }
}
