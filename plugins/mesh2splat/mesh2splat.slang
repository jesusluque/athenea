// Copyright (c) 2026 jesus luque.
//
// Derived from the conversion in mesh2splat
// (https://github.com/electronicarts/mesh2splat), ported to Slang from its
// OpenGL pipeline into one compute kernel. The algorithm is theirs; what
// this file changes is set out below. mesh2splat's copyright notice and
// licence, verbatim from its LICENSE.txt, cover the code derived from it:
//
//   Copyright (c) 2025 Electronic Arts Inc. All rights reserved.
//
//   Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
//
//   1.  Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
//   2.  Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
//   3.  Neither the name of Electronic Arts, Inc. ("EA") nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
//   4.  EA’s marks or logos, including SEED logos, are distributed with this software solely for demonstration purposes and may not be displayed or shared other than as part of a redistribution of this software, provided they are redistributed without modification.  No other rights are provided for the use of these marks and logos, other than for their intended demonstration purposes.
//
//   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// WHAT THEIR PIPELINE DOES, AND WHAT THIS ONE DOES INSTEAD
//
// Theirs is a geometry shader and a fragment shader. The geometry shader takes
// a triangle, picks the axis its normal points along most, projects it onto
// that plane, and works out the Jacobian of the map from texture coordinates
// to space -- `J = V (UV)^-1`. From the Jacobian come the local frame and two
// of the three sizes: a gaussian is as wide as a texel is, measured in the
// world. The fragment shader then runs once per texel the projected triangle
// covers, samples the maps there, and appends a gaussian to a buffer with an
// atomic counter.
//
// There is no rasteriser here, so the fragments are walked: one thread a
// triangle, over the cells of the projection grid its bounding box covers.
// That is the same set of samples the rasteriser would have produced, at the
// same density -- `resolution` cells across the model's longest side is their
// render target's resolution -- and it keeps the atomic append, which is what
// makes the order of the output nobody's business.
//
// WHAT IS NOT THEIRS: transmission. Their fragment shader samples albedo,
// normal and metallic-roughness. A glass material (`transmission = 1`) would
// come out of it as an opaque white gaussian, so `transmission` and
// `transmissionColour` are taken here as a material constant, and the opacity
// and colour of every gaussian on that mesh answer to them. A gaussian tints;
// it does not refract, and the two are not the same thing.

/// Must match `Mesh2SplatUniforms` in Mesh2Splat.cpp exactly.
struct M2sParams {
    uint  triangles;
    uint  meshWidth;      // the mesh image: 6 float4 an entry, row major
    uint  meshStride;
    uint  recordPixels;   // float4 a splat: 4, 6 with the PBR channels, 9 with the joints (and 3 more displaced)

    uint  dstWidth;       // where the records go
    uint  dstHeight;
    uint  dstStride;
    uint  maxSplats;

    float4 boundsMin;     // the box the density is measured over: the model's, or the mesh's own
    float4 boundsExtent;  // its size, and w its longest side (read where cellByLongest is set)

    uint  resolution;     // cells across that box
    uint  maxCells;       // most cells one triangle may walk
    float sigmaX;         // 0.65 in their shader
    float sigmaY;

    float flatness;       // the third size: their log(1e-7)
    float opacity;
    float transmission;   // ours: 1 - this is what a gaussian keeps
    uint  useNormalMap;

    float4 materialColour;    // multiplied into the albedo; w unused
    float4 transmissionColour;   // w: how much of the material's colour the transmission keeps

    uint  countWidth;     // the per-triangle cell counts, one uint a triangle
    float metallic;       // the material's own, multiplied into the map where there is one
    float roughness;
    uint  countStride;

    uint  hasAlbedo;
    uint  albedoWidth;
    uint  albedoHeight;
    uint  albedoStride;

    uint  hasNormal;
    uint  normalWidth;
    uint  normalHeight;
    uint  normalStride;

    uint  hasMetallicRoughness;
    uint  mrWidth;
    uint  mrHeight;
    uint  mrStride;

    uint  hasInfluences;  // the joints a corner is carried by, same shape as the mesh
    uint  opacityChannel; // 0 none, else the cut-out's channel: 1 r, 2 g, 3 b, 4 a
    uint  opacityWidth;
    uint  opacityHeight;

    uint  opacityStride;
    float opacityCut;
    uint  hasUv2;         // the Texcoord2 picture is there: the mesh's second set of coordinates
    uint  albedoUv2;      // which maps read by it (1) rather than by the mesh picture's own (0)

    uint  normalUv2;
    uint  mrUv2;
    uint  opacityUv2;
    uint  firstTriangle;  // triangles before this are not this run's: a mesh converted in slices

    // THE CELL, BOUNDED IN THE WORLD. A cell is `range / resolution` of the
    // world; these hold it between two sizes in world units (0: no bound),
    // and `cellByLongest` measures every triangle against the box's longest
    // side rather than the wider of its projection's two ranges, so a mesh
    // has one cell whichever way its triangles face.
    float cellMin;
    float cellMax;
    uint  cellByLongest;
    float glassOpacity;   // what a fully transmitting solid still covers

    // A HEIGHT ALONG THE NORMAL (m2sRelief says what it does).
    uint  displaceChannel;   // 0: no map, the bias alone; else 1 r, 2 g, 3 b, 4 a
    uint  displaceWidth;
    uint  displaceHeight;
    uint  displaceStride;

    float displaceScale;     // texel * scale + bias, in world units
    float displaceBias;
    uint  displaceRefine;    // 0: no displacement; else the most gaussians a cell along each axis
    uint  displaceUv2;

    // FEWER GAUSSIANS WHERE THE SURFACE IS THE SAME (m2sWalkBlocks).
    float simplify;          // 0: every cell; else how far a block's cells may differ and still be one
    uint  simplifyLevels;    // the largest block is 2^this cells a side
    // WHAT AN OPACITY SAYS (m2sCoverageAlpha says why).
    uint  opacityBinary;     // 1: the cut-out is a threshold, and above it the surface is whole
    uint  coverage;          // 1: opacities are the surface's coverage; 0: each gaussian's own

    // THE LIGHT THE SURFACE GIVES OFF (m2sEmissionAt): the colour, times the
    // Emission picture where there is one, written in an entry of its own.
    uint  hasEmission;       // the Emission picture is there
    uint  emissionWidth;
    uint  emissionHeight;
    uint  emissionStride;

    float4 emissionColour;   // linear radiance, unbounded; multiplied into the map

    uint  emissionEntry;     // 0: not written; else the entry of a record it goes in
    uint  emissionChannel;   // 0: the map's rgb; else one channel, 1 r, 2 g, 3 b, 4 a, as grey
    uint  emissionUv2;
    uint  emissionPad;

    // THE GLASS AND THE MATERIAL'S OWN COVERAGE (m2sGlassCovers, m2sCoverageAlpha).
    uint  thinWall;          // 1: a glass that is a sheet, which covers what it reflects (m2sGlassCovers)
    float ior;               // the sheet's index
    float materialOpacity;   // the material's own coverage, multiplied into `opacity`
    uint  coveragePad;

    // WHAT THE MATERIAL LAYERS OVER ITS BASE, four entries of their own
    // after everything else: constants of the material.
    float4 specular;         // colour, weight
    float4 coat;             // weight, roughness, index, the specular's index
    float4 sheen;            // colour (times its weight), roughness
    uint  lobesEntry;        // 0: not written; else the first of the four
    float coatDarkening;     // the fourth: (coat darkening, 0, 0, 0)
    float normalSpread;      // m2sSpread: 0 the material's roughness as it is
    uint  curvatureEntry;    // 0: not written; else the entry of the shape operator (m2sShape)

    // MAPS ON THE LAYERS (task TX, m2sLayersAt): up to three, each read for
    // one input in place of its constant. Target 1 specular weight, 2
    // specular colour, 3 coat weight, 4 coat roughness, 5 sheen colour, 6
    // sheen weight, 7 sheen roughness, 0 none.
    uint4 layerTarget;
    uint4 layerChannel;
    uint4 layerUv2;
    uint4 layerWidth;
    uint4 layerHeight;
    uint4 layerStride;
    // The sheen's weight alone, then its colour alone: one float4, since a
    // float3 after a float is aligned to sixteen on Metal (560 bytes, not 544).
    float4 sheenAlone;

    // WHERE THE SURFACE STOPS OR FOLDS (m2sHoldEdges): the Edges clip, and
    // how many of its sizes a gaussian may reach across a hard edge.
    uint  hasEdges;
    float edgeReach;
    // WHERE ON THE MESH IT STANDS (m2sWrite): 0 not written; else the entry.
    uint  sourceEntry;
    float floorKeep;         // the share of sub-cell triangles that keep their one gaussian (m2sFloorKept)

    // WHAT THE SURFACE ASKS OF THE DENSITY (m2sMeasure): with `measure` set,
    // a run that counts also writes, into the counters past the eighth, how
    // its triangles turn under a cell and how fine and how busy its albedo
    // is there. The host hands those to `mesh2splat_cells`, which decides
    // whether the piece walks a finer cell.
    uint  measure;           // 1: m2sMeasure runs after the count
    float detailFloor;       // the albedo's spread across a cell (sqrt luminance) that counts as detail
    uint  measurePad0;
    uint  measurePad1;

    // FIBRES (m2sFibreEmit): the mesh is curve segments, (a, b, b) a triangle,
    // with the widths in the second set of coordinates.
    uint  fibre;             // 1: the triangles are a curve's segments
    uint  fibrePerSegment;   // gaussians a segment, spaced evenly along it
    float fibreAxial;        // sigma along the fibre, over that spacing
    float fibreOpacity;      // each one's peak; sigma across is width / (this sqrt(2 pi))
    float fibreScale;        // the widths' unit in the world
    uint  fibrePad0;
    uint  fibrePad1;
    uint  fibrePad2;
};

StructuredBuffer<float4>   mesh;        // per triangle: (position, u) and (normal, v), three corners
StructuredBuffer<float4>   albedo;
StructuredBuffer<float4>   normalMap;
StructuredBuffer<float4>   metallicRoughness;
StructuredBuffer<float4>   opacityMask; // a cut-out, read on one channel
StructuredBuffer<float4>   influences;  // 2 entries a corner: (joint, weight) twice
RWStructuredBuffer<uint>   counters;    // [wanted, written, degenerate, dropped, done: first triangle the budget cut,
                                        //  capped, -, -, then the measures: m2sMeasure]
RWStructuredBuffer<uint>   cellCounts;  // a triangle's covered cells, then where they start
RWStructuredBuffer<float4> records;     // the output plane
StructuredBuffer<float4>   texcoord2;   // the mesh picture's shape: (u2, v2) a corner, where there is a second set
StructuredBuffer<float4>   heightMap;   // the displacement, read on one channel
StructuredBuffer<float4>   emissionMap; // what the surface gives off, rgb or one channel
StructuredBuffer<float4>   layerMap0;   // the maps on the layers, where there are any (m2sLayersAt)
StructuredBuffer<float4>   layerMap1;
StructuredBuffer<float4>   layerMap2;
StructuredBuffer<float4>   edgeFlags;   // the mesh picture's shape: a triangle's hard edges, in its first entry
ConstantBuffer<M2sParams>  params;

/// HOW MANY WORDS THE COUNTERS ARE, and where the measures lie in them
/// (m2sMeasure): two histograms of kMeasureBins half-octave bins each, then
/// two sums. Must match Mesh2Splat.cpp.
static const uint kCounterWords = 64;
static const uint kMeasureBins = 24;
static const uint kCurvatureAt = 8;    // the normal's turn across a cell, by area
static const uint kTexelAt = 32;       // the albedo's texel against the cell, where the albedo is busy, by area
static const uint kWeightAt = 56;      // every triangle measured, by area
static const uint kDetailAt = 57;      // those whose albedo moves across a cell, by area

/// The counters start a render, and a buffer the host handed over holds
/// whatever it held before. Cleared in a dispatch of its own so that no thread
/// of the one that counts has to race the clear.
[shader("compute")]
[numthreads(1, 1, 1)]
void m2sClear(uint3 tid: SV_DispatchThreadID) {
    if (tid.x != 0) {
        return;
    }
    counters[0] = 0;
    counters[1] = 0;
    counters[2] = 0;
    counters[3] = 0;
    counters[4] = params.triangles;
    counters[5] = 0;   // cells the relief would have split finer than displaceRefine allows   // every triangle fits until the scan says which did not
    for (uint k = 6; k < kCounterWords; ++k) {
        counters[k] = 0;   // the measures (m2sMeasure), and what is unused
    }
}

/// Where one component of a record lands. A record is several entries long
/// and the row it starts on may not have room for all of them, so each is
/// addressed on its own rather than assuming they sit together.
uint recordAt(uint slot, uint component) {
    const uint entry = slot * params.recordPixels + component;
    const uint x = entry % params.dstWidth;
    const uint y = entry / params.dstWidth;
    return y * params.dstStride + x;
}

/// A triangle's entry in the cell-count picture. Four to a pixel, addressed
/// the way every other picture here is.
uint countAt(uint triangle) {
    const uint pixel = triangle / 4;
    const uint x = pixel % max(params.countWidth, 1u);
    const uint y = pixel / max(params.countWidth, 1u);
    return (y * params.countStride + x) * 4 + (triangle % 4);
}

float4 meshEntry(uint index) {
    const uint x = index % params.meshWidth;
    const uint y = index / params.meshWidth;
    return mesh[y * params.meshStride + x];
}

/// The joints picture is the mesh picture's shape, entry for entry, which is
/// what saves it a second set of dimensions.
float4 influenceEntry(uint index) {
    const uint x = index % params.meshWidth;
    const uint y = index / params.meshWidth;
    return influences[y * params.meshStride + x];
}

/// The second set of texture coordinates, the mesh picture's shape as well.
float2 texcoord2Entry(uint index) {
    const uint x = index % params.meshWidth;
    const uint y = index / params.meshWidth;
    return texcoord2[y * params.meshStride + x].xy;
}

/// An entry of the Edges clip, which has the mesh picture's shape: six a
/// triangle -- how many lines it was told and its own hard edges' bits,
/// then up to five lines (mesh2splat_edges).
float4 edgeEntry(uint index) {
    const uint x = index % params.meshWidth;
    const uint y = index / params.meshWidth;
    return edgeFlags[y * params.meshStride + x];
}

/// THE JOINTS A GAUSSIAN IS CARRIED BY: the barycentric blend of the three
/// corners', which is what interpolating the skin means.
///
/// Twelve pairs go in and four come out, because four is what the cloud
/// carries: a joint already there gains the weight, an empty slot takes it,
/// and otherwise it displaces the lightest. The four are renormalised, so a
/// gaussian is carried entirely however its triangle was authored.
///
/// AND HOW THOSE WEIGHTS CHANGE ACROSS IT, which a skinner needs for the
/// frame: the posed map is `sum_k w_k(p) X_k p`, and its Jacobian has a term
/// `sum_k (X_k p) grad w_k^T` that the blend of the joints' linear parts
/// leaves out. A joint's raw weight `sum_c w_ck lambda_c` is linear on the
/// triangle, with the gradient `sum_c w_ck grad lambda_c`; the weight the
/// cloud keeps is that over the four kept ones' sum, so its gradient is the
/// quotient rule's, `(grad w~_k - w_k sum_i grad w~_i) / W` -- exact at the
/// point, not constant across the triangle. Once the four are chosen, each
/// one's weight is the whole of its blend (a joint displaced and taken back
/// would otherwise keep only what it gained after), so weight and gradient
/// are of one function. The gradients are in the mesh's space, tangent to
/// the triangle; they sum to zero.
void blendInfluences(const M2sTriangle t, uint triangle, float3 bary, out float4 joints, out float4 weights,
                     out float3 gradients[4]) {
    joints = float4(0.0);
    weights = float4(0.0);
    for (uint k = 0; k < 4; ++k) {
        gradients[k] = float3(0.0);
    }
    float2 pairs[3][4];
    for (uint corner = 0; corner < 3; ++corner) {
        const uint at = triangle * 6 + corner * 2;
        const float4 low = influenceEntry(at);
        const float4 high = influenceEntry(at + 1);
        pairs[corner][0] = low.xy;
        pairs[corner][1] = low.zw;
        pairs[corner][2] = high.xy;
        pairs[corner][3] = high.zw;
    }
    for (uint corner = 0; corner < 3; ++corner) {
        for (uint i = 0; i < 4; ++i) {
            const float weight = pairs[corner][i].y * bary[corner];
            if (!(weight > 0.0)) {
                continue;
            }
            const float joint = pairs[corner][i].x;
            bool placed = false;
            for (uint slot = 0; slot < 4; ++slot) {
                if (weights[slot] > 0.0 && joints[slot] == joint) {
                    weights[slot] += weight;
                    placed = true;
                    break;
                }
            }
            if (placed) {
                continue;
            }
            uint lightest = 0;
            for (uint slot = 1; slot < 4; ++slot) {
                if (weights[slot] < weights[lightest]) {
                    lightest = slot;
                }
            }
            if (weight > weights[lightest]) {
                joints[lightest] = joint;
                weights[lightest] = weight;
            }
        }
    }

    // The barycentric coordinates' gradients in the triangle's plane:
    // `grad lambda_b = (e2 x n) / |n|^2`, `grad lambda_c = (n x e1) / |n|^2`,
    // and lambda_a's minus both.
    const float3 e1 = t.b - t.a;
    const float3 e2 = t.c - t.a;
    const float3 n = cross(e1, e2);
    const float area = dot(n, n);
    float3 gradLambda[3];
    gradLambda[1] = area > 1.0e-30 ? cross(e2, n) / area : float3(0.0);
    gradLambda[2] = area > 1.0e-30 ? cross(n, e1) / area : float3(0.0);
    gradLambda[0] = -(gradLambda[1] + gradLambda[2]);

    float3 raw[4];
    float3 rawSum = float3(0.0);
    for (uint slot = 0; slot < 4; ++slot) {
        raw[slot] = float3(0.0);
        if (!(weights[slot] > 0.0)) {
            continue;
        }
        float whole = 0.0;
        for (uint corner = 0; corner < 3; ++corner) {
            for (uint i = 0; i < 4; ++i) {
                if (pairs[corner][i].x == joints[slot] && pairs[corner][i].y > 0.0) {
                    whole += pairs[corner][i].y * bary[corner];
                    raw[slot] += gradLambda[corner] * pairs[corner][i].y;
                }
            }
        }
        weights[slot] = whole;
        rawSum += raw[slot];
    }
    const float sum = weights.x + weights.y + weights.z + weights.w;
    if (!(sum > 0.0)) {
        weights = float4(1.0, 0.0, 0.0, 0.0);
        return;
    }
    weights = weights / sum;
    for (uint slot = 0; slot < 4; ++slot) {
        if (weights[slot] > 0.0) {
            gradients[slot] = (raw[slot] - rawSum * weights[slot]) / sum;
        }
    }
}

/// Two numbers as halves in one word, the lower first: packing.slang's
/// `packHalves`, written out here since the plugin imports nothing of the
/// engine's. Held inside half's range, so a weight that turns over within
/// a few millionths of a unit stays a steep gradient and not an infinity.
uint m2sPackHalves(float2 v) {
    const float2 held = clamp(v, float2(-65504.0), float2(65504.0));
    return f32tof16(held.x) | (f32tof16(held.y) << 16);
}

/// A texture, wrapped, sampled as the four texels around the point. Row 0 is
/// v = 0: the host writes these images bottom row first, as every image this
/// engine carries is.
float4 sampleWrapped(StructuredBuffer<float4> texture, uint width, uint height, uint stride, float2 uv) {
    if (width == 0 || height == 0) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    const float2 wrapped = uv - floor(uv);
    const float x = wrapped.x * float(width) - 0.5;
    const float y = wrapped.y * float(height) - 0.5;
    const int x0 = int(floor(x));
    const int y0 = int(floor(y));
    const float fx = x - float(x0);
    const float fy = y - float(y0);
    const uint x1 = uint((x0 + 1 + int(width)) % int(width));
    const uint y1 = uint((y0 + 1 + int(height)) % int(height));
    const uint xa = uint((x0 + int(width)) % int(width));
    const uint ya = uint((y0 + int(height)) % int(height));
    const float4 c00 = texture[ya * stride + xa];
    const float4 c10 = texture[ya * stride + x1];
    const float4 c01 = texture[y1 * stride + xa];
    const float4 c11 = texture[y1 * stride + x1];
    return lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
}

/// The rotation of a frame, as a quaternion in w, x, y, z -- the order the
/// records carry and the engine's decode expects.
float4 quaternionOfFrame(float3 x, float3 y, float3 z) {
    const float trace = x.x + y.y + z.z;
    float4 q;
    if (trace > 0.0) {
        const float s = sqrt(trace + 1.0) * 2.0;
        q = float4(0.25 * s, (y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s);
    } else if (x.x > y.y && x.x > z.z) {
        const float s = sqrt(1.0 + x.x - y.y - z.z) * 2.0;
        q = float4((y.z - z.y) / s, 0.25 * s, (y.x + x.y) / s, (z.x + x.z) / s);
    } else if (y.y > z.z) {
        const float s = sqrt(1.0 + y.y - x.x - z.z) * 2.0;
        q = float4((z.x - x.z) / s, (y.x + x.y) / s, 0.25 * s, (z.y + y.z) / s);
    } else {
        const float s = sqrt(1.0 + z.z - x.x - y.y) * 2.0;
        q = float4((x.y - y.x) / s, (z.x + x.z) / s, (z.y + y.z) / s, 0.25 * s);
    }
    const float length2 = dot(q, q);
    return length2 > 1.0e-20 ? q / sqrt(length2) : float4(1.0, 0.0, 0.0, 0.0);
}

/// Which pair of axes a triangle is walked in: the two the normal points
/// along least, which is their triplanar choice written as a lookup.
uint2 projectionAxes(float3 normal) {
    const float3 a = abs(normal);
    if (a.x >= a.y && a.x >= a.z) {
        return uint2(1, 2);   // x dominant: walk y and z
    }
    if (a.y >= a.z) {
        return uint2(0, 2);
    }
    return uint2(0, 1);
}

float axisOf(float3 v, uint axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

/// A point in the plane it is drawn in: relative to the model's box, over the
/// wider of that plane's two ranges, which is their `orthogonalUvs`.
float2 orthogonalUv(float3 p, uint2 axes, float range) {
    return float2((axisOf(p, axes.x) - axisOf(params.boundsMin.xyz, axes.x)) / range,
                  (axisOf(p, axes.y) - axisOf(params.boundsMin.xyz, axes.y)) / range);
}
/// EVERYTHING A TRIANGLE DECIDES FOR EVERY GAUSSIAN THAT STANDS ON IT,
/// worked out in one place so that the pass that counts and the pass that
/// writes cannot disagree about a single bit.
///
/// Why there are two passes at all: the slot used to be taken with
/// `InterlockedAdd`, and this file said so -- "the order of the output is
/// nobody's business". Two runs over the same mesh gave the same gaussians in
/// a different order, so "gaussian `i` is the same gaussian" was false before
/// any animation was in the picture. Counting first and then writing at
/// `where this triangle starts + k` makes the order the mesh's own, which is
/// what lets a gaussian be followed from one frame to the next -- and it is
/// also what makes a budget too small keep the *first* splats rather than
/// whichever ones won a race.
struct M2sTriangle {
    bool   valid;          ///< a plane, and a Jacobian over its projection
    float4 p0, n0, p1, n1, p2, n2;
    float2 t0, t1, t2;     ///< the second set of texture coordinates, zero without one
    float3 a, b, c;
    float3 geometric;
    float3 tangent;
    float3 scale;
    float2 oa;
    float2 edge1, edge2;
    float  inverseTwice;
    float  cell;
    float  cellWorld;      ///< the cell, in the world's units
    int2   first;
    uint2  span;
    uint   cells;          ///< walked, after the per-triangle bound
    uint   beyond;         ///< what that bound left out
};

M2sTriangle m2sTriangleOf(uint triangle) {
    M2sTriangle t;
    t.valid = false;
    t.beyond = 0;
    t.cells = 0;
    t.span = uint2(1, 1);
    t.first = int2(0, 0);
    t.cell = 1.0;
    t.cellWorld = 1.0;
    t.oa = float2(0.0);
    t.edge1 = float2(0.0);
    t.edge2 = float2(0.0);
    t.inverseTwice = 0.0;
    t.geometric = float3(0.0, 0.0, 1.0);
    t.tangent = float3(1.0, 0.0, 0.0);
    t.scale = float3(0.0);

    const uint base = triangle * 6;
    t.p0 = meshEntry(base + 0);
    t.n0 = meshEntry(base + 1);
    t.p1 = meshEntry(base + 2);
    t.n1 = meshEntry(base + 3);
    t.p2 = meshEntry(base + 4);
    t.n2 = meshEntry(base + 5);
    t.t0 = float2(0.0);
    t.t1 = float2(0.0);
    t.t2 = float2(0.0);
    if (params.hasUv2 != 0) {
        t.t0 = texcoord2Entry(base + 0);
        t.t1 = texcoord2Entry(base + 2);
        t.t2 = texcoord2Entry(base + 4);
    }

    t.a = t.p0.xyz;
    t.b = t.p1.xyz;
    t.c = t.p2.xyz;
    const float3 e1 = t.b - t.a;
    const float3 e2 = t.c - t.a;
    const float3 crossed = cross(e1, e2);
    const float area2 = length(crossed);
    if (!(area2 > 1.0e-20)) {
        return t;   // no plane, no frame, nothing to place
    }
    t.geometric = crossed / area2;

    // THE PLANE THE TRIANGLE IS DRAWN IN, which is their triplanar choice:
    // the two axes its normal points along least, the position in them taken
    // relative to the model's box and divided by the wider of the two ranges.
    // That is their `orthogonalUvs`, and it is what their render target
    // rasterises -- so a cell of it is `range / resolution` of the world.
    const uint2 axes = projectionAxes(t.geometric);
    const float rangeU = axisOf(params.boundsExtent.xyz, axes.x);
    const float rangeV = axisOf(params.boundsExtent.xyz, axes.y);
    // Their range is the wider of the plane's two, which makes a cell depend
    // on which way the triangle faces: on a car 0.77 wide, 1.92 long and
    // 0.60 tall, a panel facing forward walked a cell 2.5 times finer than
    // the hood. `cellByLongest` measures every triangle against the box's
    // longest side instead, so a mesh has one cell.
    const float range = params.cellByLongest != 0 ? max(params.boundsExtent.w, 1.0e-20)
                                                  : max(max(rangeU, rangeV), 1.0e-20);
    t.oa = orthogonalUv(t.a, axes, range);
    const float2 ob = orthogonalUv(t.b, axes, range);
    const float2 oc = orthogonalUv(t.c, axes, range);

    // The Jacobian of THAT map to space -- `J = V (O)^-1`, their
    // `computeUv3DJacobian` over `orthogonalUvs` and not over the texture's
    // coordinates. Its columns are how far a step of one unit of the
    // projection moves in the world; a step of one cell is that over the
    // resolution, and a gaussian is `sigma` of one cell.
    const float2 duv1 = ob - t.oa;
    const float2 duv2 = oc - t.oa;
    const float determinant = duv1.x * duv2.y - duv2.x * duv1.y;
    if (!(abs(determinant) > 1.0e-24)) {
        return t;   // edge on to its own projection: no cell of it is covered
    }
    const float inverse = 1.0 / determinant;
    const float3 ju = (e1 * duv2.y - e2 * duv1.y) * inverse;
    const float3 jv = (e2 * duv1.x - e1 * duv2.x) * inverse;
    float perCell = 1.0 / float(max(params.resolution, 1u));
    // Bounded in the world: a cell finer than `cellMin` or coarser than
    // `cellMax` is brought to the bound. Only where a bound bites is perCell
    // recomputed, so an unbounded run keeps `1 / resolution` exactly and its
    // cell centres where they were.
    {
        const float cellWorld = range * perCell;
        const float bounded = min(max(cellWorld, params.cellMin > 0.0 ? params.cellMin : 0.0),
                                  params.cellMax > 0.0 ? params.cellMax : 3.4e38);
        if (bounded != cellWorld) {
            perCell = bounded / range;
        }
    }
    // A GAUSSIAN CANNOT BE BIGGER THAN THE TRIANGLE IT STANDS ON. The
    // Jacobian's columns are `1 / determinant`, and a sliver seen almost edge
    // on by its own projection has a determinant just above the floor above,
    // so `ju` and `jv` run away: on the bmw27 car 1859 such triangles drew
    // white spikes metres long across the frame. The triangle's longest edge
    // is the bound that is always true, whatever the projection did.
    const float longestEdge =
        sqrt(max(dot(e1, e1), max(dot(e2, e2), dot(t.c - t.b, t.c - t.b))));
    const float alongU = min(length(ju) * params.sigmaX * perCell, longestEdge);
    const float alongV = min(length(jv) * params.sigmaY * perCell, longestEdge);
    // THE THIRD SIZE IS A FRACTION OF THE OTHER TWO, not a length.
    //
    // mesh2splat writes 1e-7 there, a number in the model's own units, while
    // the two sizes across the surface are in cells -- so how thin a gaussian
    // is depends on how big the model happens to be. The chess pawn is 66 mm
    // across and traced fine; the Khronos fox is a hundred units long, which
    // makes the same 1e-7 fifteen hundred times more extreme, and the ray
    // tracer -- which integrates density along the ray rather than projecting
    // an ellipse as the rasteriser does -- saw a ghost where the rasteriser
    // saw a fox. A fraction is the same number for every model.
    t.scale = float3(alongU, alongV, min(alongU, alongV) * params.flatness);

    // THE FRAME every gaussian of this triangle shares, and theirs: along the
    // triangle's longest edge, with the surface normal as the short axis and
    // the third made square to both. Not along the Jacobian's columns -- the
    // gaussian is a disc in the triangle's plane however that plane was
    // parametrised.
    float3 longest = e1;
    const float3 e3 = t.c - t.b;
    if (dot(e2, e2) > dot(e1, e1) && dot(e2, e2) > dot(e3, e3)) {
        longest = e2;
    } else if (dot(e3, e3) > dot(e1, e1) && dot(e3, e3) > dot(e2, e2)) {
        longest = e3;
    }
    t.tangent = normalize(longest);

    // The barycentric solve, in the plane the triangle is walked in.
    t.edge1 = ob - t.oa;
    t.edge2 = oc - t.oa;
    const float twice = t.edge1.x * t.edge2.y - t.edge2.x * t.edge1.y;
    t.inverseTwice = 1.0 / twice;
    const float2 lowest = min(t.oa, min(ob, oc));
    const float2 highest = max(t.oa, max(ob, oc));
    t.cell = perCell;
    t.cellWorld = perCell * range;
    t.first = int2(floor(lowest / t.cell));
    const int2 last = int2(floor(highest / t.cell));
    t.span = uint2(max(last.x - t.first.x + 1, 1), max(last.y - t.first.y + 1, 1));
    const uint wanted = t.span.x * t.span.y;
    t.cells = min(wanted, max(params.maxCells, 1u));
    t.beyond = wanted > params.maxCells ? wanted - params.maxCells : 0u;
    t.valid = true;
    return t;
}

/// The k-th cell of a triangle's walk: where it is in barycentric
/// coordinates, and whether its centre is inside the triangle at all.
bool m2sCellInside(M2sTriangle t, uint k, out float3 bary) {
    const uint cx = k % t.span.x;
    const uint cy = k / t.span.x;
    const float2 at = (float2(float(t.first.x + int(cx)), float(t.first.y + int(cy))) + 0.5) * t.cell;
    const float2 relative = at - t.oa;
    const float beta = (relative.x * t.edge2.y - t.edge2.x * relative.y) * t.inverseTwice;
    const float gamma = (t.edge1.x * relative.y - relative.x * t.edge1.y) * t.inverseTwice;
    const float alpha = 1.0 - beta - gamma;
    bary = float3(alpha, beta, gamma);
    return !(alpha < 0.0 || beta < 0.0 || gamma < 0.0);
}

/// IS THERE A SURFACE AT THIS CELL AT ALL?
///
/// A feather is a flat card whose shape lives entirely in a mask -- the
/// sparrow's primaries are an atlas of cut-out silhouettes in the alpha of
/// the map that also holds their normals. Converted without it, every
/// feather is the whole rectangle: opaque, straight-edged, and eating the
/// budget the real feather needed. Below the cut there is no surface, so no
/// gaussian is counted and none is written -- and the count and the emit must
/// agree on that or the slots a triangle was given do not match the slots it
/// fills.
/// The uv a cell's centre stands at, which is the same barycentric blend the
/// emit does -- they must see the same texel.
float2 m2sUvAt(const M2sTriangle t, float3 bary) {
    const float2 uv0 = float2(t.p0.w, t.n0.w);
    const float2 uv1 = float2(t.p1.w, t.n1.w);
    const float2 uv2 = float2(t.p2.w, t.n2.w);
    return uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
}

/// The same in the second set.
float2 m2sUv2At(const M2sTriangle t, float3 bary) {
    return t.t0 * bary.x + t.t1 * bary.y + t.t2 * bary.z;
}

/// THE FRAME A NORMAL MAP IS READ IN: dP/du, as the mesh's own shading builds
/// it (technique/material_surface.slang) -- the same formula, orthonormalised
/// against the same normal, and the same frame where the UVs say nothing.
/// The conversion used the triangle's longest edge, which is the gaussian's
/// own axis and has nothing to do with how the map was painted: every
/// triangle turned the relief by its own angle, and the pawn's marble came
/// out with its veins lit from a different side on every facet.
float3 m2sMapTangent(const M2sTriangle t, float3 normal) {
    const bool second = params.normalUv2 != 0;
    const float2 st0 = second ? t.t0 : float2(t.p0.w, t.n0.w);
    const float2 st1 = second ? t.t1 : float2(t.p1.w, t.n1.w);
    const float2 st2 = second ? t.t2 : float2(t.p2.w, t.n2.w);
    const float2 d1 = st1 - st0;
    const float2 d2 = st2 - st0;
    const float det = d1.x * d2.y - d1.y * d2.x;
    float3 tangent = float3(0.0);
    if (abs(det) > 1e-12) {
        tangent = ((t.p1.xyz - t.p0.xyz) * d2.y - (t.p2.xyz - t.p0.xyz) * d1.y) / det;
    }
    tangent -= dot(tangent, normal) * normal;
    if (dot(tangent, tangent) < 1e-20) {
        const float sign = normal.z >= 0.0 ? 1.0 : -1.0;
        const float a = -1.0 / (sign + normal.z);
        tangent = float3(1.0 + sign * normal.x * normal.x * a, sign * normal.x * normal.y * a, -sign * normal.x);
    }
    return normalize(tangent);
}

/// What the cut-out map reads here: one where there is no map.
/// ONE MAP ON THE LAYERS at `bary`: its rgb, or one channel as grey.
float3 m2sLayerTexel(uint k, const M2sTriangle t, float3 bary) {
    const float2 uv = params.layerUv2[k] != 0 ? m2sUv2At(t, bary) : m2sUvAt(t, bary);
    float4 texel;
    if (k == 0) {
        texel = sampleWrapped(layerMap0, params.layerWidth[0], params.layerHeight[0], params.layerStride[0], uv);
    } else if (k == 1) {
        texel = sampleWrapped(layerMap1, params.layerWidth[1], params.layerHeight[1], params.layerStride[1], uv);
    } else {
        texel = sampleWrapped(layerMap2, params.layerWidth[2], params.layerHeight[2], params.layerStride[2], uv);
    }
    const uint c = params.layerChannel[k];
    return c == 0 ? texel.xyz : c == 1 ? texel.xxx : c == 2 ? texel.yyy : c == 3 ? texel.zzz : texel.www;
}

/// WHAT THE MAPS ON THE LAYERS SAY at `bary` (task TX): each in place of the
/// constant of the input it stands for. The sheen is its colour times its
/// weight, so a map on one is multiplied by the other's constant.
void m2sLayersAt(const M2sTriangle t, float3 bary, inout float4 specular, inout float4 coat, inout float4 sheen) {
    [unroll] for (uint k = 0; k < 3; ++k) {
        const uint target = params.layerTarget[k];
        if (target == 0) {
            continue;
        }
        const float3 v = saturate(m2sLayerTexel(k, t, bary));
        if (target == 1) {
            specular.w = v.x;
        } else if (target == 2) {
            specular.xyz = v;
        } else if (target == 3) {
            coat.x = v.x;
        } else if (target == 4) {
            coat.y = v.x;
        } else if (target == 5) {
            sheen.xyz = v * params.sheenAlone.x;
        } else if (target == 6) {
            sheen.xyz = params.sheenAlone.yzw * v.x;
        } else if (target == 7) {
            sheen.w = v.x;
        }
    }
}

/// WHAT THE SURFACE GIVES OFF at `bary`: the material's emission, times its
/// map where it has one -- the map's colour, or one of its channels as grey.
/// Linear: a map of colour was decoded out of sRGB on its way here.
float3 m2sEmissionAt(const M2sTriangle t, float3 bary) {
    float3 e = params.emissionColour.xyz;
    if (params.hasEmission != 0) {
        const float2 uv = params.emissionUv2 != 0 ? m2sUv2At(t, bary) : m2sUvAt(t, bary);
        const float4 texel = sampleWrapped(emissionMap, params.emissionWidth, params.emissionHeight,
                                           params.emissionStride, uv);
        e *= params.emissionChannel == 0 ? texel.xyz
           : params.emissionChannel == 1 ? texel.xxx
           : params.emissionChannel == 2 ? texel.yyy
           : params.emissionChannel == 3 ? texel.zzz
                                         : texel.www;
    }
    return max(e, float3(0.0));
}

float m2sMaskAt(const M2sTriangle t, float3 bary) {
    if (params.opacityChannel == 0) {
        return 1.0;
    }
    const float2 uv = params.opacityUv2 != 0 ? m2sUv2At(t, bary) : m2sUvAt(t, bary);
    const float4 texel = sampleWrapped(opacityMask, params.opacityWidth, params.opacityHeight,
                                       params.opacityStride, uv);
    return params.opacityChannel == 1 ? texel.x
         : params.opacityChannel == 2 ? texel.y
         : params.opacityChannel == 3 ? texel.z
                                      : texel.w;
}

/// THE OPACITY A GAUSSIAN TAKES FOR A SURFACE OF COVERAGE `wanted`.
///
/// A point of a converted surface is under several gaussians at once, each
/// `sigma` cells wide on a grid of cells, and what passes them is the product
/// of `1 - alpha g` over the stack. An opacity written straight into each
/// gaussian is therefore not the surface's: a mask of 0.5 covered 96% of what
/// stood behind it, and a glass kept at 0.6 covered 98%. Taken as
/// `-ln T = sum alpha g + alpha^2 g^2 / 2`, the footprints sum to
/// `2 pi sigma^2` and their squares to `pi sigma^2`, so a surface of
/// coverage F wants `(pi sigma^2 / 2) alpha^2 + 2 pi sigma^2 alpha = -ln(1-F)`
/// -- the first term alone (faint gaussians, `exp(-alpha 2 pi sigma^2)`) left
/// 0.75 covering 0.77. A gaussian is also drawn only out to where it falls
/// under 1/255, which leaves out 1/255 of its area: hence `+ 1/255`.
/// A whole surface
/// stays whole (1 is 1, and so is anything the formula takes past it), and
/// nothing stays nothing.
float m2sCoverageAlpha(float wanted) {
    if (params.coverage == 0) {
        return wanted;
    }
    if (!(wanted > 0.0)) {
        return 0.0;
    }
    if (wanted >= 0.999) {
        return 1.0;
    }
    const float spread = max(3.14159265 * params.sigmaX * params.sigmaY, 1.0e-3);   // pi sigma^2
    const float stopped = -log(1.0 - wanted);
    const float alpha = (sqrt(4.0 * spread * spread + 2.0 * spread * stopped) - 2.0 * spread) / spread;
    return min(1.0, alpha + 1.0 / 255.0);
}

/// WHAT A FULLY TRANSMITTING SURFACE STILL COVERS. A thin wall sends what it
/// does not reflect straight on, which is what blending a gaussian over what
/// stands behind it already does -- through any number of cards, on both
/// routes -- so it covers what the sheet reflects head on: both faces'
/// Fresnel with the light between them summed, `2R / (1 + R)`, and the frame
/// shades it as that reflection and nothing else. A solid covers what the
/// caller said (`glassOpacity`).
float m2sGlassCovers() {
    if (params.thinWall == 0) {
        return params.glassOpacity;
    }
    const float r = (params.ior - 1.0) / (params.ior + 1.0);
    const float reflected = r * r;
    return min(2.0 * reflected / (1.0 + reflected), 0.998);
}

/// What the mask says the surface covers at a cell it did not cut away: its
/// value, or the whole of it where the cut is a threshold (UsdPreviewSurface's
/// `opacityThreshold`, glTF's MASK), which is either there or not.
float m2sMaskCoverage(float mask) {
    return params.opacityBinary != 0 && params.opacityChannel != 0 ? 1.0 : mask;
}

bool m2sCovered(const M2sTriangle t, float3 bary) {
    return params.opacityChannel == 0 || m2sMaskAt(t, bary) >= params.opacityCut;
}

/// THE RELIEF.
///
/// A displaced surface stands `height` off the mesh along its normal, and
/// that is all a gaussian needs to follow it: it is a point, so moving it
/// costs nothing, where a mesh would have to be cut into triangles finer than
/// the relief before it could move at all.
///
/// What moving it does not do is keep the surface covered. A cell of the
/// projection is a square of the flat surface; raised, it is a patch of the
/// relief, and where the relief is steep that patch is several times longer
/// than the square was. One gaussian sized for the square leaves the rest of
/// it bare. So each cell measures how far the relief stretches it along each
/// of its two axes -- the raised surface's tangent against the flat one's --
/// and is split into that many gaussians along each, each sized for its share
/// of the stretched patch and turned to the relief's own plane. That is what
/// tessellating the relief would buy a mesh, for the cost of a few more
/// points and no triangle.
float m2sHeightAt(const M2sTriangle t, float3 bary) {
    float height = 0.0;
    if (params.displaceChannel != 0) {
        const float2 uv = params.displaceUv2 != 0 ? m2sUv2At(t, bary) : m2sUvAt(t, bary);
        const float4 texel = sampleWrapped(heightMap, params.displaceWidth, params.displaceHeight,
                                           params.displaceStride, uv);
        height = params.displaceChannel == 1 ? texel.x
               : params.displaceChannel == 2 ? texel.y
               : params.displaceChannel == 3 ? texel.z
                                             : texel.w;
    }
    return height * params.displaceScale + params.displaceBias;
}

/// A point of the projection in the triangle's barycentric coordinates,
/// unclamped: a sub-cell may stand just past the edge its cell's centre is
/// inside of, and the plane goes on.
float3 m2sBaryOf(const M2sTriangle t, float2 at) {
    const float2 relative = at - t.oa;
    const float beta = (relative.x * t.edge2.y - t.edge2.x * relative.y) * t.inverseTwice;
    const float gamma = (t.edge1.x * relative.y - relative.x * t.edge1.y) * t.inverseTwice;
    return float3(1.0 - beta - gamma, beta, gamma);
}

/// The same, brought onto the triangle: what a joint's weight is read at,
/// since a weight is not something to extrapolate. A point already on it is
/// left exactly as it is.
float3 m2sOnTriangle(float3 bary) {
    if (all(bary >= float3(0.0))) {
        return bary;
    }
    const float3 kept = max(bary, float3(0.0));
    const float sum = kept.x + kept.y + kept.z;
    return sum > 0.0 ? kept / sum : float3(1.0 / 3.0);
}

float3 m2sFlatAt(const M2sTriangle t, float3 bary) {
    return t.a * bary.x + t.b * bary.y + t.c * bary.z;
}

float3 m2sNormalAt(const M2sTriangle t, float3 bary) {
    const float3 blended = t.n0.xyz * bary.x + t.n1.xyz * bary.y + t.n2.xyz * bary.z;
    return dot(blended, blended) > 1.0e-12 ? normalize(blended) : t.geometric;
}

/// Where the relief puts a point of the projection. Everything is read at
/// the point itself, off the triangle too: the triangle's plane, its normals
/// and its texture coordinates go on past its edge, and a sub-cell half a
/// cell beyond it is on the same relief as its neighbour inside -- clamped
/// back, it read the height of a point it was not at, and its slope with it.
float3 m2sRaisedAt(const M2sTriangle t, float2 at) {
    const float3 bary = m2sBaryOf(t, at);
    return m2sFlatAt(t, bary) + m2sNormalAt(t, bary) * m2sHeightAt(t, bary);
}

/// How the relief moves under one cell's step along each axis of the
/// projection -- the raised surface's two tangents, a cell long -- and how
/// many times longer that is than the flat surface's.
struct M2sRelief {
    float3 alongU;
    float3 alongV;
    float2 stretch;
};

M2sRelief m2sReliefAt(const M2sTriangle t, float2 at, float2 half) {
    M2sRelief r;
    const float2 du = float2(half.x, 0.0);
    const float2 dv = float2(0.0, half.y);
    r.alongU = (m2sRaisedAt(t, at + du) - m2sRaisedAt(t, at - du)) * (t.cell / (2.0 * half.x));
    r.alongV = (m2sRaisedAt(t, at + dv) - m2sRaisedAt(t, at - dv)) * (t.cell / (2.0 * half.y));
    const float3 flatU = (m2sFlatAt(t, m2sBaryOf(t, at + du)) - m2sFlatAt(t, m2sBaryOf(t, at - du))) *
                         (t.cell / (2.0 * half.x));
    const float3 flatV = (m2sFlatAt(t, m2sBaryOf(t, at + dv)) - m2sFlatAt(t, m2sBaryOf(t, at - dv))) *
                         (t.cell / (2.0 * half.y));
    r.stretch = float2(length(r.alongU) / max(length(flatU), 1.0e-20),
                       length(r.alongV) / max(length(flatV), 1.0e-20));
    return r;
}

/// The centre of the k-th cell of a triangle's walk, in the projection.
float2 m2sCellCentre(const M2sTriangle t, uint k) {
    const uint cx = k % t.span.x;
    const uint cy = k / t.span.x;
    return (float2(float(t.first.x + int(cx)), float(t.first.y + int(cy))) + 0.5) * t.cell;
}

/// Into how many gaussians along each axis the relief splits a cell. A
/// stretch of a quarter more is left alone -- the gaussians overlap by more
/// than that -- and a split finer than `displaceRefine` is capped, and
/// counted.
uint2 m2sSplit(const M2sTriangle t, float2 centre, out bool capped) {
    const M2sRelief r = m2sReliefAt(t, centre, float2(t.cell * 0.5));
    const float2 wanted = ceil(r.stretch * 0.8);
    const float most = float(params.displaceRefine);
    capped = wanted.x > most || wanted.y > most;
    return uint2(clamp(wanted, float2(1.0), float2(most)));
}

/// How many gaussians this triangle stands, one thread a triangle.
/// A CURVE'S SEGMENT AS A CHAIN OF GAUSSIANS (proposal 106, option a).
///
/// The triangle is (a, b, b): the segment's two ends, the widths at each in
/// the second set of coordinates, the strand's root UV as its texture
/// coordinate. `fibrePerSegment` gaussians stand evenly along it, each with
/// its first axis on the tangent:
///
/// - sigma along it is `fibreAxial` of the spacing (0.5 for one a segment,
///   0.75 for two, where neighbours at opacity 1 meet at 0.96);
/// - sigma across is w / (o sqrt(2 pi)) at the peak opacity o, so the
///   integral of its alpha across the strand, o sigma sqrt(2 pi), is the
///   strand's width: what a thread of three quarters of a pixel covers. The
///   raster's Mip-Splatting filter then widens it to a pixel and lowers its
///   peak in proportion, which is sub-pixel coverage for nothing.
///
/// Its other two axes are a normal square to the tangent, turned away from
/// the middle of the model's box (the bake's facing, before the fibre bake
/// turns it about the tangent), and their cross product. Record 1's w holds
/// the strand's radius, which is what says to the gather that it is a fibre.
bool m2sFibreSegment(uint triangle, out float3 a, out float3 b, out float2 widths, out float2 uv) {
    const uint base = triangle * 6;
    const float4 p0 = meshEntry(base + 0);
    const float4 n0 = meshEntry(base + 1);
    const float4 p1 = meshEntry(base + 2);
    a = p0.xyz;
    b = p1.xyz;
    uv = float2(p0.w, n0.w);
    widths = params.hasUv2 != 0 ? float2(texcoord2Entry(base + 0).x, texcoord2Entry(base + 2).x) * params.fibreScale
                                : float2(0.0);
    const float3 d = b - a;
    return dot(d, d) > 1.0e-24 && max(widths.x, widths.y) > 0.0;
}

uint m2sFibreCount(uint triangle) {
    float3 a, b;
    float2 widths, uv;
    return m2sFibreSegment(triangle, a, b, widths, uv) ? max(params.fibrePerSegment, 1u) : 0u;
}

void m2sFibreEmit(uint triangle, uint slot, uint end) {
    float3 a, b;
    float2 widths, uv;
    if (!m2sFibreSegment(triangle, a, b, widths, uv)) {
        return;
    }
    const uint k = max(params.fibrePerSegment, 1u);
    const float3 d = b - a;
    const float segment = sqrt(dot(d, d));
    const float3 tangent = d / segment;
    const float3 middle = params.boundsMin.xyz + 0.5 * params.boundsExtent.xyz;
    float3 away = 0.5 * (a + b) - middle;
    away -= tangent * dot(away, tangent);
    if (!(dot(away, away) > 1.0e-20)) {
        away = abs(tangent.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        away -= tangent * dot(away, tangent);
    }
    // A STRAND HAS NO ONE NORMAL, and a chain whose gaussians all faced the
    // same way reflected the dome as one mirror: the whole beard caught the
    // same highlight, grey where the path traced tubes -- each of whose
    // normals turns round it -- are dark with a glint here and there. So each
    // segment's normal is turned about the tangent by a hash of it, within
    // the half that faces away from the model: the population is the
    // cylinder's front half, which is what an eye outside sees of it.
    const float3 outward = normalize(away);
    const float3 sideways = cross(tangent, outward);
    uint h = triangle * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    const float turn = (float(h >> 8) * (1.0 / 16777216.0) - 0.5) * 3.14159265;
    const float3 normal = outward * cos(turn) + sideways * sin(turn);
    const float3 side = cross(normal, tangent);
    const float4 rotation = quaternionOfFrame(tangent, side, normal);

    float3 colour = params.materialColour.xyz;
    if (params.hasAlbedo != 0) {
        colour *= sampleWrapped(albedo, params.albedoWidth, params.albedoHeight, params.albedoStride, uv).xyz;
    }
    float metallic = params.metallic;
    float roughness = params.roughness;
    if (params.hasMetallicRoughness != 0) {
        const float4 texel = sampleWrapped(metallicRoughness, params.mrWidth, params.mrHeight, params.mrStride, uv);
        metallic *= texel.z;
        roughness *= texel.y;
    }
    const float peak = clamp(params.fibreOpacity, 1.0e-3, 1.0);
    const float spacing = segment / float(k);
    const uint own = params.recordPixels - (params.displaceRefine != 0 ? 3u : 0u) -
                     (params.emissionEntry != 0 ? 1u : 0u) - (params.lobesEntry != 0 ? 4u : 0u) -
                     (params.curvatureEntry != 0 ? 1u : 0u) - (params.sourceEntry != 0 ? 1u : 0u);
    for (uint j = 0; j < k && slot < end; ++j, ++slot) {
        const float f = (float(j) + 0.5) / float(k);
        const float3 centre = a + d * f;
        const float width = lerp(widths.x, widths.y, f);
        const float across = width / (peak * 2.5066282746);
        const float along = max(params.fibreAxial * spacing, across);
        records[recordAt(slot, 0)] = float4(centre, peak * params.materialOpacity);
        records[recordAt(slot, 1)] = float4(along, across, across, 0.5 * width);
        records[recordAt(slot, 2)] = rotation;
        records[recordAt(slot, 3)] = float4(colour, 0.0);
        if (own >= 6) {
            records[recordAt(slot, 4)] = float4(normal, metallic);
            records[recordAt(slot, 5)] = float4(roughness, params.transmission, uv.x, uv.y);
        }
        if (own >= 9) {
            // Carried by nothing (the strand's root weights are not read yet).
            records[recordAt(slot, 6)] = float4(0.0);
            records[recordAt(slot, 7)] = float4(0.0);
            records[recordAt(slot, 8)] = float4(0.0);
        }
        if (params.displaceRefine != 0) {
            records[recordAt(slot, own)] = float4(centre, 0.0);
            records[recordAt(slot, own + 1)] = float4(normal, 0.0);
            records[recordAt(slot, own + 2)] = float4(normal, 0.0);
        }
        if (params.emissionEntry != 0) {
            records[recordAt(slot, params.emissionEntry)] = float4(0.0);
        }
        if (params.lobesEntry != 0) {
            records[recordAt(slot, params.lobesEntry)] = params.specular;
            records[recordAt(slot, params.lobesEntry + 1)] = params.coat;
            records[recordAt(slot, params.lobesEntry + 2)] = params.sheen;
            records[recordAt(slot, params.lobesEntry + 3)] = float4(params.coatDarkening, 0.0, 0.0, 0.0);
        }
        if (params.curvatureEntry != 0) {
            records[recordAt(slot, params.curvatureEntry)] = float4(0.0);
        }
        if (params.sourceEntry != 0) {
            // Where on the curve it stands: its segment, its place along it
            // as the cell, and that again as its rank among the segment's.
            records[recordAt(slot, params.sourceEntry)] = float4(asfloat(triangle), asfloat(j), asfloat(0u), asfloat(j));
        }
    }
}

/// WHETHER A TRIANGLE SMALLER THAN A CELL KEEPS ITS ONE GAUSSIAN.
///
/// That gaussian is the least a triangle is worth, and so it does not shrink
/// when the budget coarsens the cell: a hair tube of 0.16 mm is three faces
/// of sub-cell triangles at any cell, and Einar's beard wanted 0.97 M at the
/// coarsened cell for a share of 0.36 M. A run then kept the first of them in
/// the mesh's order -- the first 37 % of the strands whole and the rest not at
/// all. Where the host knows the share is smaller than the count it says how
/// many of these to keep, and which ones is a hash of the triangle: a thinning
/// spread over the whole part, the same in the count and the emit (the emit
/// writes the slots the count gave, so it needs no second look).
bool m2sFloorKept(uint triangle) {
    if (!(params.floorKeep < 1.0)) {
        return true;
    }
    uint h = triangle * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float(h >> 8) * (1.0 / 16777216.0) < params.floorKeep;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void m2sCount(uint3 tid: SV_DispatchThreadID) {
    const uint triangle = tid.x;
    if (triangle >= params.triangles) {
        return;
    }
    if (triangle < params.firstTriangle) {
        cellCounts[countAt(triangle)] = 0;   // an earlier slice's
        return;
    }
    if (params.fibre != 0) {
        cellCounts[countAt(triangle)] = m2sFibreCount(triangle);
        return;
    }
    const M2sTriangle t = m2sTriangleOf(triangle);
    if (!t.valid) {
        InterlockedAdd(counters[2], 1u);
        cellCounts[countAt(triangle)] = 0;
        return;
    }
    if (t.beyond > 0) {
        InterlockedAdd(counters[3], t.beyond);
    }
    uint inside = 0;
    uint capped = 0;
    uint unused = 0;
    if (params.simplify > 0.0) {
        inside = m2sWalkBlocks(triangle, t, false, unused, 0u, capped);
    } else for (uint k = 0; k < t.cells; ++k) {
        float3 bary;
        if (m2sCellInside(t, k, bary) && m2sCovered(t, bary)) {
            if (params.displaceRefine != 0) {
                bool cut;
                const uint2 split = m2sSplit(t, m2sCellCentre(t, k), cut);
                inside += split.x * split.y;
                capped += cut ? 1u : 0u;
            } else {
                ++inside;
            }
        }
    }
    if (capped > 0) {
        InterlockedAdd(counters[5], capped);
    }
    // A TRIANGLE SMALLER THAN A CELL STILL EXISTS.
    //
    // The density is a grid over the model and a gaussian stands where a cell
    // centre falls inside a triangle, which is what rasterising it amounts
    // to -- and a triangle smaller than a cell need contain no centre at all.
    // Rasterised, it vanishes, and that is what a rasteriser is for. Convert-
    // ed, it takes its geometry with it: the Buick's grille, its chrome and
    // its window rubbers are tens of thousands of triangles finer than a
    // centimetre, and a mesh of 80137 of them came out as 34011 gaussians
    // with the detail gone. So one that caught nothing gets a single gaussian
    // at its middle. It is the least a triangle can be worth and it is not
    // nothing -- unless the cut-out says its middle is not there either: a
    // card's triangle whose every cell the mask cut away wrote one whole
    // gaussian at its middle, and a plane whose map was all under the cut
    // still covered 2% of what stood behind it.
    if (inside == 0) {
        inside = m2sCovered(t, float3(1.0 / 3.0)) && m2sFloorKept(triangle) ? 1u : 0u;
    }
    cellCounts[countAt(triangle)] = inside;
}

/// Where each triangle's gaussians start: the exclusive running sum of the
/// counts, written back over them.
///
/// One workgroup, three phases: each thread adds up a slice, thread zero runs
/// the two hundred and fifty six slice totals into a running sum, and each
/// thread walks its slice again laying its own running sum down. A serial
/// scan over the whole mesh in one thread was the other option and is what
/// this avoids: the pawn has 42892 triangles and the fox will have more.
static const uint kScanThreads = 256;
groupshared uint gScanPartial[kScanThreads];

[shader("compute")]
[numthreads(256, 1, 1)]
void m2sScan(uint3 gid: SV_GroupThreadID) {
    const uint thread = gid.x;
    const uint total = params.triangles;
    const uint slice = (total + kScanThreads - 1) / kScanThreads;
    const uint from = min(thread * slice, total);
    const uint to = min(from + slice, total);

    uint sum = 0;
    for (uint i = from; i < to; ++i) {
        sum += cellCounts[countAt(i)];
    }
    gScanPartial[thread] = sum;
    GroupMemoryBarrierWithGroupSync();

    if (thread == 0) {
        uint running = 0;
        for (uint t = 0; t < kScanThreads; ++t) {
            const uint here = gScanPartial[t];
            gScanPartial[t] = running;
            running += here;
        }
        counters[0] = running;                              // wanted
        counters[1] = min(running, params.maxSplats);       // written
    }
    GroupMemoryBarrierWithGroupSync();

    uint running = gScanPartial[thread];
    for (uint i = from; i < to; ++i) {
        const uint here = cellCounts[countAt(i)];
        // The first triangle the budget cuts into: the slots are a prefix
        // in the mesh's order, so every triangle after it is cut too, and
        // the host's next slice starts here.
        // ... and a triangle the budget cuts into writes nothing: the slice
        // that starts at it writes it whole, so `written` is where it starts.
        if (here > 0 && running + here > params.maxSplats) {
            InterlockedMin(counters[4], i);
            InterlockedMin(counters[1], running);
        }
        // Stored after every use of the count: Slang's CUDA output read the
        // count again from the buffer once the offset was in it, and tested
        // the offset.
        const uint next = running + here;
        cellCounts[countAt(i)] = running;
        running = next;
    }
}

/// HOW FAR THE SURFACE TURNS UNDER A GAUSSIAN, as the spread of its normals
/// (radians, one standard deviation) across the gaussian's width: the
/// corners' normals apart over the corners apart, along the edge where they
/// turn fastest, times the gaussian's wider size. A gaussian has one normal,
/// so a reflection that turns with a strip of chrome across it came back
/// as a bead as wide as the gaussian, at the full brightness of the light it
/// met; the path traced strip shows a thin line, the mean over the gaussian's
/// footprint of a highlight that moves. That mean is what a rougher lobe
/// gives (Toksvig): the spread added to the slopes' variance.
float m2sSpread(const M2sTriangle t, float3 scale) {
    const float3 corners[3] = { t.p0.xyz, t.p1.xyz, t.p2.xyz };
    const float3 normals[3] = { t.n0.xyz, t.n1.xyz, t.n2.xyz };
    float turn = 0.0;
    for (uint k = 0; k < 3; ++k) {
        const uint j = (k + 1) % 3;
        const float apart = length(corners[j] - corners[k]);
        const float3 a = normalize(normals[k]);
        const float3 b = normalize(normals[j]);
        if (apart > 1.0e-12 && all(isfinite(a)) && all(isfinite(b))) {
            turn = max(turn, acos(clamp(dot(a, b), -1.0, 1.0)) / apart);
        }
    }
    return params.normalSpread * turn * max(scale.x, scale.y);
}

/// THE SHAPE OPERATOR UNDER A GAUSSIAN, in its own two axes `u` and `v`: how
/// the normal turns as a point moves across the surface, `dn = S dx`, from
/// the triangle's corners -- their normals apart against their positions
/// apart -- made symmetric, as a shape operator is. (uu, uv, vv). What lets a
/// frame turn the reflection across the gaussian's footprint instead of
/// showing its centre's over all of it (docs/decisions.md, task TX).
float3 m2sShape(const M2sTriangle t, float3 u, float3 v) {
    const float3 e1 = t.p1.xyz - t.p0.xyz;
    const float3 e2 = t.p2.xyz - t.p0.xyz;
    const float3 n0 = normalize(t.n0.xyz);
    const float3 d1 = normalize(t.n1.xyz) - n0;
    const float3 d2 = normalize(t.n2.xyz) - n0;
    const float a11 = dot(e1, u), a12 = dot(e2, u);
    const float a21 = dot(e1, v), a22 = dot(e2, v);
    const float det = a11 * a22 - a12 * a21;
    if (!(abs(det) > 1.0e-24) || !all(isfinite(float3(d1 + d2)))) {
        return float3(0.0);
    }
    const float i11 = a22 / det, i12 = -a12 / det, i21 = -a21 / det, i22 = a11 / det;
    const float c11 = dot(d1, u), c12 = dot(d2, u);
    const float c21 = dot(d1, v), c22 = dot(d2, v);
    const float s11 = c11 * i11 + c12 * i21;
    const float s12 = c11 * i12 + c12 * i22;
    const float s21 = c21 * i11 + c22 * i21;
    const float s22 = c21 * i12 + c22 * i22;
    return float3(s11, 0.5 * (s12 + s21), s22);
}

/// A roughness (perceptual, alpha its square) widened by a spread of normals.
float m2sWidened(float roughness, float spread) {
    const float alpha = roughness * roughness;
    return saturate(sqrt(sqrt(alpha * alpha + 2.0 * spread * spread)));
}

/// NO FURTHER THAN THE SURFACE GOES. A gaussian is a cell wide, and a part
/// narrower than a cell -- a hood's flange folded down into its gap -- still
/// got gaussians a cell wide in its own plane: they stood out of the gap
/// over the paint, dark, and every panel edge of the Corvette was a thick
/// black wavy line where the path tracer draws a thin one (docs/decisions.md,
/// "Panel edges"). The lines where the surface stops or folds near this
/// triangle -- its own hard edges, and those the next triangles told it
/// (mesh2splat_edges) -- each hold the gaussian's size square to the line to
/// its distance from it over `edgeReach`; along the line it keeps what it
/// had: its covariance in its plane loses only the variance in the
/// direction square to the line, so a strip of them still covers the strip.
/// A line that does not lie in the gaussian's plane (the flange's, seen from
/// the paint it folds off) or that it stands behind says nothing to it. The
/// lines are applied in an order of their own, so the answer does not depend
/// on which came first. `tangent` and `scale` come back as the new frame's.
static const uint kHeldLines = 8;

void m2sHoldEdges(uint triangle, const M2sTriangle t, float3 at, float3 normal, inout float3 tangent,
                  inout float3 scale) {
    if (params.hasEdges == 0 || !(params.edgeReach > 0.0)) {
        return;
    }
    const float4 head = edgeEntry(triangle * 6);
    const uint told = min(uint(head.x + 0.5), 5u);
    const uint own = uint(head.y + 0.5) & 7u;
    if (told == 0u && own == 0u) {
        return;
    }
    float4 held[kHeldLines];
    uint count = 0;
    const float3 corners[3] = { t.a, t.b, t.c };
    [unroll] for (uint e = 0; e < 3; ++e) {
        if ((own & (1u << e)) == 0u) {
            continue;
        }
        const float3 from = corners[e];
        const float3 along = corners[(e + 1) % 3] - from;
        const float3 toOther = corners[(e + 2) % 3] - from;
        if (!(dot(along, along) > 1.0e-30)) {
            continue;
        }
        const float3 inward = toOther - along * (dot(toOther, along) / dot(along, along));
        if (!(dot(inward, inward) > 1.0e-30)) {
            continue;
        }
        const float3 n = normalize(inward);
        held[count++] = float4(n, dot(n, from));
    }
    for (uint k = 0; k < told; ++k) {
        held[count++] = edgeEntry(triangle * 6 + 1 + k);
    }
    // An order of their own: by the line's offset, then its direction.
    for (uint i = 1; i < count; ++i) {
        const float4 line = held[i];
        uint j = i;
        while (j > 0 && (held[j - 1].w > line.w ||
                         (held[j - 1].w == line.w && (held[j - 1].x > line.x ||
                                                      (held[j - 1].x == line.x && held[j - 1].y > line.y))))) {
            held[j] = held[j - 1];
            --j;
        }
        held[j] = line;
    }

    float3 u = tangent - normal * dot(normal, tangent);
    if (!(dot(u, u) > 1.0e-20)) {
        return;
    }
    u = normalize(u);
    const float3 v = cross(normal, u);
    // The covariance in the gaussian's plane, in (u, v).
    float uu = scale.x * scale.x;
    float uv = 0.0;
    float vv = scale.y * scale.y;
    bool changed = false;
    for (uint k = 0; k < count; ++k) {
        const float3 n = held[k].xyz;
        // Square to the line, in the gaussian's plane.
        float2 m = float2(dot(n, u), dot(n, v));
        if (!(dot(m, m) > 0.25)) {
            continue;   // the line stands across the gaussian's plane, not in it
        }
        m = normalize(m);
        const float2 cm = float2(uu * m.x + uv * m.y, uv * m.x + vv * m.y);
        const float reach2 = dot(m, cm);
        const float size = sqrt(reach2);
        const float distance = dot(n, at) - held[k].w;
        if (distance < -0.25 * size) {
            continue;   // behind the line: another triangle's side of it
        }
        // The size allowed square to the line; a centre on it keeps a
        // twentieth, a needle along it.
        const float allowed = max(max(distance, 0.0) / params.edgeReach, 0.05 * size);
        if (!(reach2 > allowed * allowed)) {
            continue;
        }
        // C - a (C m)(C m)^T: the variance along m becomes allowed^2, and
        // the one along the line's direction conjugate to it is kept.
        const float a = (1.0 - allowed * allowed / reach2) / reach2;
        uu -= a * cm.x * cm.x;
        uv -= a * cm.x * cm.y;
        vv -= a * cm.y * cm.y;
        changed = true;
    }
    if (!changed) {
        return;
    }
    const float mean = 0.5 * (uu + vv);
    const float spread = sqrt(max(0.25 * (uu - vv) * (uu - vv) + uv * uv, 0.0));
    const float wide = sqrt(max(mean + spread, 0.0));
    const float narrow = sqrt(max(mean - spread, 0.0));
    const float angle = 0.5 * atan2(2.0 * uv, uu - vv);
    tangent = cos(angle) * u + sin(angle) * v;
    scale = float3(wide, narrow, min(wide, narrow) * params.flatness);
}

/// ONE GAUSSIAN, WRITTEN: what the maps say at `bary`, turned to `normal`
/// with its first axis along `tangent`, `scale` wide. `false` where the frame
/// collapsed and nothing was written. A displaced one carries three entries
/// more: the point of the flat surface under it and how high it stands, the
/// flat surface's normal, and the relief's.
bool m2sWrite(uint triangle, const M2sTriangle t, uint slot, float3 bary, float3 position, float3 normal,
              float3 tangent, float3 scale, float mask, float3 flat, float3 flatNormal, float height) {
    m2sHoldEdges(triangle, t, flat, flatNormal, tangent, scale);
    const float2 uv = m2sUvAt(t, bary);
    const float2 uv2 = m2sUv2At(t, bary);
    float3 colour = params.materialColour.xyz;
    if (params.hasAlbedo != 0) {
        const float4 texel = sampleWrapped(albedo, params.albedoWidth, params.albedoHeight,
                                           params.albedoStride, params.albedoUv2 != 0 ? uv2 : uv);
        colour *= texel.xyz;
    }
    // The material's own values, and the map where there is one: glTF
    // multiplies the two and so does this, which is also what leaves a
    // material with no map at the values it authored. Theirs defaulted to
    // (0.1, 0.5) and ignored the material, so every conversion came out
    // of the same plastic.
    float metallic = params.metallic;
    float roughness = params.roughness;
    if (params.hasMetallicRoughness != 0) {
        // Blue is metallic, green is roughness: their packing.
        const float4 texel = sampleWrapped(metallicRoughness, params.mrWidth, params.mrHeight,
                                           params.mrStride, params.mrUv2 != 0 ? uv2 : uv);
        metallic *= texel.z;
        roughness *= texel.y;
    }
    const float spread = params.normalSpread > 0.0 ? m2sSpread(t, scale) : 0.0;
    if (spread > 0.0) {
        roughness = m2sWidened(roughness, spread);
    }
    float3 shading = normal;
    if (params.hasNormal != 0) {
        const float4 texel = sampleWrapped(normalMap, params.normalWidth, params.normalHeight,
                                           params.normalStride, params.normalUv2 != 0 ? uv2 : uv);
        const float3 fromMap = normalize(texel.xyz * 2.0 - 1.0);
        const float3 straight = m2sMapTangent(t, normal);
        const float3 bitangent = cross(normal, straight);
        shading = normalize(straight * fromMap.x + bitangent * fromMap.y + normal * fromMap.z);
    }

    // Ours, not theirs: transmission. Their conversion has no channel for
    // it, so glass came out as opaque white. What goes into the record is
    // what the material says -- its opacity, its colour taken towards the
    // transmission colour, and the transmission itself in a channel of
    // its own. What a renderer makes of that is the renderer's: a
    // translucent material is not a transparent one, and lowering the
    // opacity here would say it was.
    // What it transmits is taken off its opacity by as much as the
    // caller asked for: at one a glass gaussian is as opaque as any
    // other, which is what this did before the parameter existed, and
    // low is a ball you can see the room through. The material's colour
    // still goes towards the transmission colour either way.
    // ALL OF IT IS COVERAGE: the material's opacity, the mask, and what a
    // glass keeps -- multiplied as the surface's, and only then made into
    // what one gaussian of the stack over a point takes (m2sCoverageAlpha).
    // A mask of zero is a gaussian with nothing to draw (the filler a count
    // left unfilled), whatever the cut says.
    const float covered = mask > 0.0 ? m2sMaskCoverage(mask) : 0.0;
    const float keptOpacity =
        m2sCoverageAlpha(params.opacity * params.materialOpacity * covered * lerp(1.0, m2sGlassCovers(), params.transmission));
    // What it transmits takes the transmission colour, and the material's
    // own as far as `transmissionColour.w` says: wholly for glTF, whose
    // transmission is tinted by the base colour; not at all for OpenPBR and
    // standard_surface, whose base colour is the opaque base's.
    colour = lerp(colour, lerp(float3(1.0), colour, params.transmissionColour.w) * params.transmissionColour.xyz,
                  params.transmission);

    const float3 shortAxis = params.useNormalMap != 0 ? shading : normal;
    float3 alongU = tangent - shortAxis * dot(shortAxis, tangent);
    if (!(dot(alongU, alongU) > 1.0e-20)) {
        return false;   // the frame collapsed: no rotation to write
    }
    alongU = normalize(alongU);
    const float3 alongV = cross(shortAxis, alongU);
    const float4 rotation = quaternionOfFrame(alongU, alongV, shortAxis);
    records[recordAt(slot, 0)] = float4(position, keptOpacity);
    records[recordAt(slot, 1)] = float4(scale, 0.0);
    records[recordAt(slot, 2)] = rotation;
    records[recordAt(slot, 3)] = float4(colour, 0.0);
    // The entries before the relief's three and the emission's one: 4, 6 or 9.
    const uint own = params.recordPixels - (params.displaceRefine != 0 ? 3u : 0u) -
                     (params.emissionEntry != 0 ? 1u : 0u) - (params.lobesEntry != 0 ? 4u : 0u) -
                     (params.curvatureEntry != 0 ? 1u : 0u) - (params.sourceEntry != 0 ? 1u : 0u);
    if (own >= 6) {
        records[recordAt(slot, 4)] = float4(shading, metallic);
        records[recordAt(slot, 5)] = float4(roughness, params.transmission, uv.x, uv.y);
    }
    if (own >= 9 && params.hasInfluences != 0) {
        float4 joints;
        float4 weights;
        float3 gradients[4];
        blendInfluences(t, triangle, m2sOnTriangle(bary), joints, weights, gradients);
        records[recordAt(slot, 6)] = float4(joints.x, weights.x, joints.y, weights.y);
        records[recordAt(slot, 7)] = float4(joints.z, weights.z, joints.w, weights.w);
        // The ninth: the first three joints' gradients along the gaussian's
        // own two axes, two halves a word, the words' bits in the floats
        // (the fourth is minus their sum). Only the two in its plane act on
        // a disc, and the frame they are measured in is the one this record
        // carries, so a skinner reads them against the axes it decodes.
        records[recordAt(slot, 8)] =
            float4(asfloat(m2sPackHalves(float2(dot(gradients[0], alongU), dot(gradients[0], alongV)))),
                   asfloat(m2sPackHalves(float2(dot(gradients[1], alongU), dot(gradients[1], alongV)))),
                   asfloat(m2sPackHalves(float2(dot(gradients[2], alongU), dot(gradients[2], alongV)))),
                   0.0);
    }
    if (params.displaceRefine != 0) {
        const uint extra = own;
        records[recordAt(slot, extra)] = float4(flat, height);
        records[recordAt(slot, extra + 1)] = float4(flatNormal, 0.0);
        records[recordAt(slot, extra + 2)] = float4(normal, 0.0);
    }
    if (params.emissionEntry != 0) {
        records[recordAt(slot, params.emissionEntry)] = float4(m2sEmissionAt(t, bary), 0.0);
    }
    if (params.lobesEntry != 0) {
        float4 specular = params.specular;
        float4 coat = params.coat;
        float4 sheen = params.sheen;
        m2sLayersAt(t, bary, specular, coat, sheen);
        // Not where the curvature is written: the raster then turns a
        // smooth coat's mirror across the footprint pixel by pixel
        // (SplatSlope's sharp lobe), and widened as well it was blurred
        // twice -- the hood's reflections of the dome came out soft where
        // the path tracer draws them sharp (research 095, D2; pieces T5/T6).
        if (spread > 0.0 && params.curvatureEntry == 0) {
            coat.y = m2sWidened(coat.y, spread);
        }
        records[recordAt(slot, params.lobesEntry)] = specular;
        records[recordAt(slot, params.lobesEntry + 1)] = coat;
        records[recordAt(slot, params.lobesEntry + 2)] = sheen;
        records[recordAt(slot, params.lobesEntry + 3)] = float4(params.coatDarkening, 0.0, 0.0, 0.0);
    }
    if (params.curvatureEntry != 0) {
        records[recordAt(slot, params.curvatureEntry)] = float4(m2sShape(t, alongU, alongV), 0.0);
    }
    if (params.sourceEntry != 0) {
        // WHERE ON THE MESH IT STANDS, as bits: the triangle (of this run's
        // picture), the cell its point falls in, counted from the first cell
        // of the triangle's walk -- a block's or a split cell's is the cell
        // its centre is in -- and its rank among the triangle's gaussians,
        // which tells apart the gaussians a split cell made. The host turns
        // it into the cloud's source coordinates and its order.
        const float2 at = t.oa + t.edge1 * bary.y + t.edge2 * bary.z;
        const int2 cell = int2(floor(at / t.cell)) - t.first;
        const uint rank = slot - cellCounts[countAt(triangle)];
        records[recordAt(slot, params.sourceEntry)] =
            float4(asfloat(triangle), asfloat(uint(cell.x)), asfloat(uint(cell.y)), asfloat(rank));
    }
    return true;
}

/// A TRIANGLE NO CELL CAUGHT IS AS BIG AS IT IS. It gets one gaussian at its
/// middle (m2sCount says why), and that gaussian was a cell wide -- however
/// small the triangle. A panel's rolled lip is a strip of triangles each a
/// fraction of a cell, so each drew a disc a cell wide, and they piled into
/// a dark band of beads along every edge of the Corvette, three pixels thick
/// where the path tracer draws a hairline. The gaussian takes the triangle's
/// own second moments in its plane instead, widened as a cell's are, and
/// never more than the cell's size.
void m2sOwnSize(const M2sTriangle t, float3 normal, inout float3 tangent, inout float3 scale) {
    float3 u = tangent - normal * dot(normal, tangent);
    if (!(dot(u, u) > 1.0e-20)) {
        return;
    }
    u = normalize(u);
    const float3 v = cross(normal, u);
    const float3 middle = (t.a + t.b + t.c) / 3.0;
    const float3 corners[3] = { t.a - middle, t.b - middle, t.c - middle };
    float uu = 0.0, uv = 0.0, vv = 0.0;
    [unroll] for (uint k = 0; k < 3; ++k) {
        const float du = dot(corners[k], u);
        const float dv = dot(corners[k], v);
        uu += du * du;
        uv += du * dv;
        vv += dv * dv;
    }
    // A uniform triangle's covariance is a twelfth of its corners' about its
    // middle. A cell is sized the same way: a uniform square's deviation is
    // its side over sqrt(12), and its gaussian `sigma` of the side -- so the
    // triangle's deviations are widened by sigma * sqrt(12) (2.25 at 0.65),
    // and a strip of small triangles covers as a strip of cells does.
    const float widen = params.sigmaX * params.sigmaY * 12.0;
    uu *= widen / 12.0;
    uv *= widen / 12.0;
    vv *= widen / 12.0;
    const float mean = 0.5 * (uu + vv);
    const float spread = sqrt(max(0.25 * (uu - vv) * (uu - vv) + uv * uv, 0.0));
    const float most = max(scale.x, scale.y);
    // Never under a twentieth of the cell: a sliver of a triangle (two corners
    // almost on each other) gave a gaussian of 1e-7 m that merged into nodes
    // with no size at all (research, the grille's tree).
    const float wide = clamp(sqrt(max(mean + spread, 0.0)), 0.05 * most, most);
    const float narrow = min(max(sqrt(max(mean - spread, 0.0)), 0.02 * wide), wide);
    if (!(wide > 0.0)) {
        return;
    }
    const float angle = 0.5 * atan2(2.0 * uv, uu - vv);
    tangent = cos(angle) * u + sin(angle) * v;
    scale = float3(wide, narrow, narrow * params.flatness);
}

/// ONE CELL'S GAUSSIANS: one on the flat surface, or as many as the relief
/// splits it into, each stood on it. `centre` is the cell's centre in the
/// projection and `bary` the point it stands for; `caught` is false for the
/// one gaussian a triangle that caught no cell gets at its middle. `false`
/// once the slots run out.
bool m2sCellEmit(uint triangle, const M2sTriangle t, float2 centre, float3 bary, float mask, bool caught,
                 inout uint slot, uint end) {
    if (params.displaceRefine == 0) {
        if (slot >= end) {
            return false;
        }
        const float3 position = m2sFlatAt(t, bary);
        float3 normal = normalize(t.n0.xyz * bary.x + t.n1.xyz * bary.y + t.n2.xyz * bary.z);
        if (!(dot(normal, normal) > 0.5)) {
            normal = t.geometric;
        }
        float3 tangent = t.tangent;
        float3 scale = t.scale;
        if (!caught) {
            m2sOwnSize(t, normal, tangent, scale);
        }
        if (m2sWrite(triangle, t, slot, bary, position, normal, tangent, scale, mask, position,
                     normal, 0.0)) {
            ++slot;
        }
        return true;
    }

    // RAISED: the cell split as far as the relief stretches it (the
    // count asked the same question at the same point), each share stood
    // on the relief and turned to its plane.
    bool cut;
    const uint2 split = caught ? m2sSplit(t, centre, cut) : uint2(1, 1);
    for (uint j = 0; j < split.y; ++j) {
        for (uint i = 0; i < split.x; ++i) {
            if (slot >= end) {
                return false;
            }
            const float2 offset = (float2(float(i), float(j)) + 0.5) / float2(split) - 0.5;
            const float2 at = centre + offset * t.cell;
            const float3 plane = m2sBaryOf(t, at);
            const float3 flat = m2sFlatAt(t, plane);
            const float3 flatNormal = m2sNormalAt(t, plane);
            const float height = m2sHeightAt(t, plane);
            const M2sRelief r = m2sReliefAt(t, at, t.cell * 0.5 / float2(split));
            float3 normal = cross(r.alongU, r.alongV);
            normal = dot(normal, normal) > 1.0e-30 ? normalize(normal) : flatNormal;
            if (dot(normal, flatNormal) < 0.0) {
                normal = -normal;
            }
            float3 tangent = r.alongU - normal * dot(normal, r.alongU);
            tangent = dot(tangent, tangent) > 1.0e-30 ? normalize(tangent) : t.tangent;
            // Its share of the stretched patch: the flat cell's size, as
            // long as the relief made it, over the gaussians it went to.
            // Where the split was capped, no longer than an uncapped
            // share: a pole of the texture coordinates stretches without
            // bound, and sized by that, a gaussian there was a spike
            // metres long across the frame. A gap is the lesser wrong.
            const float2 across =
                t.scale.xy * min(r.stretch, float2(split) * 1.25) / float2(split);
            const float3 scale = float3(across, min(across.x, across.y) * params.flatness);
            if (m2sWrite(triangle, t, slot, plane, flat + flatNormal * height, normal, tangent, scale,
                         mask, flat, flatNormal, height)) {
                ++slot;
            }
        }
    }
    return true;
}

/// FEWER GAUSSIANS WHERE THE SURFACE IS THE SAME.
///
/// A cell is a gaussian wherever the surface is, and most of a surface is
/// the same from one cell to the next: a painted panel, a flat cobble top, a
/// wall. What a gaussian carries there is carried as well by one gaussian of
/// four cells, or of sixty-four. So a triangle is walked as a tree of blocks
/// aligned to the cell grid -- 2^simplifyLevels cells a side at the top, down
/// to one -- and a block becomes one gaussian of its own size when it lies
/// wholly inside the triangle and, over every cell centre in it, what the
/// maps say moves by no more than `simplify`: the colour, metallic and
/// roughness, what it gives off, the cut-out (which must also stand above the cut everywhere),
/// the shading normal with its normal map, and the relief's normal (with no
/// cell of it stretched enough to split). Otherwise it goes down to its four
/// children, and a single cell is what it always was.
///
/// A block's gaussian is `size` cells wide where a cell's is one, so they
/// overlap their neighbours as a cell's do and a surface covered by either is
/// covered as much. The count and the emit walk the same tree through this
/// one function, so they ask the same questions in the same order.
static const uint kBlockStack = 16;

/// The cell's place in the triangle's walk, where it has one.
bool m2sCellIndex(const M2sTriangle t, int2 cell, out uint k) {
    const int2 at = cell - t.first;
    k = 0;
    if (at.x < 0 || at.y < 0 || uint(at.x) >= t.span.x || uint(at.y) >= t.span.y) {
        return false;
    }
    k = uint(at.y) * t.span.x + uint(at.x);
    return k < t.cells;
}

/// What the maps say at a point of the projection, as far as merging asks.
struct M2sLook {
    float3 colour;
    float2 mr;
    float  mask;
    float3 normal;   // the shading normal: interpolated, then the normal map's
    float3 relief;   // the relief's normal, the flat one without a relief
    float  stretch;  // the relief's larger stretch at one cell
    float3 emission; // what it gives off
};

M2sLook m2sLookAt(const M2sTriangle t, float2 at) {
    M2sLook l;
    const float3 bary = m2sBaryOf(t, at);
    const float2 uv = m2sUvAt(t, bary);
    const float2 uv2 = m2sUv2At(t, bary);
    l.colour = params.materialColour.xyz;
    if (params.hasAlbedo != 0) {
        l.colour *= sampleWrapped(albedo, params.albedoWidth, params.albedoHeight, params.albedoStride,
                                  params.albedoUv2 != 0 ? uv2 : uv).xyz;
    }
    l.mr = float2(params.metallic, params.roughness);
    if (params.hasMetallicRoughness != 0) {
        const float4 texel = sampleWrapped(metallicRoughness, params.mrWidth, params.mrHeight, params.mrStride,
                                           params.mrUv2 != 0 ? uv2 : uv);
        l.mr *= float2(texel.z, texel.y);
    }
    l.mask = m2sMaskAt(t, bary);
    const float3 flat = m2sNormalAt(t, bary);
    l.normal = flat;
    if (params.hasNormal != 0) {
        const float4 texel = sampleWrapped(normalMap, params.normalWidth, params.normalHeight,
                                           params.normalStride, params.normalUv2 != 0 ? uv2 : uv);
        const float3 fromMap = normalize(texel.xyz * 2.0 - 1.0);
        const float3 straight = m2sMapTangent(t, flat);
        const float3 bitangent = cross(flat, straight);
        l.normal = normalize(straight * fromMap.x + bitangent * fromMap.y + flat * fromMap.z);
    }
    l.emission = m2sEmissionAt(t, bary);
    l.relief = flat;
    l.stretch = 1.0;
    if (params.displaceRefine != 0) {
        const M2sRelief r = m2sReliefAt(t, at, float2(t.cell * 0.5));
        const float3 raised = cross(r.alongU, r.alongV);
        l.relief = dot(raised, raised) > 1.0e-30 ? normalize(raised) : flat;
        if (dot(l.relief, flat) < 0.0) {
            l.relief = -l.relief;
        }
        l.stretch = max(r.stretch.x, r.stretch.y);
    }
    return l;
}

/// Whether a block of `size` cells a side at `origin` is one gaussian.
bool m2sBlockIsOne(const M2sTriangle t, int2 origin, uint size) {
    uint first;
    uint last;
    if (!m2sCellIndex(t, origin, first) || !m2sCellIndex(t, origin + int2(int(size) - 1), last)) {
        return false;   // part of it is past the walk's bound
    }
    // Wholly inside, and so is all its gaussian reaches -- a block past each
    // side: the triangle's plane and coordinates go on past its edge, but the
    // surface may not, and at a mesh's border a merged block's tail hung in
    // the air beyond it. All four corners of that, with a margin, so that a
    // corner on the edge two triangles share is nobody's to merge.
    const float margin = 1.0e-4;
    for (uint c = 0; c < 4; ++c) {
        const int2 corner = origin - int2(int(size)) + int2(int((c & 1u) * size * 3), int((c >> 1) * size * 3));
        const float3 bary = m2sBaryOf(t, float2(corner) * t.cell);
        if (bary.x < margin || bary.y < margin || bary.z < margin) {
            return false;
        }
    }
    const float tolerance = params.simplify;
    float3 colourLow = float3(3.4e38);
    float3 colourHigh = float3(-3.4e38);
    float2 mrLow = float2(3.4e38);
    float2 mrHigh = float2(-3.4e38);
    float maskLow = 3.4e38;
    float maskHigh = -3.4e38;
    float3 emissionLow = float3(3.4e38);
    float3 emissionHigh = float3(-3.4e38);
    float3 normalFirst = float3(0.0);
    float3 reliefFirst = float3(0.0);
    // OVER WHAT THE GAUSSIAN REACHES, NOT ONLY OVER THE BLOCK. A block's
    // gaussian is as wide as the block, as a cell's is as wide as a cell, and
    // its tail reaches a block past each side: judged on the block alone, a
    // cobble's flat top merged right up to the mortar and the mortar came out
    // blurred a block wide. So the cells a block beyond each side must agree
    // as well -- read on the triangle's own plane and coordinates, which go on
    // past its edge. The block itself is read first: it is where a block most
    // often fails, and the cheaper place to find out.
    const int reach = int(size);
    for (uint pass = 0; pass < 2; ++pass) {
    const int from = pass == 0 ? 0 : -reach;
    const int to = pass == 0 ? int(size) : int(size) + reach;
    for (int j = from; j < to; ++j) {
        for (int i = from; i < to; ++i) {
            const bool inBlock = i >= 0 && j >= 0 && i < int(size) && j < int(size);
            if (pass == 1 && inBlock) {
                continue;   // read in the first pass
            }
            const M2sLook l = m2sLookAt(t, (float2(origin + int2(i, j)) + 0.5) * t.cell);
            if (params.opacityChannel != 0 && !(l.mask >= params.opacityCut)) {
                return false;   // a hole in it: the cells say where
            }
            if (l.stretch * 0.8 > 1.0) {
                return false;   // a cell the relief would split
            }
            if (pass == 0 && i == 0 && j == 0) {
                normalFirst = l.normal;
                reliefFirst = l.relief;
            } else if (length(l.normal - normalFirst) > tolerance || length(l.relief - reliefFirst) > tolerance) {
                return false;
            }
            colourLow = min(colourLow, l.colour);
            colourHigh = max(colourHigh, l.colour);
            mrLow = min(mrLow, l.mr);
            mrHigh = max(mrHigh, l.mr);
            maskLow = min(maskLow, l.mask);
            maskHigh = max(maskHigh, l.mask);
            emissionLow = min(emissionLow, l.emission);
            emissionHigh = max(emissionHigh, l.emission);
            if (any(colourHigh - colourLow > tolerance) || any(mrHigh - mrLow > tolerance) ||
                maskHigh - maskLow > tolerance || any(emissionHigh - emissionLow > tolerance)) {
                return false;
            }
        }
    }
    }
    return true;
}

/// One block's gaussian: at its centre, `size` cells wide, stood on the relief
/// where there is one.
bool m2sBlockEmit(uint triangle, const M2sTriangle t, int2 origin, uint size, inout uint slot, uint end) {
    if (slot >= end) {
        return false;
    }
    const float2 centre = (float2(origin) + float(size) * 0.5) * t.cell;
    const float3 bary = m2sBaryOf(t, centre);
    const float mask = m2sMaskAt(t, bary);
    const float3 flat = m2sFlatAt(t, bary);
    const float3 flatNormal = m2sNormalAt(t, bary);
    float3 scale = float3(t.scale.xy * float(size), 0.0);
    if (params.displaceRefine == 0) {
        scale.z = min(scale.x, scale.y) * params.flatness;
        if (m2sWrite(triangle, t, slot, bary, flat, flatNormal, t.tangent, scale, mask, flat, flatNormal, 0.0)) {
            ++slot;
        }
        return true;
    }
    const float height = m2sHeightAt(t, bary);
    const M2sRelief r = m2sReliefAt(t, centre, float2(t.cell * float(size) * 0.5));
    float3 normal = cross(r.alongU, r.alongV);
    normal = dot(normal, normal) > 1.0e-30 ? normalize(normal) : flatNormal;
    if (dot(normal, flatNormal) < 0.0) {
        normal = -normal;
    }
    float3 tangent = r.alongU - normal * dot(normal, r.alongU);
    tangent = dot(tangent, tangent) > 1.0e-30 ? normalize(tangent) : t.tangent;
    scale.xy *= min(r.stretch, float2(1.25));
    scale.z = min(scale.x, scale.y) * params.flatness;
    if (m2sWrite(triangle, t, slot, bary, flat + flatNormal * height, normal, tangent, scale, mask, flat,
                 flatNormal, height)) {
        ++slot;
    }
    return true;
}

/// The walk, for the count (`write` false: how many) and for the emit (the
/// same, written from `slot` up to `end`).
uint m2sWalkBlocks(uint triangle, const M2sTriangle t, bool write, inout uint slot, uint end, inout uint capped) {
    const uint levels = min(params.simplifyLevels, 5u);   // the stack holds 1 + 3 * 5
    const uint top = 1u << levels;
    const int2 low = int2(floor(float2(t.first) / float(top)));
    const int2 high = int2(floor(float2(t.first + int2(t.span) - 1) / float(top)));
    uint count = 0;
    int2 stackOrigin[kBlockStack];
    uint stackLevel[kBlockStack];
    for (int by = low.y; by <= high.y; ++by) {
        for (int bx = low.x; bx <= high.x; ++bx) {
            uint depth = 0;
            stackOrigin[0] = int2(bx, by) * int(top);
            stackLevel[0] = levels;
            depth = 1;
            while (depth > 0) {
                --depth;
                const int2 origin = stackOrigin[depth];
                const uint level = stackLevel[depth];
                if (level == 0) {
                    uint k;
                    float3 bary;
                    if (!m2sCellIndex(t, origin, k) || !m2sCellInside(t, k, bary) || !m2sCovered(t, bary)) {
                        continue;
                    }
                    if (params.displaceRefine != 0) {
                        bool cut;
                        const uint2 split = m2sSplit(t, m2sCellCentre(t, k), cut);
                        count += split.x * split.y;
                        capped += cut ? 1u : 0u;
                    } else {
                        count += 1;
                    }
                    if (write && !m2sCellEmit(triangle, t, m2sCellCentre(t, k), bary, m2sMaskAt(t, bary), true,
                                              slot, end)) {
                        return count;
                    }
                    continue;
                }
                const uint size = 1u << level;
                if (m2sBlockIsOne(t, origin, size)) {
                    count += 1;
                    if (write && !m2sBlockEmit(triangle, t, origin, size, slot, end)) {
                        return count;
                    }
                    continue;
                }
                // Its four children, the first on top so the walk is in order.
                const int half = int(size / 2);
                for (int c = 3; c >= 0; --c) {
                    stackOrigin[depth] = origin + int2((c & 1) * half, (c >> 1) * half);
                    stackLevel[depth] = level - 1;
                    ++depth;
                }
            }
        }
    }
    return count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void m2sEmit(uint3 tid: SV_DispatchThreadID) {
    const uint triangle = tid.x;
    if (triangle >= params.triangles) {
        return;
    }
    if (triangle < params.firstTriangle || triangle >= counters[4]) {
        return;   // an earlier slice's, or the budget cut into it: the next slice's
    }
    if (params.fibre != 0) {
        const uint first = cellCounts[countAt(triangle)];
        const uint last = min(triangle + 1 < params.triangles ? cellCounts[countAt(triangle + 1)] : counters[0],
                              params.maxSplats);
        m2sFibreEmit(triangle, first, last);
        return;
    }
    const M2sTriangle t = m2sTriangleOf(triangle);
    if (!t.valid) {
        return;
    }

    // Where this triangle's gaussians go, which the scan settled. A budget
    // too small then keeps the first of them, in the mesh's own order, and
    // not whichever ones won a race.
    uint slot = cellCounts[countAt(triangle)];
    // AND WHERE THEY END, which is where the next triangle's start: this
    // kernel writes the slots the count gave it, no more and no fewer.
    //
    // The two passes ask the same questions of the same functions, and they
    // are still two kernels, which the compiler contracts and fuses each its
    // own way. A cell centre exactly on the edge two triangles share -- a
    // quad's diagonal on a grid that halves it -- came out inside for the
    // count and outside for the emit once the emit changed shape: three
    // slots given, two written, and the third a gaussian of zero size at the
    // origin. Where the relief splits a cell, `ceil` of a stretch is the same
    // kind of edge. So the emit stops at its last slot, and a slot it has
    // nothing for is written as a gaussian that stops nothing.
    const uint end = min(triangle + 1 < params.triangles ? cellCounts[countAt(triangle + 1)] : counters[0],
                         params.maxSplats);

    // The tree of blocks, where the caller asked for fewer gaussians; a
    // triangle it finds nothing in falls through to the one at its middle.
    if (params.simplify > 0.0) {
        uint none = 0;
        uint probe = 0;
        if (m2sWalkBlocks(triangle, t, false, probe, 0u, none) > 0) {
            m2sWalkBlocks(triangle, t, true, slot, end, none);
            const float3 middle = float3(1.0 / 3.0);
            while (slot < end) {
                m2sWrite(triangle, t, slot, middle, m2sFlatAt(t, middle), m2sNormalAt(t, middle), t.tangent,
                         t.scale, 0.0, m2sFlatAt(t, middle), m2sNormalAt(t, middle), 0.0);
                ++slot;
            }
            return;
        }
    }

    // Whether any cell caught it at all; one that caught none is worth a
    // gaussian at its middle (m2sCount says why).
    bool caught = false;
    for (uint k = 0; k < t.cells; ++k) {
        float3 bary;
        if (m2sCellInside(t, k, bary) && m2sCovered(t, bary)) {
            caught = true;
            break;
        }
    }
    const uint walk = caught ? t.cells : 1u;
    for (uint k = 0; k < walk; ++k) {
        float3 bary = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        if (caught && !m2sCellInside(t, k, bary)) {
            continue;   // the cell's centre is outside this triangle
        }
        // THE CUT-OUT'S VALUE IS THE SURFACE'S COVERAGE, not a yes or a no.
        // A feather's barb is a texel of alpha 0.3, and a surface covering
        // 0.3 is what blends the way the card did; cut at a half, every barb
        // was either a whole gaussian or nothing. What one gaussian of the
        // stack takes for it is m2sCoverageAlpha's -- unless the cut is a
        // threshold, where what is kept is whole.
        const float mask = params.opacityChannel != 0 ? m2sMaskAt(t, bary) : 1.0;
        if (params.opacityChannel != 0 && !(mask >= params.opacityCut)) {
            continue;   // the cut-out says there is no surface here
        }
        const float2 centre = caught ? m2sCellCentre(t, k) : t.oa + t.edge1 * bary.y + t.edge2 * bary.z;
        if (!m2sCellEmit(triangle, t, centre, bary, mask, caught, slot, end)) {
            return;
        }
    }
    // What the count gave and nothing here filled: at the triangle's middle,
    // its own size, and clear.
    const float3 middle = float3(1.0 / 3.0);
    while (slot < end) {
        m2sWrite(triangle, t, slot, middle, m2sFlatAt(t, middle), m2sNormalAt(t, middle), t.tangent, t.scale,
                 0.0, m2sFlatAt(t, middle), m2sNormalAt(t, middle), 0.0);
        ++slot;
    }
}

/// A HALF-OCTAVE BIN of a positive number: bin `b` holds `2^((b - 16) / 2)`
/// up to the next, the first everything below `2^-8` (and nothing), the last
/// everything past `2^3.5`. `mesh2splat_cells` reads them back the same way.
uint m2sMeasureBin(float x) {
    if (!(x > 0.0)) {
        return 0u;
    }
    return uint(clamp(int(floor(2.0 * log2(x))) + 16, 0, int(kMeasureBins) - 1));
}

/// Brightness as the eye spaces it, near enough: the root of the luminance.
float m2sPerceived(float3 colour) {
    return sqrt(max(dot(colour, float3(0.2126, 0.7152, 0.0722)), 0.0));
}

/// WHAT A TRIANGLE ASKS OF THE DENSITY, measured where a run counts
/// (`measure`), one thread a triangle, weighed by its area in sixteenths of
/// a cell (one at least, so a triangle finer than a cell is not nothing, and
/// at most 1024, so a piece's sums stay inside a word):
///
/// - how far its normal turns across one cell: the shape operator's larger
///   principal curvature (`m2sShape`, the corners' normals apart over their
///   positions apart) times the cell -- a chrome strip's turn is what a
///   reflection sweeps across a gaussian;
/// - where it has an albedo map, how big a texel of it is against the cell
///   (its area in the world over its area in texels), counted only where the
///   map moves across that cell: four by four samples of the albedo over one
///   cell at the triangle's middle, their spread in perceived brightness past
///   `detailFloor`. A brushed metal's fine grain moves by a few thousandths
///   and a decal's letters by tenths.
///
/// `mesh2splat_cells` turns the histograms into a piece's finer cell.
[shader("compute")]
[numthreads(64, 1, 1)]
void m2sMeasure(uint3 tid: SV_DispatchThreadID) {
    const uint triangle = tid.x;
    if (triangle >= params.triangles || triangle < params.firstTriangle) {
        return;
    }
    const M2sTriangle t = m2sTriangleOf(triangle);
    if (!t.valid) {
        return;
    }
    const float area = 0.5 * length(cross(t.b - t.a, t.c - t.a));
    const float cellWorld = max(t.cellWorld, 1.0e-20);
    const uint weight = uint(clamp(area / (cellWorld * cellWorld) * 16.0 + 0.5, 1.0, 1024.0));

    const float3 u = t.tangent;
    const float3 v = normalize(cross(t.geometric, u));
    const float3 shape = m2sShape(t, u, v);
    const float mean = 0.5 * (shape.x + shape.z);
    const float apart = sqrt(0.25 * (shape.x - shape.z) * (shape.x - shape.z) + shape.y * shape.y);
    const float curvature = abs(mean) + apart;
    InterlockedAdd(counters[kCurvatureAt + m2sMeasureBin(curvature * cellWorld)], weight);
    InterlockedAdd(counters[kWeightAt], weight);

    if (params.hasAlbedo == 0 || params.albedoWidth == 0 || params.albedoHeight == 0) {
        return;
    }
    const bool second = params.albedoUv2 != 0;
    const float2 st0 = second ? t.t0 : float2(t.p0.w, t.n0.w);
    const float2 st1 = second ? t.t1 : float2(t.p1.w, t.n1.w);
    const float2 st2 = second ? t.t2 : float2(t.p2.w, t.n2.w);
    const float2 d1 = st1 - st0;
    const float2 d2 = st2 - st0;
    const float texels = 0.5 * abs(d1.x * d2.y - d1.y * d2.x) * float(params.albedoWidth) * float(params.albedoHeight);
    if (!(texels > 1.0e-12)) {
        return;   // a map with no extent on this triangle says nothing about its size
    }
    const float texel = sqrt(area / texels);
    const float across = cellWorld / max(texel, 1.0e-20);   // texels a cell
    const float2 side = float2(across / float(params.albedoWidth), across / float(params.albedoHeight));
    const float2 middle = (st0 + st1 + st2) / 3.0;
    float sum = 0.0;
    float squares = 0.0;
    for (uint j = 0; j < 4; ++j) {
        for (uint i = 0; i < 4; ++i) {
            const float2 at = middle + ((float2(float(i), float(j)) + 0.5) / 4.0 - 0.5) * side;
            const float4 texel4 = sampleWrapped(albedo, params.albedoWidth, params.albedoHeight, params.albedoStride, at);
            const float b = m2sPerceived(texel4.xyz * params.materialColour.xyz);
            sum += b;
            squares += b * b;
        }
    }
    const float average = sum / 16.0;
    const float spread = sqrt(max(squares / 16.0 - average * average, 0.0));
    if (spread > params.detailFloor) {
        InterlockedAdd(counters[kTexelAt + m2sMeasureBin(texel / cellWorld)], weight);
        InterlockedAdd(counters[kDetailAt], weight);
    }
}
