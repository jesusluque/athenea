// Copyright (c) 2026 jesus luque.
//
// Per pixel: its tile's splats, nearest first, until the pixel is opaque.
module splat_blend;
import athenea.common.color;
import athenea.common.packing;
import athenea.splat.frame;
import athenea.common.octahedral;
import athenea.light.environment;
import athenea.splat.splat_relight;
import athenea.splat.splat_trace;

StructuredBuffer<uint>      ranges;
StructuredBuffer<uint>      pairSplats;
StructuredBuffer<ProjRecord> proj;
// A slot each, read where the record is marked (kSlopeMark, kSharpMark); a
// sharp record's base polish and its sun weights after them, from
// `params.polishPlane` (splat_project).
StructuredBuffer<uint4>     slopes;
// The first dome's prefiltered sky, which a sharp lobe reads per pixel
// (kSharpMark; athenea/light/environment.slang). Bound whether or not one is.
StructuredBuffer<uint>      envTexels;
// The first dome's sun, as env_sun hands it over: (direction, half angle), (irradiance, threshold).
StructuredBuffer<float4>    envSun;
// What is under the splats: a rasterised point layer (or nothing: bound to a
// placeholder with params.hasUnder == 0). Linear, premultiplied, bottom row first.
StructuredBuffer<float4>    underColour;
StructuredBuffer<float>     underDepth;
// CRYPTOMATTE. `cryptoIds` is the id a projected slot carries (splat_project
// wrote it), `underCrypto` the id of the opaque layer under the splats, and
// `crypto` the matte itself: kCryptoSlots ids and coverages a pixel, three
// float4 (id, cov, id, cov) in descending coverage. All bound whether the
// frame keeps a matte or not: a name a shader declares must be bound.
StructuredBuffer<uint>      cryptoIds;
StructuredBuffer<uint>      underCrypto;
// WHAT EACH SPLAT GAVE THE FRAME, where params.contributionMode asks for it,
// summed over its pixels at its slot: the weight it blended with
// (transmittance times alpha) in 1/4096 of a pixel, or the squared error
// taking it away would leave, in 2^-24 as two words (low, high) a slot --
// GaussianPOP's and POTR's score
// (arXiv 2602.06830, 2601.14821): with C the pixel drawn whole
// (`finalColour`) and P what the walk holds once this splat is in, what is
// behind it is (C - P) / T', and the pixel without it changes by w (c - that).
// Bound whether it is counted or not.
//
// Or, mode 3, A MASK LIFTED TO THE GAUSSIANS (splat_lift.slang): two words a
// slot, the weight times this pixel's `liftMask` and the weight, in 1/1024 of
// a pixel -- every gaussian of the walk, not the few a trace names.
// Atomic<uint>, as every atomic of the raster is: WGSL has them only as a type.
RWStructuredBuffer<Atomic<uint>> contribution;
StructuredBuffer<float>     liftMask;
StructuredBuffer<float4>    finalColour;
RWStructuredBuffer<float4>  crypto;
// THE TRACE (splat_trace.slang): the gaussians each pixel is made of, kept by
// the entry points that say so. Bound whether the frame keeps one or not.
RWStructuredBuffer<uint>    trace;
// FEATURES BLENDED AS THE COLOUR IS, for a decoder that runs once a pixel
// rather than once a gaussian (athenea/neural/neural_pixel.slang): what each
// projected slot carries, `featureWords` uints of two halves each
// (`slotFeatures`), summed by the walk with the weights it blends the colour
// with into `features`, a plane a word as the matte is. Kept by the entry
// points that say so, each for its own count of words: the sums are registers
// a pixel, and a walk that keeps none has none. Bound whether or not.
// THE MATTE, SUMMED BY THE WALK ITSELF. What a lift told each gaussian
// (splat_lift.slang: two words a slot, weight times mask and weight) is read
// as the gaussian is blended, and a pixel is in the matte as far as every
// gaussian of its walk is -- not the four a trace names and a guess for the
// rest. A gaussian no lifting camera saw is still a guess (the share of the
// pixel's known ones), but it is the only one left. One float a pixel into
// `matteOut`; kept by the entry points that say so. Bound whether or not.
StructuredBuffer<uint>      slotLift;
RWStructuredBuffer<float>   matteOut;
StructuredBuffer<uint>      slotFeatures;
RWStructuredBuffer<uint>    features;
static const uint kFeatureWordsMost = 16;
RWStructuredBuffer<float4>  colour;   // width * height, premultiplied, linear
RWStructuredBuffer<float>   depth;    // width * height
ConstantBuffer<FrameParams> params;

/// How many ids a pixel can name. Six is the Cryptomatte specification's
/// three layers of two ranks: past that the lightest is dropped, which is
/// what every renderer that writes the format does.
static const uint kCryptoSlots = 6;

/// The matte a pixel builds as the walk goes: an id's coverage is the sum of
/// the weights (transmittance * alpha) of everything with that id, which is
/// exactly the alpha that id contributed to the pixel. Held in registers, so
/// the loop costs a search over six and no memory.
struct CryptoList {
    uint  ids[kCryptoSlots];
    float weights[kCryptoSlots];

    [[mutating]] void add(uint id, float weight) {
        // Id 0 is nothing named: a capture with no ancestry, a point, the
        // background. `cryptomatteId` never returns it (the fixup moves a
        // hash of zero off it), so it is free to mean absence, and what it
        // covers is simply missing from the matte rather than called
        // something it is not.
        if (weight <= 0.0 || id == 0) {
            return;
        }
        uint lightest = 0;
        for (uint k = 0; k < kCryptoSlots; ++k) {
            if (ids[k] == id && weights[k] > 0.0) {
                weights[k] += weight;
                return;
            }
            if (weights[k] < weights[lightest]) {
                lightest = k;
            }
        }
        // A free slot is one whose weight is still zero, so the same test
        // finds it; a full list gives up its lightest rank, and only if this
        // one outweighs it.
        if (weight > weights[lightest]) {
            ids[lightest] = id;
            weights[lightest] = weight;
        }
    }

    /// Ranks in descending coverage, written as (id, cov) pairs.
    void write(uint at, uint pixels) {
        uint order[kCryptoSlots];
        for (uint k = 0; k < kCryptoSlots; ++k) {
            order[k] = k;
        }
        for (uint i = 1; i < kCryptoSlots; ++i) {
            const uint pick = order[i];
            uint j = i;
            while (j > 0 && weights[order[j - 1]] < weights[pick]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = pick;
        }
        for (uint layer = 0; layer < kCryptoSlots / 2; ++layer) {
            const uint a = order[layer * 2];
            const uint b = order[layer * 2 + 1];
            crypto[layer * pixels + at] =
                float4(weights[a] > 0.0 ? bit_cast<float>(ids[a]) : 0.0, max(weights[a], 0.0),
                       weights[b] > 0.0 ? bit_cast<float>(ids[b]) : 0.0, max(weights[b], 0.0));
        }
    }
};

/// The walk, with `composite` a constant at each call site: the splat-only
/// entry point folds the disc and under-layer branches away. Both cost the
/// blend -- the hottest loop in the engine -- half as much again when they
/// are live in a frame that has neither.
// A TILE'S SPLATS, READ ONCE FOR ITS 256 PIXELS. The group is the tile
// (16 x 16 threads): it loads the next 256 of the tile's records into group
// memory together, and every pixel walks them from there, rather than each of
// the 256 reading every record through `pairSplats` on its own. A pixel that
// is done still loads for the others; the group stops loading when all are.
static const uint kBatch = kTile * kTile;
groupshared ProjRecord sRecords[kBatch];

/// WHERE A PIXEL'S RAY MEETS A SURFEL, as a power: the squared radius in the
/// disc's own axes at the point the ray crosses its plane (Huang et al. 2024,
/// ray-splat intersection: the pixel's two planes x = px and y = py, pulled
/// back through the disc's 3x3 map to the screen, meet in one point of the
/// disc's plane, their cross product). Then the screen filter: the larger of
/// the disc and a gaussian of sigma sqrt(2)/2 pixel round the centre, which
/// keeps a disc seen edge on from thinning into aliasing (agreed with
/// sparkwebGPU, which draws the same files). A ray along the plane meets
/// nothing but the filter.
static const float kHardOverlap = 2.0;

float surfelPower(ProjRecord record, float2 pixel, float2 d) {
    const uint4 w = record.surfel;
    const float3 hu = float3(lowHalf(w.x), highHalf(w.x), lowHalf(w.y));
    const float3 hv = float3(highHalf(w.y), lowHalf(w.z), highHalf(w.z));
    const float z = record.screen.z;
    const float3 hc = params.orthographic != 0 ? float3(record.screen.xy, 1.0)
                                               : float3(record.screen.xy * z, z);
    const float3 rowX = float3(hu.x, hv.x, hc.x);
    const float3 rowY = float3(hu.y, hv.y, hc.y);
    const float3 rowW = float3(hu.z, hv.z, hc.z);
    const float3 uv = cross(rowX - pixel.x * rowW, rowY - pixel.y * rowW);
    const float filter = 2.0 * dot(d, d);   // |d|^2 / sigma^2, sigma^2 = 1/2
    if (!(abs(uv.z) > 1.0e-20)) {
        return filter;
    }
    const float2 at = uv.xy / uv.z;
    // A hard surfel (packing's): |u|^p + |v|^p, the gaussian's at p = 2 --
    // held at 0 out to where it would have fallen to 1 / kHardOverlap, so
    // that two hard merges side by side overlap where they meet rather than
    // leaving their seam at 0.85 of a cover (a grid of cracks on the
    // Corvette's paint, q14).
    const float p = asfloat(w.w);
    const float own = p > 2.0 ? max(pow(abs(at.x), p) + pow(abs(at.y), p) - 2.0 * log(kHardOverlap), 0.0)
                              : dot(at, at);
    return min(own, filter);
}
/// A MEDIUM'S GAUSSIAN AT THIS PIXEL (splat_volume.slang): 1 - exp(-tau), tau
/// the optical depth of the pixel's ray through it in closed form -- the
/// chord its 3.5-deviation ellipsoid cuts, from the camera to `tFar`, the
/// opaque layer under the splats where there is one.
float volumeAlpha(ProjRecord record, uint4 extra, float2 pixel, float tFar) {
    const float3 r = float3((pixel.x - params.centreX) / params.focalX, (pixel.y - params.centreY) / params.focalY, 1.0);
    const float l00 = asfloat(record.surfel.x);
    const float l10 = asfloat(record.surfel.y);
    const float l20 = asfloat(record.surfel.z);
    const float l11 = asfloat(record.surfel.w);
    const float l21 = asfloat(extra.x);
    const float l22 = asfloat(extra.y);
    const float3 u = float3(l00 * r.x + l10 * r.y + l20 * r.z, l11 * r.y + l21 * r.z, l22 * r.z);
    const float3 m = record.colour.xyz;
    const float a = dot(u, u);
    if (!(a > 1.0e-30)) {
        return 0.0;
    }
    const float ts = dot(u, m) / a;
    const float3 off = ts * u - m;
    const float d2 = dot(off, off);
    if (d2 > record.screen.w) {
        return 0.0;
    }
    const float chord = sqrt(max(kVolumeTruncation - d2, 0.0) / a);
    const float t0 = max(ts - chord, 0.0);
    const float t1 = min(ts + chord, tFar);
    if (!(t1 > t0)) {
        return 0.0;
    }
    const float k = sqrt(0.5 * a);
    const float integral = exp(-0.5 * d2) * sqrt(3.14159265358979 / (2.0 * a)) *
                           (volumeErf(k * (t1 - ts)) - volumeErf(k * (t0 - ts)));
    const float tau = record.conic.w * length(r) * max(integral, 0.0);
    return 1.0 - exp(-tau);
}
groupshared uint       sSplats[kBatch];
// The colour's slope across the footprint, where the record is marked so
// (frame.slang's kSlopeMark): x then y, rgb each, as halves.
groupshared uint4      sSlopes[kBatch];
// How many of the group's pixels have stopped walking: an Atomic<T>, since
// WGSL has atomics only as a type. What the group then decides from it is
// read through sDoneAll and workgroupUniformLoad, the one read WGSL's
// uniformity analysis takes as the same for every thread -- a branch on group
// memory read any other way may not hold a barrier (Tint refuses it).
groupshared Atomic<uint> sDone;
groupshared uint         sDoneAll;

void blendPixel(uint3 tid, uint3 groupThread, uint3 group, bool composite, bool matte, bool traced, uint featureWords = 0u,
                bool lifted = false) {
    const uint px = tid.x;
    const uint py = tid.y;
    const uint lane = groupThread.y * kTile + groupThread.x;
    // Outside the image: no pixel, but a pair of hands for the loads.
    const bool inside = px < params.width && py < params.height;
    // The group is the tile. Taken from the group's id, not the pixel's, so
    // the walk's bounds are uniform across the group: the loop below holds
    // barriers, and WGSL allows those only under uniform control flow.
    const uint tile = group.y * params.tilesX + group.x;
    const uint start = ranges[tile * 2];
    const uint end = ranges[tile * 2 + 1];
    const float2 pixel = float2(float(px) + 0.5, float(py) + 0.5);

    const uint at = inside ? py * params.width + px : 0u;
    const bool under = inside && composite && params.hasUnder != 0;
    const float underZ = under ? underDepth[at] : 0.0;
    const bool underHit = under && underZ > 0.0;

    float3 rgb = float3(0.0);
    float transmittance = 1.0;
    // What a light catcher's own gaussians have left of each other (it never
    // takes from `transmittance`).
    float lampTransmittance = 1.0;
    float depthSum = 0.0;
    float depthAt = -1.0;
    // ONE SURFACE'S GAUSSIANS, BY HOW NEAR AND NOT BY THEIR ORDER (params.surfaceNearest over 0;
    // RenderSettings::surfaceNearest says why). A run is the gaussians that follow one another within 2 %
    // of the first one's depth: what it covers is what the blend took from the transmittance over it, and
    // its colour the members' weighed by opacity and by how near their centres are to the pixel, the
    // nearest so far at one (the sums are scaled down when a nearer one comes, so no weight underflows
    // however far the centres are).
    const bool nearest = params.surfaceNearest > 0.0;
    float runFrom = 1.0;       // the transmittance the run began with
    float runWeight = 0.0;
    float3 runColour = float3(0.0);
    float runZ = 0.0;
    float runLeast = 0.0;      // the least squared distance of a centre so far
    // What ends the walk from behind: the raster under-layer, or the first
    // opaque disc. Either is a linear colour composited under the splats'
    // contribution, which is linear too -- the same arithmetic whichever route drew
    // the points, which is what lets the two routes agree.
    bool opaqueHit = false;
    float4 opaqueColour = float4(0.0);
    float opaqueZ = 0.0;
    uint opaqueId = 0;
    CryptoList list;
    if (matte) {
        for (uint k = 0; k < kCryptoSlots; ++k) {
            list.ids[k] = 0;
            list.weights[k] = 0.0;
        }
    }
    // Cleared whether the walk keeps a trace or not: a walk that keeps none never reads it, and the
    // compiler is told so by `traced` being a constant.
    TraceList traceList;
    traceList.clear();
    float matteInside = 0.0;   // weight times share, over the gaussians a lift told
    float matteKnown = 0.0;    // their weight
    float matteUntold = 0.0;   // the weight of those it did not
    float featureSums[kFeatureWordsMost * 2];
    for (uint c = 0; c < featureWords * 2; ++c) {
        featureSums[c] = 0.0;
    }
    bool done = !inside;
    for (uint first = start; first < end; first += kBatch) {
        // Stop loading once every pixel of the tile has stopped walking.
        if (lane == 0) {
            sDone.store(0u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (done) {
            sDone.add(1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            sDoneAll = sDone.load();
        }
        // workgroupUniformLoad is a barrier and a load on WGSL and a plain
        // load elsewhere, so the barrier is written for the others.
        GroupMemoryBarrierWithGroupSync();
        if (workgroupUniformLoad(sDoneAll) == kBatch) {
            break;
        }
        const uint mine = first + lane;
        if (mine < end) {
            const uint splat = pairSplats[mine];
            sSplats[lane] = splat;
            sRecords[lane] = proj[splat];
            const float mark = recordMark(sRecords[lane].colour.w);
            sSlopes[lane] = abs(mark - kSlopeMark) < 0.01 || abs(mark - kSharpMark) < 0.01 ||
                                    abs(mark - kVolumeMark) < 0.01
                                ? slopes[splat]
                                : uint4(0u);
        }
        GroupMemoryBarrierWithGroupSync();
        const uint count = min(kBatch, end - first);
        for (uint j = 0; j < count && !done; ++j) {
            const ProjRecord record = sRecords[j];
            // A sheet's record says its marker and how much it lets through
            // (frame.slang's sheetRecordMark); every other's, its marker.
            const float mark = recordMark(record.colour.w);
            const float share = recordTransmitShare(record.colour.w);
            const float4 screen = record.screen;
            // A shadow catcher lies on the layer under it, so its centre's
            // depth reads behind it as often as not: it is drawn where it is
            // within a percent and a half of that layer's depth -- the ground
            // it lies on, seen at a slant -- and not where something stands
            // in front of it (a mesh car's body over its own shadow, which
            // went black when every catcher gaussian was drawn).
            // A light catcher lies on it the same way (kLightCatcherMark).
            const bool adds = abs(mark - kLightCatcherMark) < 0.01;
            const bool catcher = abs(mark - kCatcherMark) < 0.01;
            const bool lying = (catcher || adds) && screen.z <= underZ * 1.015;
            // A medium's gaussian whose centre is behind the layer under the
            // splats may still reach in front of it: its chord is clipped
            // there (volumeAlpha), and the walk goes on.
            const bool medium = abs(mark - kVolumeMark) < 0.01;
            if (underHit && screen.z >= underZ && !lying && !medium) {
                done = true;
                break;
            }
            const float2 d = pixel - screen.xy;
            const float4 conic = record.conic;
            const float power = medium ? 0.0
                                : conic.w < 0.0 ? surfelPower(record, pixel, d)
                                                : conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y;
            if (power > screen.w) {
                continue;
            }
            if (composite && mark > 0.5) {
                opaqueHit = true;
                // A point of the opaque layer: linear, encoded here for a
                // display blend as a splat is at its projection.
                opaqueColour = float4(params.displayBlend != 0 ? linearToSrgb(record.colour.rgb)
                                                               : record.colour.rgb, 1.0);
                opaqueZ = screen.z;
                if (matte) {
                    opaqueId = cryptoIds[sSplats[j]];
                }
                done = true;
                break;
            }
            const float alpha = medium ? min(0.9999, volumeAlpha(record, sSlopes[j], pixel, underHit ? underZ : 3.0e38))
                                       : min(0.99, falloffAlpha(abs(conic.w), exp(-0.5 * power)));
            // A shadow catcher is not cut at 1/255: its faint gaussians are
            // a faint shadow (splat_project, kCatcherLeast). Nor is a
            // medium's: a smoke is thousands of faint gaussians in a row.
            if (medium ? !(alpha > 1.0e-7) : (alpha < 1.0 / 255.0 && !catcher)) {
                continue;
            }
            const float weight = transmittance * alpha;
            if (params.contributionMode == 1u) {
                contribution[sSplats[j]].add(uint(weight * 4096.0 + 0.5));
            } else if (params.contributionMode == 2u) {
                const float3 c = record.colour.xyz;
                const float after = transmittance * (1.0 - alpha * share);
                const float3 behind = (finalColour[at].rgb - (rgb + weight * c)) / max(after, 1.0e-4);
                const float3 change = weight * (c - behind);
                // In 2^-24 (a pixel capped at one), into two words: the low
                // one's carry into the high one, so that what a splat changes
                // by a hair in a thousand pixels still counts and what it
                // changes a lot in a thousand does not wrap round.
                const uint add = uint(min(dot(change, change), 1.0) * 16777216.0 + 0.5);
                uint before;
                before = contribution[sSplats[j] * 2].add(add);
                if (before + add < before) {
                    contribution[sSplats[j] * 2 + 1].add(1u);
                }
            } else if (params.contributionMode == 4u) {
                // What the frame's error asks of this gaussian's colour: the
                // pixel is the sum of weight times colour, so the derivative
                // of a loss with respect to the colour is the weight times
                // the loss's derivative at the pixel (`finalColour` here),
                // summed over its pixels. In 1 / kColourGradScale as three
                // signed words a slot (of four), rounded up or down by a hash so that
                // what is smaller than a step is not lost on average.
                const float3 g = weight * finalColour[at].rgb * kColourGradScale;
                for (uint c = 0; c < 3; ++c) {
                    const int step = int(floor(g[c] + hash01((at * 3u + c) ^ (sSplats[j] * 2654435761u))));
                    if (step != 0) {
                        contribution[sSplats[j] * 4 + c].add(uint(step));
                    }
                }
                // And the weight itself, a fourth word: what a term of the
                // loss that is the gaussian's own (not a pixel's) is weighed by.
                contribution[sSplats[j] * 4 + 3].add(uint(weight * kColourGradScale + 0.5));
            } else if (params.contributionMode == 3u) {
                const uint seen = uint(weight * 1024.0 + 0.5);
                if (seen != 0u) {
                    contribution[sSplats[j] * 2 + 1].add(seen);
                    const uint within = uint(weight * saturate(liftMask[at]) * 1024.0 + 0.5);
                    if (within != 0u) {
                        contribution[sSplats[j] * 2].add(within);
                    }
                }
            }
            // A LIGHT CATCHER ADDS: the lamps' light on the ground under it,
            // seen through what is in front, and nothing taken from behind --
            // no coverage, no depth, no matte.
            // Among themselves its gaussians blend as any layer does
            // (`lampTransmittance`), so the light is the patch's coverage of
            // it and not the sum of overlapping footprints.
            if (adds) {
                rgb += weight * lampTransmittance * record.colour.xyz;
                lampTransmittance *= 1.0 - alpha;
                continue;
            }
            if (matte) {
                list.add(cryptoIds[sSplats[j]], weight);
            }
            if (lifted) {
                const uint told = sSplats[j] * 2u;
                const uint seen = slotLift[told + 1u];
                if (seen != 0u) {
                    float share = float(slotLift[told]) / float(seen);
                    if (params.matteHard != 0) {
                        share = share > params.matteThreshold ? 1.0 : 0.0;
                    }
                    matteKnown += weight;
                    matteInside += weight * share;
                } else {
                    matteUntold += weight;
                }
            }
            if (featureWords != 0u) {
                const uint from = sSplats[j] * featureWords;
                for (uint c = 0; c < featureWords; ++c) {
                    const uint word = slotFeatures[from + c];
                    featureSums[c * 2] += weight * lowHalf(word);
                    featureSums[c * 2 + 1] += weight * highHalf(word);
                }
            }
            if (traced) {
                // Its slot is read only where it enters the list: most of a
                // walk does not, and the read is one more a gaussian a pixel.
                traceList.total += weight;
                if (weight > traceList.floor) {
                    traceList.enter(sSplats[j], weight);
                }
            }
            // A TX transfer's reflection turns across the footprint: the
            // colour at this pixel is the centre's plus its slope over the
            // step from the centre (splat_project's SplatSlope).
            float3 shade = record.colour.xyz;
            if (medium) {
                // A medium's record holds geometry in its colour; its
                // radiance is in its `slopes` slot.
                shade = float3(lowHalf(sSlopes[j].z), highHalf(sSlopes[j].z), lowHalf(sSlopes[j].w));
            } else if (abs(mark - kSlopeMark) < 0.01) {
                const uint3 w = sSlopes[j].xyz;
                const float3 slopeX = float3(lowHalf(w.x), highHalf(w.x), lowHalf(w.y));
                const float3 slopeY = float3(highHalf(w.y), lowHalf(w.z), highHalf(w.z));
                shade = max(shade + slopeX * d.x + slopeY * d.y, float3(0.0));
            } else if (abs(mark - kSharpMark) < 0.01) {
                // A SHARP LOBE, READ AT THIS PIXEL: the sky along the mirror
                // this pixel turns to, a step from the centre's, at the
                // lobe's own roughness (splat_project's sharp lobe). A
                // facade or the sun mirrored in a curved coat is drawn where
                // it falls inside the gaussian, not as the centre's reading
                // spread over all of it.
                const uint4 w = sSlopes[j];
                const float2 at = float2(lowHalf(w.x), highHalf(w.x)) + float2(lowHalf(w.y), highHalf(w.y)) * d.x +
                                  float2(lowHalf(w.z), highHalf(w.z)) * d.y;
                const float3 mirror = octDecode(saturate(at));
                float3 sky = float3(0.0);
                if (lowHalf(w.w) > 0.0) {
                    sky += lowHalf(w.w) * envRadiance(envTexels, 0u, mirror, highHalf(w.w), params.envBaseSide);
                }
                // The base's polish along the same mirror, its weight and
                // roughness read from memory: one record's for every pixel
                // of the tile, so it stays in cache.
                const uint4 p = slopes[params.polishPlane + sSplats[j]];
                const float3 polish = float3(lowHalf(p.x), highHalf(p.x), lowHalf(p.y));
                if (any(polish > float3(0.0))) {
                    sky += polish * envRadiance(envTexels, 0u, mirror, highHalf(p.y), params.envBaseSide);
                }
                // The sun, which the map does not hold: through each lobe at
                // this pixel's mirror (splat_relight's sunReflectPdf).
                const float4 disc = envSun[0];
                if (disc.w > 0.0) {
                    const float3 irradiance = envSun[1].rgb;
                    const float3 polishSun = float3(lowHalf(p.z), highHalf(p.z), lowHalf(p.w));
                    sky += irradiance * (polishSun * sunReflectPdf(mirror, disc.xyz, highHalf(p.y), disc.w) +
                                         highHalf(p.w) * sunReflectPdf(mirror, disc.xyz, highHalf(w.w), disc.w));
                }
                shade = max(shade + sky, float3(0.0));
            }
            if (nearest) {
                if (!(runWeight > 0.0 && abs(screen.z - runZ) <= 0.02 * runZ)) {
                    if (runWeight > 0.0) {
                        rgb += (runFrom - transmittance) * runColour / runWeight;
                    }
                    runFrom = transmittance;
                    runWeight = 0.0;
                    runColour = float3(0.0);
                    runZ = screen.z;
                }
                const float far = dot(d, d);
                if (!(runWeight > 0.0)) {
                    runLeast = far;
                } else if (far < runLeast) {
                    const float less = exp(-params.surfaceNearest * (runLeast - far));
                    runWeight *= less;
                    runColour *= less;
                    runLeast = far;
                }
                const float mine = alpha * exp(-params.surfaceNearest * (far - runLeast));
                runWeight += mine;
                runColour += mine * shade;
            } else {
                rgb += weight * shade;
            }
            depthSum += weight * screen.z;
            transmittance *= 1.0 - alpha * share;
            if (depthAt < 0.0 && 1.0 - transmittance >= params.depthThreshold) {
                depthAt = screen.z;
            }
            if (transmittance < 1e-4) {
                done = true;
                break;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!inside) {
        return;
    }
    if (nearest && runWeight > 0.0) {
        rgb += (runFrom - transmittance) * runColour / runWeight;
    }
    if (!opaqueHit && underHit) {
        opaqueHit = true;
        opaqueColour = underColour[at];
        // The layer under the splats is linear light; a display blend
        // composites over it encoded, as the splats are (FrameParams).
        if (params.displayBlend != 0) {
            opaqueColour.rgb = linearToSrgb(opaqueColour.rgb);
        }
        opaqueZ = underZ;
        if (matte && params.hasUnderCrypto != 0) {
            opaqueId = underCrypto[at];
        }
    }
    // What closed the walk takes the rest of the pixel: whatever light got
    // through the splats is its coverage, which is what makes the layer's
    // coverages sum to the pixel's alpha.
    if (matte) {
        list.add(opaqueId, opaqueHit ? transmittance : 0.0);
        list.write(at, params.width * params.height);
    }
    if (lifted) {
        const float share = matteKnown > 0.0 ? matteInside / matteKnown : 0.0;
        matteOut[at] = saturate(matteInside + matteUntold * share);
    }
    if (featureWords != 0u) {
        for (uint c = 0; c < featureWords; ++c) {
            features[c * params.width * params.height + at] = packHalves(featureSums[c * 2], featureSums[c * 2 + 1]);
        }
    }
    if (traced) {
        float depths[kTraceSlots];
        for (uint k = 0; k < kTraceSlots; ++k) {
            depths[k] = traceList.slots[k] != kTraceNone ? proj[traceList.slots[k]].screen.z : 0.0;
        }
        traceList.write(trace, at, params.width * params.height, opaqueHit ? transmittance : 0.0, depths);
    }

    const float coverage = 1.0 - transmittance;
    // Blended in linear light: every splat's colour was made linear when it
    // was projected (frame.slang), so nothing is decoded here.
    const float3 linearRgb = rgb;
    float4 behind = float4(params.bgR, params.bgG, params.bgB, params.bgA);
    if (opaqueHit) {
        behind = opaqueColour;
        depthSum += transmittance * opaqueZ;
        if (depthAt < 0.0) {
            depthAt = opaqueZ;
        }
    }
    const float total = opaqueHit ? 1.0 : coverage;
    float4 pixelColour = float4(linearRgb + transmittance * behind.rgb, coverage + transmittance * behind.w);
    if (params.displayBlend != 0) {
        // Summed encoded (FrameParams): the background was given linear, and
        // the pixel goes back to linear light once, unpremultiplied.
        if (!opaqueHit) {
            pixelColour.rgb = linearRgb + transmittance * linearToSrgb(behind.rgb);
        }
        pixelColour.rgb = pixelColour.w > 1.0e-6 ? srgbToLinear(pixelColour.rgb / pixelColour.w) * pixelColour.w
                                                 : float3(0.0);
    }
    colour[at] = pixelColour;
    depth[at] = params.depthMode == 0 ? (total > 1e-6 ? depthSum / total : 0.0) : max(depthAt, 0.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlend(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, false);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendComposite(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, true, false, false);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendCrypto(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, true, false);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendCompositeCrypto(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, true, true, false);
}

// The same four walks keeping a trace (splat_trace.slang).
[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendTrace(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, true);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendTraceComposite(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, true, false, true);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendTraceCrypto(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, true, true);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendTraceCompositeCrypto(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, true, true, true);
}

// The splat-only walk keeping feature sums, of 8, 16 and 32 channels.
[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendFeatures8(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, false, 4u);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendFeatures16(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, false, 8u);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendFeatures32(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, false, 16u);
}

// The splat-only and the composite walk summing a matte.
[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendMatte(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, false, false, false, 0u, true);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splatBlendMatteComposite(uint3 tid: SV_DispatchThreadID, uint3 groupThread: SV_GroupThreadID, uint3 group: SV_GroupID) {
    blendPixel(tid, groupThread, group, true, false, false, 0u, true);
}
