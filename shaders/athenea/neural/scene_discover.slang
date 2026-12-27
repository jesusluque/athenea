// Copyright (c) 2026 jesus luque.
//
// A SCENE FOUND A LOOK AT A TIME. A render is one camera's look at the world
// at one time, and what it gives is not only a picture: it is which gaussians
// that camera saw. `seen` keeps, a gaussian, the look that first saw it (0:
// none has), and the scene as it is known at a time is the gaussians the looks
// up to it found. The next look then adds only what was hidden from the ones
// before -- behind a column, round a corner -- and says how much of what it
// saw the world already held.
//
// What a look saw is what the blend says each gaussian gave its frame (its
// contribution, in 1/4096 of a pixel): a gaussian counts once it gave
// `threshold` of that.
module scene_discover;
import athenea.common.packing;

struct DiscoverParams {
    uint count;       // gaussians in the piece; or the words a clear walks
    uint base;        // the piece's first slot in the frame
    uint stamp;       // the look: what a gaussian found by it is stamped with
    uint threshold;   // in 1/4096 of a pixel
    uint upTo;        // discoverMask, discoverCount: the last look that counts
    uint drop;        // discoverMask: 1, and `seenRead` is a record of what is gone: those are what is not drawn (with `upTo`, those gone by that look)
    // discoverGone: a gaussian wider than `coarse` times its depth along the view (the row `viewZ` gives
    // it; 0: not asked) is coarser than the look that flagged its pixels, and goes on a fifth of its
    // weight rather than on most of it.
    float coarse;
    // discoverGone: with `most` over nothing, a gaussian is stamped only where this share of its weight
    // fell on flagged pixels, whatever its width: the rule for one that is refined and not gone -- a
    // parent a finer look covered part of stays the surface's where the look did not reach.
    float most;
    /// discoverGone: which of `counters` counts what is stamped -- 0 for a piece judged alone, and its
    /// place among them for pieces judged in one batch (Discovery::markGone with a batch).
    uint slot;
    float4 viewZ;
    // discoverCut: pixels a unit of x over z, the threshold in pixels, and the last look that counts
    // (`upTo`; 0: all).
    float focal; float threshold2;
    // discoverGather: over how much of the threshold's band a gaussian is moved towards what it was laid
    // over before that is drawn in its place (0: not moved; 1: from twice the threshold on).
    float morph; uint pad4;
    // discoverGone, `centred`: a gaussian goes only where the mask is set at the pixel its own middle falls
    // on -- the rows that take a point to the view (x, y; `viewZ` is the third), the lens and the mask's size.
    float4 viewX;
    float4 viewY;
    float lensX; float lensY; float middleX; float middleY;
    float repaintShare; uint linearCloud; uint pad6; uint pad7;   // centred 1: a colour off the frame's by this share is not the frame's (0: not asked)
    uint maskWidth; uint maskHeight; uint centred; float nearness;   // centred 1: gone; 2: refined. nearness: the share of its depth a surface may be off by
};

StructuredBuffer<uint>     contribution;   // a uint a slot, as the blend summed it
RWStructuredBuffer<uint>   seen;           // a uint a gaussian
RWStructuredBuffer<uint>   counters;       // found now, seen again, known up to `upTo`
StructuredBuffer<uint>     seenRead;
StructuredBuffer<uint>     lifted;         // two a slot: weight where a frame saw through, weight (1/1024 of a pixel)
StructuredBuffer<float4>   positions;      // xyz, opacity
StructuredBuffer<uint>     shape;          // four words a gaussian, as GpuSplats packs them
RWStructuredBuffer<float>  sizes;          // discoverSizes: a neural cloud's latents, a gaussian's size as its colour
RWStructuredBuffer<float4> positionsOut;
RWStructuredBuffer<uint>   cleared;
StructuredBuffer<uint>     refinedRead;    // discoverCut: the look that laid finer gaussians over each, 0 while it is the finest
StructuredBuffer<float4>   parentRead;     // discoverCut: what each was laid over: its colour (as a base colour is kept) and its width, 0 where over nothing
StructuredBuffer<float>    maskRead;       // discoverGone, `centred`: the mask a pixel, as it was carried to the gaussians
StructuredBuffer<float>    depthRead;      // and the frame's own depth a pixel (0: nothing there)
StructuredBuffer<uint>     harmonics;      // discoverGather: a cloud's, `stamp` words a gaussian
RWStructuredBuffer<uint>   shapeOut;
RWStructuredBuffer<uint>   harmonicsOut;
ConstantBuffer<DiscoverParams> params;

/// HOW WIDE A GAUSSIAN IS, as a look counts it: the middle of its three scales (a log). A disc made by a
/// look is as wide as the look's pixel across the way its surface falls from the eye, longer along it and
/// thin through it; its width is the pixel's, and that is the middle one. The largest is the stretch, and
/// by it every floor and every wall seen aslant read as coarser than the look that had just made them.
float discWidth(uint row) {
    const float a = lowHalf(shape[row + 1]);
    const float b = highHalf(shape[row + 1]);
    const float c = lowHalf(shape[row + 2]);
    return max(min(a, b), min(max(a, b), c));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void discoverClear(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < params.count) {
        cleared[tid.x] = 0u;
    }
}

/// What this look saw: stamped where no look had seen it, counted either way.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverMark(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count || contribution[params.base + i] < params.threshold) {
        return;
    }
    if (seen[i] == 0u) {
        seen[i] = params.stamp;
        InterlockedAdd(counters[0], 1u);
    } else {
        InterlockedAdd(counters[1], 1u);
    }
}

/// WHAT A FRAME SAW THROUGH IS GONE. A gaussian most of whose weight in the
/// scene's frame fell on pixels the new frame sees past is no longer there:
/// stamped with the look that says so, in a record of its own (`seen` here),
/// and drawn by nothing after.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverGone(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count || seen[i] != 0u) {
        return;
    }
    const uint through = lifted[(params.base + i) * 2];
    const uint whole = lifted[(params.base + i) * 2 + 1];
    // SEEN THROUGH AT ITS OWN MIDDLE, not at its fringe. A gaussian is drawn a couple of pixels past where
    // its surface ends, and at a silhouette that fringe lies over pixels where the frame sees what is behind:
    // a gaussian just round the far side of a ball, hidden but for that fringe, had all the weight it showed
    // on such pixels and was taken out -- and with every frame of a walk another strip of the side the eye
    // was leaving, until half the ball was gone to any eye that came back. The frame sees through a gaussian
    // where it sees past the place the gaussian is at.
    if (params.centred != 0u) {
        const float3 p = positions[i].xyz;
        const float z = dot(params.viewZ.xyz, p) + params.viewZ.w;
        if (!(z > 0.0)) {
            return;
        }
        const float x = params.middleX + params.lensX * (dot(params.viewX.xyz, p) + params.viewX.w) / z;
        const float y = params.middleY + params.lensY * (dot(params.viewY.xyz, p) + params.viewY.w) / z;
        if (x < 0.0 || y < 0.0 || x >= float(params.maskWidth) || y >= float(params.maskHeight)) {
            return;
        }
        const uint at = uint(y) * params.maskWidth + uint(x);
        if (maskRead[at] < 0.5) {
            return;
        }
        // And it is this gaussian the mask speaks of, not one in front of it: where the frame's surface is
        // nearer than the gaussian, the gaussian is behind something and the frame says nothing of it. Gone
        // is the frame seeing past where it is; refined is the frame's surface being where it is.
        const float seenAt = depthRead[at];
        const bool nothing = !(seenAt > 0.0);
        if (params.centred == 1u) {
            // THE FRAME DOES NOT SHOW IT WHERE IT IS. Either the frame sees past that place, all round the
            // gaussian's middle, two pixels each way -- all five, since a gaussian on the very rim of what
            // the frame shows has its middle on a pixel that is already the background's and is still the
            // surface's. Or, where a changed colour is asked about (`repaintShare`), the frame's surface is
            // where the gaussian is and the mask is set there: the scene's colour is no longer the frame's
            // at that place, and this gaussian is what the scene shows. That is what takes out the foot of
            // a ball that rolled on -- the floor it stood on is no farther than the tolerance behind it --
            // and whatever is made over a flagged pixel is made in place of it, not on top.
            if (!nothing && seenAt <= z * (1.0 + params.nearness)) {
                if (params.repaintShare > 0.0 && seenAt >= z * (1.0 - params.nearness)) {
                    // falls through: stamped below
                } else {
                    return;
                }
            } else {
                const int2 taps[4] = {int2(2, 0), int2(-2, 0), int2(0, 2), int2(0, -2)};
                for (uint k = 0; k < 4; ++k) {
                    const int tx = clamp(int(x) + taps[k].x, 0, int(params.maskWidth) - 1);
                    const int ty = clamp(int(y) + taps[k].y, 0, int(params.maskHeight) - 1);
                    const float there = depthRead[uint(ty) * params.maskWidth + uint(tx)];
                    // ... and that tap is another surface than the one seen past the gaussian: the rim of
                    // a thing has the thing on one side and, a step behind, what is seen past it. A gaussian
                    // left in the air over a floor -- made of the pixels along a ball's foot, between the
                    // ball's depth and the floor's -- has the same floor at every tap, a little nearer two
                    // pixels down the picture, and by the tap's depth alone it stood for ever, with what was
                    // made behind it made again every frame (1 475 such pixels of a still frame, never one
                    // fewer in a round, and 8 600 gaussians made a frame behind them).
                    if (there > 0.0 && there <= z * (1.0 + params.nearness) &&
                        (nothing || there < seenAt * (1.0 - params.nearness))) {
                        return;
                    }
                }
            }
        } else if (nothing || abs(seenAt - z) > params.nearness * z) {
            return;
        } else if (params.most > 0.0) {
            // WHOLE IN THE FRAME, when it is asked how much of it lies under finer ones: of a gaussian over
            // the frame's edge the look sees a part, and the part it does not see is under nothing. Taken
            // out, it left a gap beside the frame that the next look made again and this one took out again.
            const float reach = 3.0 * exp(discWidth(i * 4)) * params.lensX / z + 1.0;
            if (x < reach || y < reach || x >= float(params.maskWidth) - reach || y >= float(params.maskHeight) - reach) {
                return;
            }
        }
    }
    // A coarse gaussian lies under many of the look's pixels, some flagged and some not, and what is
    // laid over it is finer: it need not be mostly flagged to be in the way.
    bool wide = false;
    if (params.coarse > 0.0) {
        const uint row = i * 4;
        const float size = exp(discWidth(row));
        const float z = dot(params.viewZ.xyz, positions[i].xyz) + params.viewZ.w;
        wide = z > 0.0 && size > params.coarse * z;
    }
    // Judged at its middle (`centred` of one), the frame has already been asked about the gaussian itself,
    // there and two pixels each way: a gaussian on the rim of what moved has half its weight on pixels of
    // the ground beside it, which nothing flags, and by the share alone it stood for ever -- the outline
    // of a head that turned, left as dots over the floor. Some of its weight flagged is enough then.
    // By a share asked for (`most`: what earlier frames found, refined), only what is wider than this look
    // takes: the mask is then every pixel where the scene has the frame's surface (frameSeenThrough).
    const bool mostly = params.most > 0.0 ? (wide || !(params.coarse > 0.0)) && float(through) >= params.most * float(whole)
                                          : params.centred == 1u ? through * 8u > whole
                                          : (wide ? through * 5u > whole : through * 2u > whole);
    if (whole >= params.threshold && mostly) {
        seen[i] = params.stamp;
        InterlockedAdd(counters[params.slot], 1u);
    }
}

/// HOW COARSE THE SCENE IS, AS A PICTURE. A gaussian's largest standard
/// deviation written where a neural cloud keeps its base colour (its features
/// zero, its network's weights zero): drawn by that cloud, a frame's colour
/// is the size of the gaussians each pixel is made of, blended as they are.
/// `upTo` is the latents a gaussian (the neural cloud's stride), `stamp` how
/// many of them are features.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverSizes(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count) {
        return;
    }
    const uint row = i * 4;
    const float size = exp(discWidth(row));
    for (uint k = 0; k < params.upTo; ++k) {
        // The third of its three channels is one over the width's square: blended, how fine the pixel is drawn.
        const float fine = 1.0 / max(size, 1.0e-9);
        sizes[i * params.upTo + k] = k < params.stamp ? 0.0 : (k == params.stamp + 2u ? fine * fine : size);
    }
}

/// How many gaussians the looks up to `upTo` found.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverCount(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i < params.count && seenRead[i] != 0u && seenRead[i] <= params.upTo) {
        InterlockedAdd(counters[2], 1u);
    }
}

/// The piece as it is known: a gaussian no look up to `upTo` found keeps its
/// place and has no opacity, so nothing draws it.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverMask(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count) {
        return;
    }
    const float4 p = positions[i];
    // A record of what is gone, with a last look: what went after it still stands.
    const bool known = params.drop != 0 ? (seenRead[i] == 0u || (params.upTo != 0u && seenRead[i] > params.upTo))
                                        : (seenRead[i] != 0u && seenRead[i] <= params.upTo);
    positionsOut[i] = float4(p.xyz, known ? p.w : 0.0);
}

/// THE SCENE CUT FOR A VIEW. A look makes a gaussian as wide as its pixel is at its distance, so a
/// gaussian's width is its level of detail, and a finer look does not end a coarser gaussian: it refines it
/// (`refinedRead`), and each finer one keeps the width of what it was laid over (`parentRead`). From there a
/// gaussian decides by itself whether it is the one to draw, with no tree to walk:
///
///   it stands at the look asked for            (`seenRead`, the record of what is gone);
///   what it was laid over would be too coarse  (its parent's width over `threshold2` pixels there), or it
///                                              was laid over nothing;
///   and it is fine enough itself, or nothing finer came (its own width under the threshold, or not refined).
///
/// A parent and its children then never both draw, and where no look came near the coarse gaussian is all
/// there is and is drawn however near the eye. One that is not drawn keeps its place and has no opacity.
bool cutDraws(uint i) {
    const float4 p = positions[i];
    const bool stands = seenRead[i] == 0u || (params.upTo != 0u && seenRead[i] > params.upTo);
    const bool finest = refinedRead[i] == 0u || (params.upTo != 0u && refinedRead[i] > params.upTo);
    if (!stands) {
        return false;
    }
    if (!(params.threshold2 > 0.0)) {
        // No threshold: the finest there is, everywhere.
        return finest;
    }
    const float z = max(dot(params.viewZ.xyz, p.xyz) + params.viewZ.w, 1.0e-6);
    const float pixels = params.focal / z;
    const float own = exp(discWidth(i * 4)) * pixels;
    const float over = parentRead[i].w * pixels;
    // Nine tenths of the threshold on the parent's side: where the two tests fall between a parent and its
    // children, both are drawn rather than neither.
    const bool parentTooCoarse = parentRead[i].w <= 0.0 || over >= 0.9 * params.threshold2;
    return parentTooCoarse && (finest || own < params.threshold2);
}

/// The thresholds a gaussian is drawn between, in pixels: over `x` (its own width on the screen; 0 where
/// nothing finer came) and up to `y` (what it was laid over, by nine tenths; none where it was laid over
/// nothing, written as a very large one). Nothing where it does not stand.
bool cutSpan(uint i, out float2 span) {
    span = float2(0.0, 1.0e30);
    const float4 p = positions[i];
    if (!(seenRead[i] == 0u || (params.upTo != 0u && seenRead[i] > params.upTo))) {
        return false;
    }
    const bool finest = refinedRead[i] == 0u || (params.upTo != 0u && refinedRead[i] > params.upTo);
    const float z = max(dot(params.viewZ.xyz, p.xyz) + params.viewZ.w, 1.0e-6);
    const float pixels = params.focal / z;
    if (!finest) {
        span.x = exp(discWidth(i * 4)) * pixels;
    }
    if (parentRead[i].w > 0.0) {
        span.y = parentRead[i].w * pixels / 0.9;
    }
    return span.y > span.x;
}

/// A threshold's place among kCutBins, sixteen to the octave from an eighth of a pixel.
static const uint kCutBins = 256;
uint cutBin(float pixels) {
    return uint(clamp(floor((log2(max(pixels, 1.0e-6)) + 3.0) * 16.0), 0.0, float(kCutBins - 1u)));
}

/// HOW MANY GAUSSIANS EVERY THRESHOLD DRAWS, IN ONE PASS. A gaussian is drawn for the thresholds of a span,
/// so it adds one where its span begins and takes one where it ends: `seen` is then a histogram of
/// differences over the thresholds' bins, whose running sum is the cut's size at each -- every piece adds
/// into the one histogram, and the threshold that draws no more than a budget is read off it, with no cut
/// made to find it (the Morton report's 113).
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverCutSpans(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count) {
        return;
    }
    float2 span;
    if (!cutSpan(i, span)) {
        return;
    }
    // Drawn from the bin after its own width's up to its parent's: bins first..last.
    const uint first = span.x > 0.0 ? cutBin(span.x) + 1u : 0u;
    const uint last = span.y < 1.0e29 ? cutBin(span.y) : kCutBins - 1u;
    if (first > last) {
        return;
    }
    InterlockedAdd(seen[first], 1u);
    InterlockedAdd(seen[last + 1u], 0xFFFFFFFFu);   // one less, from the bin after
}

[shader("compute")]
[numthreads(64, 1, 1)]
void discoverCut(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count) {
        return;
    }
    const float4 p = positions[i];
    positionsOut[i] = float4(p.xyz, cutDraws(i) ? p.w : 0.0);
}

/// The same answer as a flag a gaussian (`cleared`), for the cut that is gathered: a gaussian that is not
/// drawn costs its projection all the same, and a view from far draws a few of very many.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverCutFlags(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i < params.count) {
        cleared[i] = cutDraws(i) ? 1u : 0u;
    }
}

/// The gaussians flagged (`contribution`), each at its place among them (`lifted`, their prefix sum): its
/// position, its shape and its `stamp` words of harmonics, and nothing else of it -- a cloud to draw.
[shader("compute")]
[numthreads(64, 1, 1)]
void discoverGather(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count || contribution[i] == 0u) {
        return;
    }
    const uint to = params.base + lifted[i];   // `base`: where this piece's begin in a cloud of several
    float4 place = positions[i];
    uint4 form = uint4(shape[i * 4u], shape[i * 4u + 1u], shape[i * 4u + 2u], shape[i * 4u + 3u]);
    // MOVED TOWARDS WHAT IT WAS LAID OVER, across the band before that is drawn in its place (the Morton
    // report's 116C): as the eye draws off, a gaussian widens to its parent's width and takes its parent's
    // colour, and gives up opacity as it comes to lie over its neighbours, so that where the cut steps from
    // the children to the parent the two are all but the same picture. The parent is not read: a gaussian
    // keeps its width and its colour.
    if (params.morph > 0.0 && params.threshold2 > 0.0 && parentRead[i].w > 0.0) {
        const float z = max(dot(params.viewZ.xyz, place.xyz) + params.viewZ.w, 1.0e-6);
        const float over = parentRead[i].w * params.focal / z;   // the parent's width, in pixels
        // The parent takes over at 0.9 of the threshold; the band above it is `morph` of that again.
        const float edge = 0.9 * params.threshold2;
        const float t = saturate((edge * (1.0 + params.morph) - over) / max(edge * params.morph, 1.0e-6));
        if (t > 0.0) {
            const float own = exp(discWidth(i * 4u));
            const float wider = lerp(1.0, max(parentRead[i].w / max(own, 1.0e-12), 1.0), t);
            const float grow = log(wider);
            const float a = lowHalf(form.y) + grow;
            const float b = highHalf(form.y) + grow;
            const float c = lowHalf(form.z) + grow;
            // A record that kept its parent's width and not its colour (a scene shot before the colour was
            // kept) moves in width alone.
            const float3 own3 = float3(highHalf(form.z), lowHalf(form.w), highHalf(form.w));
            const float3 base = any(parentRead[i].rgb != float3(0.0)) ? lerp(own3, parentRead[i].rgb, t) : own3;
            form.y = packHalves(a, b);
            form.z = packHalves(c, base.r);
            form.w = packHalves(base.g, base.b);
            // As many of them lie under a point as their width squared: each lets through its share.
            place.w = 1.0 - pow(max(1.0 - place.w, 1.0e-4), 1.0 / (wider * wider));
        }
    }
    positionsOut[to] = place;
    shapeOut[to * 4u + 0u] = form.x;
    shapeOut[to * 4u + 1u] = form.y;
    shapeOut[to * 4u + 2u] = form.z;
    shapeOut[to * 4u + 3u] = form.w;
    for (uint w = 0; w < params.stamp; ++w) {
        harmonicsOut[to * params.stamp + w] = harmonics[i * params.stamp + w];
    }
}
