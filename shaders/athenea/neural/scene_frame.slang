// Copyright (c) 2026 jesus luque.
//
// GAUSSIANS MADE FROM A FRAME. A render -- any renderer's: its colour and its
// depth from a camera that is known -- is one look at the world, and what it
// leaves in the scene is a gaussian a pixel: where the pixel's surface is, a
// disc lying in it as wide as the pixel is there, the pixel's colour. The
// scene is then made of what was looked at, with no geometry converted.
//
// A later look adds only what the scene does not hold: a pixel whose surface
// the scene, drawn from the same camera, already has at that depth makes
// nothing. What is left is what the earlier looks could not see.
//
// A gaussian is written as a 3DGS PLY keeps one (io/SplatWriters.h): 62
// floats, the harmonics above the first left at zero.
module scene_frame;

public static const uint kFrameRecord = 62;

struct FrameParams {
    uint  width;
    uint  height;
    float focalX; float focalY;      // pixels per unit of x/z
    float centreX; float centreY;
    float tolerance;                 // a pixel's surface is held where the scene's depth is within this share of its own
    float spread;                    // a disc's standard deviation, in pixels of its own depth
    float r0x; float r0y; float r0z; float r0w;   // view to world, three rows
    float r1x; float r1y; float r1z; float r1w;
    float r2x; float r2y; float r2z; float r2w;
    uint  hasKnown;
    /// REPAINTED: a surface the scene holds at the frame's depth whose colour is no longer the frame's --
    /// by more than this share of the brighter of the two -- is not held: what is there is taken out and
    /// made again from the frame. 0: a surface is held by its depth alone.
    float repaint;
    /// COARSER THAN THIS LOOK: a surface the scene holds with gaussians more than this many times as
    /// wide as the disc this frame would make there is not held -- seen from far and now seen from near --
    /// and is taken out and made again, finer. 0: held however coarse.
    float refine;
    /// frameSeenThrough: which of its reasons the mask is of. 0, all of them. 1, what says the world
    /// changed: seen past, nothing where something was, the same place another colour. 2, what says only
    /// that this look is finer: the same place, held by coarser gaussians -- which are not gone but
    /// refined, and stay the scene's from far (scene_discover.slang's discoverCut).
    uint only;
    /// ALONG THE FALL: over 0, a disc is stretched along the way its surface falls from the eye, by one
    /// over the cosine between them and no more than one over this, and keeps the pixel's width across:
    /// the surface is closed from the look's own eye however it is turned from it. 0: a round disc at
    /// most 1.41 pixels wide, which leaves a surface seen at a grazing angle open between its rows.
    float fall;
    /// frameHeld, frameProbes: one pixel in `probe` each way is a probe -- path traced though the scene
    /// holds it, to say whether the light there is still the scene's. Which one, `probeAt`: a frame each,
    /// so every pixel has its turn. 0: none.
    uint probe;
    uint probeAt;
};

StructuredBuffer<float4>   colour;       // the frame: linear light, premultiplied
StructuredBuffer<float>    depth;        // its view depth, 0 or less where nothing is
StructuredBuffer<float4>   knownColour;  // the scene as it is known, from the same camera
StructuredBuffer<float>    knownDepth;
StructuredBuffer<float4>   knownSize;    // the scene drawn with each gaussian's size as its colour
RWStructuredBuffer<uint>   valid;        // a pixel: it makes a gaussian
StructuredBuffer<uint>     validRead;
StructuredBuffer<uint>     dest;         // its place among those that do
RWStructuredBuffer<float>  records;
RWStructuredBuffer<uint>   counters;     // pixels with a surface, held by the scene, seen through, repainted
RWStructuredBuffer<float>  seenThrough;  // a pixel: the frame sees past what the scene has there
ConstantBuffer<FrameParams> params;

float3 viewPoint(uint x, uint y, float z) {
    return float3((float(x) + 0.5 - params.centreX) / params.focalX * z,
                  (float(y) + 0.5 - params.centreY) / params.focalY * z, z);
}

float3 toWorld(float3 v) {
    return float3(dot(float3(params.r0x, params.r0y, params.r0z), v) + params.r0w,
                  dot(float3(params.r1x, params.r1y, params.r1z), v) + params.r1w,
                  dot(float3(params.r2x, params.r2y, params.r2z), v) + params.r2w);
}

float3 turnToWorld(float3 v) {
    return float3(dot(float3(params.r0x, params.r0y, params.r0z), v), dot(float3(params.r1x, params.r1y, params.r1z), v),
                  dot(float3(params.r2x, params.r2y, params.r2z), v));
}

/// Whether the scene's colour at a pixel is no longer the frame's.
bool repainted(uint at) {
    if (!(params.repaint > 0.0)) {
        return false;
    }
    // Over a neighbourhood, not a pixel: the scene is gaussians a pixel wide and the frame is paths, and
    // at the edge of every square of a chequered floor one pixel of the two differed by more than any
    // share worth asking -- a tenth of a still frame was made again every frame, over what was there.
    // Five by five pixels of each, their means: a thing that moved is wider than that, and noise is not.
    float3 was = float3(0.0);
    float3 now = float3(0.0);
    float cover = 0.0;
    float taken = 0.0;
    const int x0 = int(at % params.width);
    const int y0 = int(at / params.width);
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = clamp(x0 + dx, 0, int(params.width) - 1);
            const int y = clamp(y0 + dy, 0, int(params.height) - 1);
            const uint p = uint(y) * params.width + uint(x);
            const float4 held = knownColour[p];
            was += held.rgb;
            cover += held.a;
            now += colour[p].rgb;
            taken += 1.0;
        }
    }
    was /= max(cover, 1.0e-3);   // the scene's colour where it covers
    now /= taken;
    const float3 off = abs(now - was) / (max(now, was) + 0.02);
    if (max(off.x, max(off.y, off.z)) > params.repaint) {
        return true;
    }
    // AND BY THE PIXEL, AGAINST WHAT IS ROUND IT. The means do not see what is narrower than they are: the
    // foot of a ball that rolled on left a red line a pixel wide along the floor, and a cube that turned
    // kept the squares of every face it had shown, laid over each other -- five pixels of either have the
    // floor's mean, or a chequer's. A pixel of the frame is asked against the range of the scene's nine
    // round it, and the scene's against the frame's nine: an edge a pixel to one side is inside both
    // ranges, which is what a pixel against a pixel got wrong, and a line that is in one and not in the
    // other is outside one.
    float3 lowWas = float3(1.0e30);
    float3 highWas = float3(-1.0e30);
    float3 lowNow = float3(1.0e30);
    float3 highNow = float3(-1.0e30);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = clamp(x0 + dx, 0, int(params.width) - 1);
            const int y = clamp(y0 + dy, 0, int(params.height) - 1);
            const uint p = uint(y) * params.width + uint(x);
            const float4 held = knownColour[p];
            if (held.a > 0.5) {
                const float3 there = held.rgb / held.a;
                lowWas = min(lowWas, there);
                highWas = max(highWas, there);
            }
            lowNow = min(lowNow, colour[p].rgb);
            highNow = max(highNow, colour[p].rgb);
        }
    }
    const float4 mine = knownColour[at];
    if (!(mine.a > 0.5)) {
        return false;
    }
    const float3 scene = mine.rgb / mine.a;
    const float3 frame = colour[at].rgb;
    const float3 frameOut = max(max(lowWas - frame, frame - highWas), float3(0.0)) / (max(frame, highWas) + 0.02);
    const float3 sceneOut = max(max(lowNow - scene, scene - highNow), float3(0.0)) / (max(scene, highNow) + 0.02);
    const float3 out3 = max(frameOut, sceneOut);
    return max(out3.x, max(out3.y, out3.z)) > params.repaint;
}

/// Whether what the scene has at a pixel is coarser than this frame would make it.
bool coarser(uint at, float z) {
    if (!(params.refine > 0.0)) {
        return false;
    }
    // HOW FINE, NOT HOW WIDE. The mean of the widths a pixel is made of stays high under one coarse gaussian
    // left beneath the finer ones a look laid over it -- a tenth of a view was made again each time it was
    // shot, and found as coarse the time after. The mean of one over the width is what the pixel shows:
    // mostly fine is fine, whatever lies under.
    const float4 held = knownSize[at];
    const float has = held.b > 0.0 ? sqrt(held.a / held.b) : 0.0;
    const float would = params.spread * z / params.focalX;
    return has > params.refine * would;
}

float depthAt(int x, int y) {
    if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height)) {
        return 0.0;
    }
    return depth[uint(y) * params.width + uint(x)];
}

/// Which pixels make a gaussian: those with a surface the scene does not hold.
[shader("compute")]
[numthreads(16, 16, 1)]
void frameValid(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const uint at = tid.y * params.width + tid.x;
    const float z = depth[at];
    bool makes = z > 0.0 && isfinite(z) && colour[at].a > 0.5;
    if (makes) {
        InterlockedAdd(counters[0], 1u);
        if (params.hasKnown != 0) {
            const float held = knownDepth[at];
            if (knownColour[at].a > 0.5 && abs(held - z) <= params.tolerance * z && !repainted(at) && !coarser(at, z)) {
                makes = false;
                InterlockedAdd(counters[1], 1u);
            }
        }
    }
    valid[at] = makes ? 1u : 0u;
}

/// WHAT THE SCENE HOLDS OF A VIEW, BEFORE A PATH IS TRACED (Discovery::
/// heldForPaths): a pixel's colour and the depth it is held at, for the path
/// tracer to give back where its first hit is there (technique::PathSettings::
/// held). `depth` is bound to where the scene begins, not to a frame: a pixel
/// with anything before its surface, however faint -- a pane, the fringe of
/// something nearer -- is left to the paths. So is one held too coarse, and
/// one beside a pixel the scene does not cover. Four floats a pixel in
/// `records`: rgb, and the depth in the fourth (0: traced).
[shader("compute")]
[numthreads(16, 16, 1)]
void frameHeld(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const uint at = tid.y * params.width + tid.x;
    const float4 held = knownColour[at];
    const float z = knownDepth[at];
    const float first = depth[at];
    bool holds = held.a > 0.8 && z > 0.0 && isfinite(z) && first > 0.0 && abs(first - z) <= params.tolerance * z &&
                 !coarser(at, z);
    for (int dy = -1; dy <= 1 && holds; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = clamp(int(tid.x) + dx, 0, int(params.width) - 1);
            const int y = clamp(int(tid.y) + dy, 0, int(params.height) - 1);
            holds = holds && knownColour[uint(y) * params.width + uint(x)].a > 0.8;
        }
    }
    const float3 own = holds ? held.rgb / max(held.a, 1.0e-3) : float3(0.0);
    records[at * 4 + 0] = own.r;
    records[at * 4 + 1] = own.g;
    records[at * 4 + 2] = own.b;
    // A probe keeps its depth, turned: not held by the paths, and known for one by frameProbes.
    const bool isProbe = params.probe > 0u && tid.x % params.probe == params.probeAt % params.probe &&
                         tid.y % params.probe == (params.probeAt / params.probe) % params.probe;
    records[at * 4 + 3] = holds ? (isProbe ? -z : z) : 0.0;
}

/// WHERE THE LIGHT IS NO LONGER THE SCENE'S, THE PATHS ARE ASKED AGAIN (Discovery::probed). The frame has
/// been traced at its probes alone (frameHeld). A tile is four probes each way; its probes that found the
/// surface where the scene has it give a mean colour, the scene's at the same pixels another, and where
/// the two are apart by more than `repaint` of the brighter the tile and the eight around it are given
/// back to the paths: `records`, the picture frameHeld made, loses its depth there. Elsewhere a probe
/// becomes a held pixel like the rest. `counters[0]` counts the pixels given back.
bool tileDiffers(int tx, int ty) {
    const int side = int(params.probe) * 4;
    if (tx < 0 || ty < 0 || tx * side >= int(params.width) || ty * side >= int(params.height)) {
        return false;
    }
    float3 frame = float3(0.0);
    float3 scene = float3(0.0);
    uint n = 0u;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const int x = tx * side + i * int(params.probe) + int(params.probeAt % params.probe);
            const int y = ty * side + j * int(params.probe) + int((params.probeAt / params.probe) % params.probe);
            if (x >= int(params.width) || y >= int(params.height)) {
                continue;
            }
            const uint at = uint(y) * params.width + uint(x);
            const float z = knownDepth[at];
            const float found = depth[at];
            const float4 held = knownColour[at];
            if (!(held.a > 0.8) || !(z > 0.0) || !(found > 0.0) || abs(found - z) > params.tolerance * z) {
                continue;
            }
            frame += colour[at].rgb;
            scene += held.rgb / max(held.a, 1.0e-3);
            ++n;
        }
    }
    if (n < 4u) {
        return false;
    }
    const float3 apart = abs(frame - scene) / float(n);
    const float brighter = max(max(max(frame.r, frame.g), frame.b), max(max(scene.r, scene.g), scene.b)) / float(n);
    return max(max(apart.r, apart.g), apart.b) > params.repaint * brighter + 1.0e-4;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void frameProbes(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height || params.probe == 0u) {
        return;
    }
    const uint at = tid.y * params.width + tid.x;
    const float z = records[at * 4 + 3];
    if (z == 0.0) {
        return;
    }
    const int side = int(params.probe) * 4;
    const int tx = int(tid.x) / side;
    const int ty = int(tid.y) / side;
    bool differs = false;
    for (int dy = -1; dy <= 1 && !differs; ++dy) {
        for (int dx = -1; dx <= 1 && !differs; ++dx) {
            differs = tileDiffers(tx + dx, ty + dy);
        }
    }
    if (differs) {
        records[at * 4 + 3] = 0.0;
        InterlockedAdd(counters[0], 1u);
    } else if (z < 0.0) {
        records[at * 4 + 3] = -z;
    }
}

/// WHERE THE FRAME SEES THROUGH THE SCENE. The scene, drawn through the
/// frame's camera, has a surface nearer than the frame's own: the frame looked
/// past where something used to be. What stood there has moved or gone, and
/// the gaussians that made it are to be taken out (scene_discover.slang's
/// discoverGone, through the blend's lift).
[shader("compute")]
[numthreads(16, 16, 1)]
void frameSeenThrough(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const uint at = tid.y * params.width + tid.x;
    const float z = depth[at];
    const bool past = z > 0.0 && isfinite(z) && colour[at].a > 0.5 && knownColour[at].a > 0.5 &&
                      knownDepth[at] < z * (1.0 - params.tolerance);
    // A frame with nothing at a pixel where the scene has something sees through it too.
    const bool empty = !(z > 0.0) && colour[at].a < 0.5 && knownColour[at].a > 0.5;
    // And a surface that is where it was and is another colour is taken out to be made again.
    const bool same = z > 0.0 && colour[at].a > 0.5 && knownColour[at].a > 0.5 &&
                      abs(knownDepth[at] - z) <= params.tolerance * z;
    const bool painted = same && repainted(at);
    // Only finer: where it was, the colour it had, held by coarser gaussians.
    const bool finer = same && !painted && coarser(at, z);
    const bool again = painted || finer;
    const bool changed = past || empty || painted;
    // ASKED ABOUT REFINING ALONE (`only` of two), every pixel where the scene has the frame's surface: where it
    // is too coarse, finer gaussians are about to be made, and where it is not, finer ones are there already.
    // Either way what is wider than this look takes (discoverGone asks that of each gaussian) lies under
    // finer ones there. Flagged only where too coarse, a wide gaussian half covered by an earlier look was
    // never nine tenths flagged: it stood, in front of the finer ones wherever its middle was the nearer,
    // and those pixels were made again at every look.
    const bool under = same && !painted && params.refine > 0.0;
    seenThrough[at] = (params.only == 1u ? changed : params.only == 2u ? under : (changed || finer)) ? 1.0 : 0.0;
    if (past || empty) {
        InterlockedAdd(counters[2], 1u);
    }
    if (again) {
        InterlockedAdd(counters[3], 1u);
    }
}

/// A unit quaternion (w x y z) of the frame whose columns are `a`, `b`, `c`.
float4 quaternionOf(float3 a, float3 b, float3 c) {
    const float trace = a.x + b.y + c.z;
    float4 q;
    if (trace > 0.0) {
        const float s = sqrt(trace + 1.0) * 2.0;
        q = float4(0.25 * s, (b.z - c.y) / s, (c.x - a.z) / s, (a.y - b.x) / s);
    } else if (a.x > b.y && a.x > c.z) {
        const float s = sqrt(1.0 + a.x - b.y - c.z) * 2.0;
        q = float4((b.z - c.y) / s, 0.25 * s, (b.x + a.y) / s, (c.x + a.z) / s);
    } else if (b.y > c.z) {
        const float s = sqrt(1.0 + b.y - a.x - c.z) * 2.0;
        q = float4((c.x - a.z) / s, (b.x + a.y) / s, 0.25 * s, (c.y + b.z) / s);
    } else {
        const float s = sqrt(1.0 + c.z - a.x - b.y) * 2.0;
        q = float4((a.y - b.x) / s, (c.x + a.z) / s, (c.y + b.z) / s, 0.25 * s);
    }
    return normalize(q);
}

float encoded(float linear) {
    const float v = max(linear, 0.0);
    return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

/// A pixel's gaussian, at its place among those made.
[shader("compute")]
[numthreads(16, 16, 1)]
void framePack(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= params.width || tid.y >= params.height) {
        return;
    }
    const uint at = tid.y * params.width + tid.x;
    if (validRead[at] == 0u) {
        return;
    }
    const int x = int(tid.x);
    const int y = int(tid.y);
    const float z = depth[at];
    const float3 here = viewPoint(tid.x, tid.y, z);
    // The surface's normal from its neighbours' depths, where the surface goes on to them; a pixel at an
    // edge takes the side that does, and one with neither faces the eye.
    const float zl = depthAt(x - 1, y), zr = depthAt(x + 1, y), zd = depthAt(x, y - 1), zu = depthAt(x, y + 1);
    const float near = 0.05 * z;
    float3 alongX = float3(0.0);
    float3 alongY = float3(0.0);
    if (zr > 0.0 && abs(zr - z) < near) {
        alongX = viewPoint(tid.x + 1, tid.y, zr) - here;
    } else if (zl > 0.0 && abs(zl - z) < near) {
        alongX = here - viewPoint(tid.x - 1, tid.y, zl);
    }
    if (zu > 0.0 && abs(zu - z) < near) {
        alongY = viewPoint(tid.x, tid.y + 1, zu) - here;
    } else if (zd > 0.0 && abs(zd - z) < near) {
        alongY = here - viewPoint(tid.x, tid.y - 1, zd);
    }
    float3 normal = cross(alongX, alongY);
    const float3 towardsEye = -normalize(here);
    if (dot(normal, normal) < 1.0e-20) {
        normal = towardsEye;
    }
    normal = normalize(normal);
    if (dot(normal, towardsEye) < 0.0) {
        normal = -normal;
    }
    // A disc in the surface: two axes square to the normal, the third the normal.
    const float3 other = abs(normal.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 first = normalize(cross(other, normal));
    const float3 second = cross(normal, first);
    // As wide as the pixel is at its depth, and wider where the surface turns from the eye, so that its
    // neighbours' discs still meet; a tenth as thick.
    const float pixel = z / params.focalX;
    const float facing = max(dot(normal, towardsEye), 0.5);
    // A pixel at the surface's rim -- a neighbour with nothing in it, or with something far behind or in
    // front -- gets a disc half as wide: a full one would paint what lies beyond the rim.
    const bool rim = !(zl > 0.0 && abs(zl - z) < near) || !(zr > 0.0 && abs(zr - z) < near) ||
                     !(zd > 0.0 && abs(zd - z) < near) || !(zu > 0.0 && abs(zu - z) < near);
    float sigma = params.spread * (rim ? 0.5 : 1.0) * pixel / sqrt(facing);
    float along = sigma;
    float3 axisAlong = first;
    float3 axisAcross = second;
    if (params.fall > 0.0) {
        const float cosine = dot(normal, towardsEye);
        const float3 fallen = towardsEye - normal * cosine;
        if (dot(fallen, fallen) > 1.0e-12) {
            axisAlong = normalize(fallen);
            axisAcross = cross(normal, axisAlong);
        }
        sigma = params.spread * (rim ? 0.5 : 1.0) * pixel;
        along = sigma / max(cosine, params.fall);
    }
    // The view's frame is x right, y up, z into the picture, the mirror of the world's: turned to the
    // world the three axes are a left-handed frame, which no quaternion is. The third is taken square to
    // the two in the world -- the normal or its opposite, the same disc.
    const float3 worldAlong = turnToWorld(axisAlong);
    const float3 worldAcross = turnToWorld(axisAcross);
    const float4 q = quaternionOf(worldAlong, worldAcross, cross(worldAlong, worldAcross));
    const float3 world = toWorld(here);
    const float3 c = colour[at].rgb;
    const uint row = dest[at] * kFrameRecord;
    for (uint k = 0; k < kFrameRecord; ++k) {
        records[row + k] = 0.0;
    }
    records[row + 0] = world.x;
    records[row + 1] = world.y;
    records[row + 2] = world.z;
    // The first harmonic, as a capture keeps a colour: display-encoded, about a half, over Y00.
    records[row + 6] = (encoded(c.r) - 0.5) / 0.28209479;
    records[row + 7] = (encoded(c.g) - 0.5) / 0.28209479;
    records[row + 8] = (encoded(c.b) - 0.5) / 0.28209479;
    records[row + 54] = 6.0;   // an opacity's logit: all but opaque
    records[row + 55] = log(along);
    records[row + 56] = log(sigma);
    records[row + 57] = log(sigma * 0.1);
    records[row + 58] = q.x;
    records[row + 59] = q.y;
    records[row + 60] = q.z;
    records[row + 61] = q.w;
}
