// Copyright (c) 2026 jesus luque.
//
// A panorama laid on depth, and split into the faces a discovery takes
// (`athenea panorama-frames`).
//
// LAY. A picture taken from one point has no depth of its own; two renders
// from that point give it one: the scene's (a capture, a cloud) and a proxy's
// (simple geometry fitted to what the picture shows). At each pixel the
// proxy's depth is taken where the proxy explains the pixel, and the scene's
// elsewhere. A proxy prim explains a pixel when the picture's label there is
// one the prim accepts and, for a prim marked `near`, when its depth is
// within a share of the scene's; a prim marked `exact` is trusted on its
// label alone, since it was fitted to the picture's own silhouette and the
// scene may have flattened it. Each pixel leaves with a code saying which
// happened, and the codes are counted by label.
//
// FACE. The rasteriser and a discovery work in perspective, so the laid
// panorama is handed on as six square faces of 90 degrees: colour bilinear
// across the panorama, and the depth too where its four pixels are one
// surface (the nearest pixel's where they are not), turned from the distance
// along the ray into the face's view z.
//
// The panorama is as `athenea stage --equirect` writes it
// (usd/equirect_gather.slang): bottom row first, column c the longitude
// -180 + (c + 0.5) * 360 / width, 0 in the middle and growing to the right,
// row r the latitude -90 + (r + 0.5) * 180 / height; a direction is
// (cos lat sin lon, sin lat, -cos lat cos lon).
module panorama_frames;

static const float kPi = 3.14159265358979323846;

// What a pixel's depth is, and why.
static const uint kNothing = 0;       // neither render drew there
static const uint kExact = 1;         // the proxy's: an exact prim of the pixel's label
static const uint kNear = 2;          // the proxy's: a near prim of an accepted label, at the scene's depth
static const uint kApart = 3;         // the scene's: the label was accepted, the depths are apart
static const uint kOtherLabel = 4;    // the scene's: the prim does not accept the pixel's label
static const uint kNoProxy = 5;       // the scene's: the proxy has nothing there
static const uint kCodes = 6;

struct ProxyPrim {
    uint id;        // the prim's id in the proxy's render
    uint mode;      // 1: exact, 2: near
    uint accepts;   // bit l: the label l is one of its own
    uint pad;
};

struct LayParams {
    uint  width;
    uint  height;
    uint  srgb;        // the picture's values are display codes: made linear
    uint  hasProxy;
    uint  hasScene;
    uint  hasLabels;
    uint  labels;      // the palette's size
    uint  prims;
    float tolerance;   // near: |proxy - scene| / scene at most this
    uint  pad0; uint pad1; uint pad2;
};

StructuredBuffer<float4>    picture;
StructuredBuffer<float>     proxyDepth;   // distance along the ray, 0 for nothing
StructuredBuffer<uint>      proxyIds;
StructuredBuffer<float>     sceneDepth;
StructuredBuffer<float4>    labelImage;
StructuredBuffer<float4>    palette;
StructuredBuffer<ProxyPrim> prims;
RWStructuredBuffer<float4>  outColour;
RWStructuredBuffer<float>   outDepth;
RWStructuredBuffer<uint>    outLabel;
RWStructuredBuffer<uint>    outCode;
RWStructuredBuffer<uint>    counts;       // (labels + 1) rows of kCodes; the last row: no label
ConstantBuffer<LayParams>   lay;

float toLinear(float c) {
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void layPanorama(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= lay.width || tid.y >= lay.height) {
        return;
    }
    const uint pixel = tid.y * lay.width + tid.x;
    float4 c = picture[pixel];
    if (lay.srgb != 0) {
        c.rgb = float3(toLinear(c.r), toLinear(c.g), toLinear(c.b));
    }
    c.a = 1.0;
    outColour[pixel] = c;

    // The label: the palette's colour nearest the label image's.
    uint label = lay.labels;
    if (lay.hasLabels != 0) {
        const float3 seen = labelImage[pixel].rgb;
        float best = 3.0e38;
        for (uint l = 0; l < lay.labels; ++l) {
            const float3 d = seen - palette[l].rgb;
            const float far = dot(d, d);
            if (far < best) {
                best = far;
                label = l;
            }
        }
    }
    outLabel[pixel] = label;

    const float scene = lay.hasScene != 0 ? sceneDepth[pixel] : 0.0;
    const float proxy = lay.hasProxy != 0 ? proxyDepth[pixel] : 0.0;
    uint code = kNoProxy;
    float depth = scene;
    if (proxy > 0.0) {
        const uint id = proxyIds[pixel];
        uint mode = 0;
        uint accepts = 0;
        for (uint p = 0; p < lay.prims; ++p) {
            if (prims[p].id == id) {
                mode = prims[p].mode;
                accepts = prims[p].accepts;
            }
        }
        const bool accepted = mode != 0 && (lay.hasLabels == 0 || (label < 32 && (accepts & (1u << label)) != 0));
        if (!accepted) {
            code = kOtherLabel;
        } else if (mode == 1) {
            code = kExact;
            depth = proxy;
        } else if (scene <= 0.0 || abs(proxy - scene) <= lay.tolerance * scene) {
            code = kNear;
            depth = proxy;
        } else {
            code = kApart;
        }
        // A pixel the scene left empty is the proxy's whatever its label.
        if (depth <= 0.0) {
            depth = proxy;
        }
    }
    if (depth <= 0.0) {
        code = kNothing;
    }
    outDepth[pixel] = depth;
    outCode[pixel] = code;
    InterlockedAdd(counts[label * kCodes + code], 1u);
}

struct FaceParams {
    float3 forward;   // the face's axis, in the panorama's frame
    uint   width;     // the panorama
    float3 right;
    uint   height;
    float3 up;
    uint   face;      // the face's side in pixels
    float  together;  // four depths within this share of the least are one surface
    uint   pad0; uint pad1; uint pad2;
};

StructuredBuffer<float4>   panorama;
StructuredBuffer<float>    distance;     // along the ray, 0 for nothing
RWStructuredBuffer<float4> faceColour;   // bottom row first
RWStructuredBuffer<float>  faceDepth;    // view z
ConstantBuffer<FaceParams> split;

float4 panoramaTexel(int x, int y) {
    const int w = int(split.width);
    // Around in longitude, held at the poles.
    x = ((x % w) + w) % w;
    y = clamp(y, 0, int(split.height) - 1);
    return panorama[uint(y) * split.width + uint(x)];
}

float panoramaDepth(int x, int y) {
    const int w = int(split.width);
    x = ((x % w) + w) % w;
    y = clamp(y, 0, int(split.height) - 1);
    return distance[uint(y) * split.width + uint(x)];
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splitFace(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= split.face || tid.y >= split.face) {
        return;
    }
    const float n = float(split.face);
    // A 90 degree face: tan 45 = 1 at its edges.
    const float a = (float(tid.x) + 0.5) / n * 2.0 - 1.0;
    const float b = (float(tid.y) + 0.5) / n * 2.0 - 1.0;
    const float3 ray = split.forward + a * split.right + b * split.up;
    const float3 d = normalize(ray);
    const float lon = atan2(d.x, -d.z);
    const float lat = asin(clamp(d.y, -1.0, 1.0));
    const float px = (lon / kPi + 1.0) * 0.5 * float(split.width) - 0.5;
    const float py = (lat / kPi + 0.5) * float(split.height) - 0.5;
    const int x0 = int(floor(px));
    const int y0 = int(floor(py));
    const float fx = px - float(x0);
    const float fy = py - float(y0);
    const uint pixel = tid.y * split.face + tid.x;
    faceColour[pixel] = lerp(lerp(panoramaTexel(x0, y0), panoramaTexel(x0 + 1, y0), fx),
                             lerp(panoramaTexel(x0, y0 + 1), panoramaTexel(x0 + 1, y0 + 1), fx), fy);
    // The depth between the four where they are one surface -- a plane's depth stepping from pixel to
    // pixel would read as terraces, and a discovery takes a surface's tilt from its neighbours' depths --
    // and the nearest pixel's where they are not: between a near depth and a far one there is nothing.
    const float d00 = panoramaDepth(x0, y0);
    const float d10 = panoramaDepth(x0 + 1, y0);
    const float d01 = panoramaDepth(x0, y0 + 1);
    const float d11 = panoramaDepth(x0 + 1, y0 + 1);
    const float least = min(min(d00, d10), min(d01, d11));
    const float most = max(max(d00, d10), max(d01, d11));
    float along = panoramaDepth(int(round(px)), int(round(py)));
    if (least > 0.0 && most - least <= split.together * least) {
        along = lerp(lerp(d00, d10, fx), lerp(d01, d11, fx), fy);
    }
    faceDepth[pixel] = along / length(ray);
}
