// Copyright (c) 2026 jesus luque.
//
// One face of a cube, gathered into an equirectangular image. A panorama is
// drawn as six square faces of 90 degrees from one point; after each face
// this kernel walks every pixel of the panorama, keeps those whose direction
// the face owns (its axis the largest component), and fills them from it:
// colour bilinear, depth and ids from the nearest face pixel, since a blend
// of two ids or of a near and a far depth names nothing that is there.
//
// The panorama, bottom row first as the engine's images are: column c is the
// longitude -180 + (c + 0.5) * 360 / width degrees, 0 in the middle and
// growing to the right; row r is the latitude -90 + (r + 0.5) * 180 / height.
// A direction in the camera's frame (x right, y up, looking down -z) is
// cos(lat) sin(lon) right + sin(lat) up + cos(lat) cos(lon) forward.
// Depth leaves as the distance along the ray, not a face's view z: a face's
// z is the distance along its own axis, and the ray's is z / cos of the angle
// between them.
module equirect_gather;

struct GatherParams {
    float3 forward;   // the face's axis, in the camera's frame
    uint   width;     // the panorama
    float3 right;     // the face's +x
    uint   height;
    float3 up;        // the face's +y
    uint   face;      // the face's size in pixels (square)
    uint   hasCrypto;     // 0: the face kept no matte
    uint   pad0; uint pad1; uint pad2;
};

StructuredBuffer<float4>   colour;    // the face, bottom row first
StructuredBuffer<float>    depth;     // view z, 0 where nothing drew
StructuredBuffer<float4>   crypto;    // layer 0: (id, coverage, id, coverage)
RWStructuredBuffer<float4> outColour;
RWStructuredBuffer<float>  outDepth;
RWStructuredBuffer<uint>   outCrypto;   // the nearest rank's id (meshes and clouds), 0 for none
ConstantBuffer<GatherParams> gather;

static const float kPi = 3.14159265358979323846;

float4 texel(int x, int y) {
    const int n = int(gather.face);
    x = clamp(x, 0, n - 1);
    y = clamp(y, 0, n - 1);
    return colour[uint(y) * gather.face + uint(x)];
}

[shader("compute")]
[numthreads(16, 16, 1)]
void gatherFace(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= gather.width || tid.y >= gather.height) {
        return;
    }
    const float lon = (-1.0 + (float(tid.x) + 0.5) * 2.0 / float(gather.width)) * kPi;
    const float lat = (-0.5 + (float(tid.y) + 0.5) / float(gather.height)) * kPi;
    // The camera's frame: x right, y up, forward -z.
    const float3 d = float3(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon));
    const float z = dot(d, gather.forward);
    const float a = dot(d, gather.right);
    const float b = dot(d, gather.up);
    // The face whose axis is the largest component owns the direction; a tie
    // goes to both, and both write the same edge.
    if (z <= 0.0 || z < abs(a) || z < abs(b)) {
        return;
    }
    // A 90 degree face: tan 45 = 1 at its edges.
    const float n = float(gather.face);
    const float px = (a / z * 0.5 + 0.5) * n - 0.5;
    const float py = (b / z * 0.5 + 0.5) * n - 0.5;   // bottom row first, y up
    const int x0 = int(floor(px));
    const int y0 = int(floor(py));
    const float fx = px - float(x0);
    const float fy = py - float(y0);
    const float4 c = lerp(lerp(texel(x0, y0), texel(x0 + 1, y0), fx),
                          lerp(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), fx), fy);
    const uint pixel = tid.y * gather.width + tid.x;
    outColour[pixel] = c;

    const uint nx = uint(clamp(int(round(px)), 0, int(gather.face) - 1));
    const uint ny = uint(clamp(int(round(py)), 0, int(gather.face) - 1));
    const uint near = ny * gather.face + nx;
    const float viewZ = depth[near];
    outDepth[pixel] = viewZ > 0.0 ? viewZ / z : 0.0;
    uint matte = 0;
    if (gather.hasCrypto != 0) {
        const float4 rank = crypto[near];
        matte = rank.y > 0.0 ? asuint(rank.x) : 0;
    }
    outCrypto[pixel] = matte;
}
