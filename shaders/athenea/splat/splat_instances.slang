// Copyright (c) 2026 jesus luque.
//
// ONE CLOUD DRAWN MANY TIMES: what a frame draws of each instance of an
// instanced cloud (a ParticleField under a PointInstancer, or native
// instancing), chosen on the device before the projection.
//
// An instance in view draws as many of its cloud's gaussians as its size on
// the screen asks for -- `splatsPerPixel` times the area of the circle its
// bounds cover, never fewer than `least` nor more than the cloud holds -- and
// all of them together at most `budget`: past it, every instance fewer, in
// proportion. Which gaussians: a golden step through the cloud from an
// offset of the instance's own, so a few are spread over the whole cloud and
// more are always a superset of fewer. What is left out is made up by
// drawing each one wider (by (N / n)^widenPower, up to maxWiden) and, where
// that stops short of the area dropped, denser (an opacity a standing for
// `denser` of them, 1 - (1 - a)^denser). The same numbers as the Unreal
// plugin's instanced component (GSRasterizePass.cpp's GSBuildInstancedView).
//
// Three kernels and two prefix sums:
//   instancesWant    an instance's place and how many it asks for (0: out of view)
//   (prefix sum)     where the wants start, and their total
//   instancesShare   the budget shared out: how many it draws
//   (prefix sum)     where its pairs start, and their total
//   instancesRecord  its record (frame.slang's kInstanceRecord layout), and
//                    the total ahead of the records
module splat_instances;

import athenea.splat.frame;

struct InstancesParams {
    uint   count;           // instances
    uint   splats;          // gaussians in the cloud
    uint   least;           // the fewest an instance in view draws
    uint   budget;          // the most pairs all of them draw together
    float  splatsPerPixel;  // 0: every instance in view draws the whole cloud
    float  maxWiden;
    float  widenPower;
    float  time;            // seconds, for an instance's own spin
    uint   dataFloats;      // floats of custom data an instance (0..16)
    uint   orthographic;
    float  focalX;
    float  focalY;
    float  centreX;
    float  centreY;
    float  width;
    float  height;
    float  nearZ;
    float  farZ;
    float  radius;          // the cloud's bounding sphere, in its own space
    float  pad0;
    float4 centre;          // xyz: its centre
    float4 prototype0;      // the prim's own transform (the prototype's), rows
    float4 prototype1;
    float4 prototype2;
    float4 view0;           // world -> view, rows
    float4 view1;
    float4 view2;
    float4 eyeWorld;        // xyz
};

ConstantBuffer<InstancesParams> params;
StructuredBuffer<float4>   instanceRows;   // the instancer chain's, 3 rows an instance, before the prototype's
StructuredBuffer<float>    instanceData;   // dataFloats an instance, in the chain's order
RWStructuredBuffer<float4> places;         // object -> world of each instance, 3 rows
RWStructuredBuffer<uint>   wanted;
StructuredBuffer<uint>     wantedStart;
StructuredBuffer<uint>     wantedTotal;
RWStructuredBuffer<uint>   drawn;
StructuredBuffer<uint>     drawnStart;
StructuredBuffer<uint>     drawnTotal;
RWStructuredBuffer<float4> records;

float4x4 full(float4 r0, float4 r1, float4 r2) {
    return float4x4(r0, r1, r2, float4(0.0, 0.0, 0.0, 1.0));
}

/// Custom data `k` of instance `i`, or its default where the instance carries
/// fewer floats (the Unreal plugin's layout, GaussianSplatInstancedComponent.h).
float customOf(uint i, uint k) {
    static const float kDefault[16] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0,
                                       1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    return k < params.dataFloats ? instanceData[i * params.dataFloats + k] : kDefault[k];
}

/// The instance's object to world: the chain's rows, the prototype's own,
/// then its spin about its own z (custom data 13: turns a second, 14: the
/// turn it starts at), which turns the cloud before anything else does.
float4x4 placeOf(uint k) {
    float4x4 m = mul(full(instanceRows[k * 3], instanceRows[k * 3 + 1], instanceRows[k * 3 + 2]),
                     full(params.prototype0, params.prototype1, params.prototype2));
    const float rate = customOf(k, 13);
    const float start = customOf(k, 14);
    if (rate != 0.0 || start != 0.0) {
        const float turns = rate * params.time + start;
        const float a = (turns - floor(turns)) * 6.28318531;
        const float c = cos(a);
        const float s = sin(a);
        m = mul(m, float4x4(c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0));
    }
    return m;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void instancesWant(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    if (k >= params.count) {
        return;
    }
    const float4x4 m = placeOf(k);
    places[k * 3] = m[0];
    places[k * 3 + 1] = m[1];
    places[k * 3 + 2] = m[2];
    // Its bounding sphere in the world, then in the view.
    const float3 centre = mul(m, float4(params.centre.xyz, 1.0)).xyz;
    const float grow = max(length(float3(m[0][0], m[1][0], m[2][0])),
                           max(length(float3(m[0][1], m[1][1], m[2][1])), length(float3(m[0][2], m[1][2], m[2][2]))));
    const float radius = params.radius * grow;
    const float4 c = float4(centre, 1.0);
    const float3 v = float3(dot(params.view0, c), dot(params.view1, c), dot(params.view2, c));
    // Out of view: wholly behind the near plane, past the far one, or outside
    // a side of the frustum (each side's plane, the sphere wholly beyond it).
    bool seen = v.z + radius > params.nearZ && v.z - radius < params.farZ;
    if (seen) {
        if (params.orthographic != 0) {
            const float x = params.focalX * v.x + params.centreX;
            const float y = params.focalY * v.y + params.centreY;
            const float rx = params.focalX * radius;
            const float ry = params.focalY * radius;
            seen = x + rx > 0.0 && x - rx < params.width && y + ry > 0.0 && y - ry < params.height;
        } else {
            // The side planes through the eye, as normals of unit length:
            // x / z between -cx / fx and (w - cx) / fx, the same in y.
            const float2 lx = float2(-params.centreX, params.width - params.centreX) / params.focalX;
            const float2 ly = float2(-params.centreY, params.height - params.centreY) / params.focalY;
            const float left = (v.x - lx.x * v.z) / sqrt(1.0 + lx.x * lx.x);
            const float right = (lx.y * v.z - v.x) / sqrt(1.0 + lx.y * lx.y);
            const float top = (v.y - ly.x * v.z) / sqrt(1.0 + ly.x * ly.x);
            const float bottom = (ly.y * v.z - v.y) / sqrt(1.0 + ly.y * ly.y);
            seen = left > -radius && right > -radius && top > -radius && bottom > -radius;
        }
    }
    uint want = 0u;
    if (seen && customOf(k, 3) > 0.0) {
        want = params.splats;
        if (params.splatsPerPixel > 0.0) {
            const float distance = max(length(centre - params.eyeWorld.xyz), radius * 0.25);
            const float pixels = params.orthographic != 0 ? radius * params.focalX
                                                          : radius * params.focalX / max(distance, 1.0e-6);
            const float asked = params.splatsPerPixel * 3.14159265 * pixels * pixels;
            want = uint(clamp(asked, float(params.least), float(params.splats)));
        }
    }
    wanted[k] = want;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void instancesShare(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    if (k >= params.count) {
        return;
    }
    const uint total = wantedTotal[0];
    const float share = total > params.budget ? float(params.budget) / float(total) : 1.0;
    const uint want = wanted[k];
    drawn[k] = want == 0u ? 0u : max(uint(float(want) * share), 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void instancesRecord(uint3 tid: SV_DispatchThreadID) {
    const uint k = tid.x;
    if (k >= params.count) {
        return;
    }
    const uint at = 1u + k * kInstanceRecord;
    if (k == 0u) {
        records[0] = float4(asfloat(drawnTotal[0]), 0.0, 0.0, 0.0);
    }
    const float4x4 m = full(places[k * 3], places[k * 3 + 1], places[k * 3 + 2]);
    const float4x4 view = mul(full(params.view0, params.view1, params.view2), m);
    records[at] = view[0];
    records[at + 1] = view[1];
    records[at + 2] = view[2];
    records[at + 3] = m[0];
    records[at + 4] = m[1];
    records[at + 5] = m[2];
    // The eye in the cloud's space: the inverse of the 3x3, then its origin.
    const float3x3 a = float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
    const float3 c0 = cross(a[1], a[2]);
    const float det = dot(a[0], c0);
    const float3x3 inverse = transpose(float3x3(c0, cross(a[2], a[0]), cross(a[0], a[1]))) / det;
    const float3 eye = mul(inverse, params.eyeWorld.xyz - float3(m[0].w, m[1].w, m[2].w));
    const uint n = drawn[k];
    const float splats = float(max(params.splats, 1u));
    const float fewer = n > 0u ? splats / float(n) : 1.0;
    const float widen = min(pow(fewer, params.widenPower), params.maxWiden);
    const float denser = clamp(fewer / (widen * widen), 1.0, 64.0);
    records[at + 6] = float4(eye, widen);
    records[at + 7] = float4(params.eyeWorld.xyz, denser);
    records[at + 8] = float4(customOf(k, 0), customOf(k, 1), customOf(k, 2), customOf(k, 3));
    records[at + 9] = float4(customOf(k, 4), customOf(k, 5), customOf(k, 6), customOf(k, 7));
    records[at + 10] = float4(customOf(k, 8), customOf(k, 9), customOf(k, 10), customOf(k, 11));
    records[at + 11] = float4(customOf(k, 12), customOf(k, 13), customOf(k, 14), customOf(k, 15));
    // Its own offset into the golden order: a hash of its index.
    uint h = k * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    const uint offset = h % max(params.splats, 1u);
    records[at + 12] = float4(asfloat(offset), asfloat(n), asfloat(drawnStart[k]), 0.0);
}
