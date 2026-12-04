// Copyright (c) 2026 jesus luque.
//
// TextureStore's checks: a byte pattern generated here and written to a file,
// read back through the store and compared texel by texel; samples through
// the texture table, as materials take them.
module material_textures;
import athenea.material.texture_table;

struct PatternParams {
    uint  width;
    uint  height;
    uint  constant;     // 1: every texel `colour`, for UDIM tiles
    uint  count;        // probes
    float colourR; float colourG; float colourB; float tolerance;
};

RWStructuredBuffer<uint>      words;     // pattern: RGBA8 file bytes, top row first
Texture2D<float4>             level;     // check: a slot's texture, a level of it
Texture2D<float4>             other;     // agree: the same level read another way
RWStructuredBuffer<uint>      counts;
RWStructuredBuffer<float4>    probes;    // table probe: uv (xy), id (z), expected-found (w) in; sample out
RWStructuredBuffer<float4>    sampled;
ParameterBlock<TextureTable>  table;
ConstantBuffer<PatternParams> params;

uint patternByte(uint x, uint y, uint c) {
    if (params.constant != 0) {
        const float3 colour = float3(params.colourR, params.colourG, params.colourB);
        return c == 3 ? 255u : uint(round(colour[c] * 255.0));
    }
    return (x * 31u + y * 17u + c * 53u + (x * y) % 7u) % 256u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void materialPattern(uint3 tid: SV_DispatchThreadID) {
    for (uint y = 0; y < params.height; ++y) {
        for (uint x = 0; x < params.width; ++x) {
            for (uint c = 0; c < 4; ++c) {
                const uint index = (y * params.width + x) * 4 + c;
                words[index >> 2] |= patternByte(x, y, c) << ((index & 3u) * 8u);
            }
        }
    }
}

/// Level 0 of the slot's texture against the pattern, v up: texel row y is
/// file row height - 1 - y. Stored bytes, whatever the view decodes.
[shader("compute")]
[numthreads(1, 1, 1)]
void materialLevelCheck(uint3 tid: SV_DispatchThreadID) {
    uint wrong = 0;
    for (uint y = 0; y < params.height; ++y) {
        for (uint x = 0; x < params.width; ++x) {
            const float4 got = level.Load(int3(int(x), int(y), 0));
            for (uint c = 0; c < 4; ++c) {
                const float want = float(patternByte(x, params.height - 1 - y, c)) / 255.0;
                wrong += abs(got[c] - want) > 0.5 / 255.0 ? 1u : 0u;
            }
        }
    }
    counts[0] = wrong;
    counts[1] = params.width * params.height * 4;
}

/// Level 0 of a Radiance picture's texture against the pattern taken as its
/// file's bytes -- three mantissas and the exponent they share, m 2^(e - 136),
/// nothing where the exponent is 0 -- v up as above. counts[0]: components
/// off by more than a millionth of what they should be.
[shader("compute")]
[numthreads(1, 1, 1)]
void materialRadianceCheck(uint3 tid: SV_DispatchThreadID) {
    uint wrong = 0;
    for (uint y = 0; y < params.height; ++y) {
        for (uint x = 0; x < params.width; ++x) {
            const float4 got = level.Load(int3(int(x), int(y), 0));
            const uint fileRow = params.height - 1 - y;
            const uint e = patternByte(x, fileRow, 3);
            for (uint c = 0; c < 3; ++c) {
                const float want = e == 0u ? 0.0 : float(patternByte(x, fileRow, c)) * ldexp(1.0, int(e) - 136);
                wrong += abs(got[c] - want) > 1.0e-6 * want ? 1u : 0u;
            }
        }
    }
    counts[0] = wrong;
    counts[1] = params.width * params.height * 3;
}

/// A level's mean, decoded from sRGB when asked (colour 0: raw, 1: sRGB).
[shader("compute")]
[numthreads(1, 1, 1)]
void materialLevelMean(uint3 tid: SV_DispatchThreadID) {
    float4 sum = float4(0.0);
    for (uint y = 0; y < params.height; ++y) {
        for (uint x = 0; x < params.width; ++x) {
            float4 t = level.Load(int3(int(x), int(y), 0));
            if (params.colourR > 0.5) {
                t.rgb = select(t.rgb <= 0.04045, t.rgb / 12.92, pow((t.rgb + 0.055) / 1.055, 2.4));
            }
            sum += t;
        }
    }
    sampled[0] = sum / float(params.width * params.height);
}

/// Samples through the table at given uvs; found goes into w.
[shader("compute")]
[numthreads(1, 1, 1)]
void materialTableProbe(uint3 tid: SV_DispatchThreadID) {
    for (uint i = 0; i < params.count; ++i) {
        bool found;
        const float4 value = sampleTexture(table, uint(probes[i].z), 0, probes[i].xy, float2(0.0), float2(0.0), found);
        sampled[i] = float4(value.rgb, found ? 1.0 : 0.0);
    }
}

/// The two ways a target may filter one footprint: the gradients, which a
/// compute entry point can ask for here but not on every target, and the
/// level footprintLod picks from them. Isotropic, where they must agree.
[shader("compute")]
[numthreads(1, 1, 1)]
void materialFootprint(uint3 tid: SV_DispatchThreadID) {
    uint differ = 0;
    for (uint i = 0; i < params.count; ++i) {
        const uint id = uint(probes[i].z);
        const float scale = probes[i].w;
        const float2 dx = float2(scale, 0.0);
        const float2 dy = float2(0.0, scale);
        bool found;
        const float4 graded = sampleTexture(table, id, 0, probes[i].xy, dx, dy, found);
        const TextureRecord record = table.records[id];
        const float lod = footprintLod(record, dx, dy);
        const float4 levelled = table.textures[record.slot].SampleLevel(table.samplers[0], probes[i].xy, lod);
        sampled[i] = float4(levelled.rgb, lod);
        differ += any(abs(graded.rgb - levelled.rgb) > params.tolerance) ? 1u : 0u;
    }
    counts[0] = differ;
}

/// Two textures of the same file read two ways, level against level: how
/// many texels were compared (counts[0]) and the largest difference in any
/// channel, as float bits (counts[1]), and how many texels differ by more
/// than params.tolerance (counts[2]).
[shader("compute")]
[numthreads(1, 1, 1)]
void materialLevelsAgree(uint3 tid: SV_DispatchThreadID) {
    float worst = 0.0;
    uint over = 0;
    for (uint y = 0; y < params.height; ++y) {
        for (uint x = 0; x < params.width; ++x) {
            const float4 d = abs(level.Load(int3(int(x), int(y), 0)) - other.Load(int3(int(x), int(y), 0)));
            const float most = max(max(d.x, d.y), max(d.z, d.w));
            worst = max(worst, most);
            over += most > params.tolerance ? 1u : 0u;
        }
    }
    counts[0] = params.width * params.height;
    counts[1] = asuint(worst);
    counts[2] = over;
}
