// Copyright (c) 2026 jesus luque.
//
// WHAT A CLOUD CARRIES BESIDE ITS GAUSSIANS, through a decimation: which
// record each store splat is, what each kept gaussian stands for, the keys
// and material the decimation compares, and every attribute of a kept
// gaussian made from the records it stands for (lod_decimate.slang decides
// which those are). Apart from lod_decimate because Metal binds 31 buffers
// a kernel and Slang numbers a module's globals together.
module lod_attributes;
import athenea.lod.lod_blob;
import athenea.common.packing;
import athenea.common.octahedral;

public struct AttributeParams {
    public uint count;      // records, store splats, or kept gaussians
    public uint width;      // words a record
    public uint mode;       // how they merge (lodMergeAttribute); gather: 1 for splats; material: the component
    public uint base;       // gather: the first output slot of this part
};

StructuredBuffer<float4>          splatPositions;
StructuredBuffer<uint>            splatShape;
ConstantBuffer<AttributeParams>   params;

/// Each store splat's record: the Morton order, then the file's.
StructuredBuffer<uint>     storeOrder;   // per store splat: the cloud's splat
StructuredBuffer<uint>     origin;       // per cloud splat: its record
RWStructuredBuffer<uint>   recordOut;

[shader("compute")]
[numthreads(256, 1, 1)]
void lodRecordOf(uint3 tid: SV_DispatchThreadID) {
    const uint s = tid.x;
    if (s >= params.count) {
        return;
    }
    recordOut[s] = origin[storeOrder[s]];
}

/// What each kept gaussian stands for, as a run of store splats: a merge's
/// cell, or the one splat kept as it was.
StructuredBuffer<uint>     gatherSelected;
StructuredBuffer<uint>     gatherDest;
StructuredBuffer<uint2>    levelRange;
RWStructuredBuffer<uint2>  ranges;
StructuredBuffer<uint>     recordOf;      // per store splat: its record

[shader("compute")]
[numthreads(256, 1, 1)]
void lodGatherRanges(uint3 tid: SV_DispatchThreadID) {
    const uint i = tid.x;
    if (i >= params.count || gatherSelected[i] == 0) {
        return;
    }
    ranges[params.base + gatherDest[i]] = params.mode != 0 ? uint2(i, i + 1) : levelRange[i];
}

// A RECORD'S ATTRIBUTES: `width` words a record in `values` (and, for a rig,
// its weights in `weights`), in the file's order.
StructuredBuffer<uint>     values;
StructuredBuffer<uint>     weights;
RWStructuredBuffer<uint>   keyOut;
RWStructuredBuffer<float4> materialOut;
RWStructuredBuffer<uint>   merged;
RWStructuredBuffer<uint>   mergedWeights;
StructuredBuffer<uint>     keptShape;     // modes 5 and 6: the kept gaussians' shape, for their frame

uint fold(uint key, uint value) {
    key ^= value + 0x9E3779B9u + (key << 6) + (key >> 2);
    return key * 0x85EBCA6Bu;
}

/// The joint that carries a record most, of the `width` it names.
uint dominantJoint(uint r) {
    uint best = 0;
    float most = -1.0;
    for (uint k = 0; k < params.width; ++k) {
        const float w = asfloat(weights[r * params.width + k]);
        if (w > most) {
            most = w;
            best = values[r * params.width + k];
        }
    }
    return best;
}

/// One attribute folded into each record's key: its words (mode 1), or the
/// joint that carries it most (mode 3).
[shader("compute")]
[numthreads(256, 1, 1)]
void lodAttributeKey(uint3 tid: SV_DispatchThreadID) {
    const uint r = tid.x;
    if (r >= params.count) {
        return;
    }
    uint key = keyOut[r];
    if (params.mode == 3) {
        key = fold(key, dominantJoint(r));
    } else if (params.mode == 7) {
        // A lamp group's light: its brightness in bands of four times, and
        // all that is darker than a millionth as one band.
        const float3 v = float3(asfloat(values[r * 3]), asfloat(values[r * 3 + 1]), asfloat(values[r * 3 + 2]));
        const float lum = dot(v, float3(0.2126, 0.7152, 0.0722));
        key = fold(key, lum > 1.0e-6 ? uint(int(floor(log2(lum) * 0.5)) + 64) : 0u);
    } else {
        for (uint k = 0; k < params.width; ++k) {
            key = fold(key, values[r * params.width + k]);
        }
    }
    keyOut[r] = key;
}

/// One float of a record into its material vector, at component `mode`.
[shader("compute")]
[numthreads(256, 1, 1)]
void lodAttributeMaterial(uint3 tid: SV_DispatchThreadID) {
    const uint r = tid.x;
    if (r >= params.count) {
        return;
    }
    float4 m = materialOut[r];
    m[min(params.mode, 3u)] = asfloat(values[r]);
    materialOut[r] = m;
}

/// How much a store splat counts in a merge: as the moments count it, its
/// opacity times the area of its two long axes.
float weightOf(uint s) {
    const uint r = s * 4;
    const Blob b = blobOf(splatPositions[s], splatShape[r], splatShape[r + 1], splatShape[r + 2], splatShape[r + 3]);
    return b.opacity * discArea(b.scale);
}

static const uint kMostJoints = 16;

/// ONE ATTRIBUTE OF EACH KEPT GAUSSIAN, from the records it stands for.
///
///   0  floats: the mean, weighted as the moments weigh -- metallic,
///      roughness, a transfer, a normal
///   1  what may not be merged across (the key saw to it): the first
///      record's -- an id, a part, a sheet
///   2  bits: each one set where records holding at least half the weight
///      have it -- which ways out are open
///   3  a rig: the weights each joint carries, summed over the records, the
///      `width` heaviest kept and made whole again
///   4  a direction: the mean of mode 0, made a unit vector again -- a
///      shading normal (`primvars:athenea:splat:normal`)
///   8  the heaviest record's words as they are, the first on a tie -- where
///      on its source a gaussian stands (`athenea:splat:source*`)
///
/// A gaussian kept as it was takes its record's words as they are, in every
/// mode.
[shader("compute")]
[numthreads(64, 1, 1)]
void lodMergeAttribute(uint3 tid: SV_DispatchThreadID) {
    const uint o = tid.x;
    if (o >= params.count) {
        return;
    }
    const uint2 run = ranges[o];
    const uint width = params.width;
    const uint out = o * width;
    if (run.y - run.x <= 1 || params.mode == 1) {
        const uint r = recordOf[run.x];
        for (uint k = 0; k < width; ++k) {
            merged[out + k] = values[r * width + k];
            if (params.mode == 3) {
                mergedWeights[out + k] = weights[r * width + k];
            }
        }
        return;
    }
    if (params.mode == 8) {
        uint best = run.x;
        float most = -1.0;
        for (uint s = run.x; s < run.y; ++s) {
            const float w = weightOf(s);
            if (w > most) {
                most = w;
                best = s;
            }
        }
        const uint r = recordOf[best];
        for (uint k = 0; k < width; ++k) {
            merged[out + k] = values[r * width + k];
        }
        return;
    }
    if (params.mode == 5) {
        // ZONAL LOBES IN EACH GAUSSIAN'S OWN FRAME (transferZonal: per lobe the
        // octahedral (u, v) of its axis in that frame, then three zonal
        // coefficients). Averaged as numbers they mix axes of frames turned
        // apart; so each member's axis is taken to the world by its own frame
        // (as splat_relight's splatTransferFrame does), the axes and the
        // coefficients averaged by weight, and the axis taken into the kept
        // gaussian's frame.
        const float3x3 kept = axesOfQuaternion(decodeQuaternion(keptShape[o * 4]));
        for (uint lobe = 0; lobe < 2 && lobe * 5 + 4 < width; ++lobe) {
            float3 axis = float3(0.0);
            float3 z = float3(0.0);
            float total = 0.0;
            for (uint s = run.x; s < run.y; ++s) {
                const float w = weightOf(s);
                const uint r = recordOf[s] * width + lobe * 5;
                const float3x3 frame = axesOfQuaternion(decodeQuaternion(splatShape[s * 4]));
                const float3 local = octDecode(float2(asfloat(values[r]), asfloat(values[r + 1])));
                axis += w * normalize(mul(frame, local));
                z += w * float3(asfloat(values[r + 2]), asfloat(values[r + 3]), asfloat(values[r + 4]));
                total += w;
            }
            const float3 world = dot(axis, axis) > 1.0e-30 ? normalize(axis) : float3(kept[0][2], kept[1][2], kept[2][2]);
            const float2 square = octEncode(normalize(mul(transpose(kept), world)));
            const uint at = out + lobe * 5;
            merged[at] = asuint(square.x);
            merged[at + 1] = asuint(square.y);
            z /= max(total, 1.0e-30);
            merged[at + 2] = asuint(z.x);
            merged[at + 3] = asuint(z.y);
            merged[at + 4] = asuint(z.z);
        }
        return;
    }
    if (params.mode == 6) {
        // A SHAPE OPERATOR IN THE GAUSSIAN'S FIRST TWO AXES (curvature: uu, uv,
        // vv): each member's into the world, U S U^T with U its two first
        // axes, averaged by weight, and back into the kept gaussian's own two.
        float3x3 sum = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
        float total = 0.0;
        for (uint s = run.x; s < run.y; ++s) {
            const float w = weightOf(s);
            const uint r = recordOf[s] * width;
            const float3x3 frame = axesOfQuaternion(decodeQuaternion(splatShape[s * 4]));
            const float3 u = float3(frame[0][0], frame[1][0], frame[2][0]);
            const float3 v = float3(frame[0][1], frame[1][1], frame[2][1]);
            const float uu = asfloat(values[r]), uv = asfloat(values[r + 1]), vv = asfloat(values[r + 2]);
            sum += w * (uu * float3x3(u.x * u, u.y * u, u.z * u) + vv * float3x3(v.x * v, v.y * v, v.z * v) +
                        uv * (float3x3(u.x * v, u.y * v, u.z * v) + float3x3(v.x * u, v.y * u, v.z * u)));
            total += w;
        }
        sum /= max(total, 1.0e-30);
        const float3x3 kept = axesOfQuaternion(decodeQuaternion(keptShape[o * 4]));
        const float3 u = float3(kept[0][0], kept[1][0], kept[2][0]);
        const float3 v = float3(kept[0][1], kept[1][1], kept[2][1]);
        merged[out] = asuint(dot(u, mul(sum, u)));
        merged[out + 1] = asuint(dot(u, mul(sum, v)));
        merged[out + 2] = asuint(dot(v, mul(sum, v)));
        return;
    }
    if (params.mode == 0) {
        for (uint k = 0; k < width; ++k) {
            float sum = 0.0;
            float total = 0.0;
            for (uint s = run.x; s < run.y; ++s) {
                const float w = weightOf(s);
                sum += w * asfloat(values[recordOf[s] * width + k]);
                total += w;
            }
            merged[out + k] = asuint(total > 0.0 ? sum / total : asfloat(values[recordOf[run.x] * width + k]));
        }
        return;
    }
    if (params.mode == 4) {
        float length2 = 0.0;
        for (uint k = 0; k < width; ++k) {
            float sum = 0.0;
            for (uint s = run.x; s < run.y; ++s) {
                sum += weightOf(s) * asfloat(values[recordOf[s] * width + k]);
            }
            merged[out + k] = asuint(sum);
            length2 += sum * sum;
        }
        // Children facing every way at once: the first record's, as it was.
        const bool some = length2 > 1.0e-30;
        for (uint k = 0; k < width; ++k) {
            merged[out + k] = some ? asuint(asfloat(merged[out + k]) * rsqrt(length2))
                                   : values[recordOf[run.x] * width + k];
        }
        return;
    }
    if (params.mode == 2) {
        float total = 0.0;
        for (uint s = run.x; s < run.y; ++s) {
            total += weightOf(s);
        }
        for (uint k = 0; k < width; ++k) {
            uint word = 0;
            for (uint bit = 0; bit < 32; ++bit) {
                float open = 0.0;
                for (uint s = run.x; s < run.y; ++s) {
                    if (((values[recordOf[s] * width + k] >> bit) & 1u) != 0u) {
                        open += weightOf(s);
                    }
                }
                word |= open * 2.0 >= total ? (1u << bit) : 0u;
            }
            merged[out + k] = word;
        }
        return;
    }
    // A rig: every joint any record names, and what it carries in all.
    uint joints[kMostJoints];
    float carried[kMostJoints];
    for (uint j = 0; j < kMostJoints; ++j) {
        joints[j] = 0u;
        carried[j] = 0.0;
    }
    uint named = 0;
    for (uint s = run.x; s < run.y; ++s) {
        const float w = weightOf(s);
        const uint r = recordOf[s];
        for (uint k = 0; k < width; ++k) {
            const uint joint = values[r * width + k];
            const float share = asfloat(weights[r * width + k]) * w;
            if (!(share > 0.0)) {
                continue;
            }
            uint at = named;
            for (uint j = 0; j < named; ++j) {
                if (joints[j] == joint) {
                    at = j;
                }
            }
            if (at == named) {
                if (named == kMostJoints) {
                    continue;   // past sixteen joints in one merge: the lightest go
                }
                joints[named] = joint;
                carried[named] = 0.0;
                named += 1;
            }
            carried[at] += share;
        }
    }
    float kept = 0.0;
    for (uint k = 0; k < width; ++k) {
        uint heaviest = kMostJoints;
        for (uint j = 0; j < named; ++j) {
            if (carried[j] >= 0.0 && (heaviest == kMostJoints || carried[j] > carried[heaviest])) {
                heaviest = j;
            }
        }
        if (heaviest == kMostJoints) {
            merged[out + k] = 0u;
            mergedWeights[out + k] = asuint(0.0);
            continue;
        }
        merged[out + k] = joints[heaviest];
        mergedWeights[out + k] = asuint(carried[heaviest]);
        kept += carried[heaviest];
        carried[heaviest] = -1.0;
    }
    for (uint k = 0; k < width; ++k) {
        mergedWeights[out + k] = asuint(kept > 0.0 ? asfloat(mergedWeights[out + k]) / kept : 0.0);
    }
}
