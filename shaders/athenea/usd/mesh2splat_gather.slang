// Copyright (c) 2026 jesus luque.
//
// What one run of the mesh2splat effect wrote, into the cloud's own buffers,
// on the device.
//
// The effect writes its records into a picture: `recordEntries` float4
// entries a gaussian, in rows of `width` entries padded to `stride` pixels --
// (position, opacity), the three sizes, the rotation, the colour, then
// (shading normal, metallic) and (roughness, transmission, u, v), three more
// with the joints that carry it (two of them and one of how their weights
// change), and three more where the material displaces
// (the flat surface under it, that surface's normal, the relief's). This
// lays them out as the cloud keeps them, at `destFirst` in buffers that hold
// every run of the conversion:
//
//   records     `perRecord` floats a gaussian, `io::RawSplats`' layout as
//               `athenea mesh2splat` declares it (the canonical fourteen, then
//               metallic, roughness, transmission, the shading normal and
//               the emission -- zeros where the stage emits nothing; the
//               harmonics after it are zeros until the bake writes them;
//               and last, where a material of the stage layers anything
//               over its base, the thirteen floats of its specular, coat and
//               sheen)
//   rays        three float4 a gaussian, the bake's own layout
//               (`technique::BakePoints`): the point of the surface under it,
//               w left for the ray's offset (mesh2splat_span), that
//               surface's normal with the gaussian's footprint in w
//               (negative unless `overArea`: the cells alone take it), and the way the relief turned it (w 1) or zeros;
//               that w plus a quarter of the material's metalness, which the
//               bake reads to tell a dark metal from a polish (`bakeBody`)
//   influences  two float4 a gaussian, (joint, weight) four times, where a
//               skeleton carries it
//   gradients   three words a gaussian, the record's ninth entry's bits: two
//               halves each, how the first three joints' weights change along
//               its two axes (`jointWeightGradients`)
//   samplings   four words a gaussian: what of its material the TX bake reads
//               back (StageMaterial::sampled's bits), the base weight a
//               sampled colour is multiplied by, and the roughness and coat
//               roughness the conversion was handed, as float bits
//               (m2sTransferInto)
//   sources     where on its source each gaussian stands, from the picture's
//               very last entry (the effect's `writeSource`): (the mesh's
//               rank, the mesh's own triangle -- a subset's listed triangle
//               taken back to its mesh's numbering -- the cell i | j << 16,
//               its rank among the triangle's gaussians)
//   sourceUv    the st of its point, NaN where the mesh has none
//
// It used to be done a splat at a time on the processor, out of a picture
// read back for the purpose; nothing here computes, it only moves.
module mesh2splat_gather;

struct GatherParams {
    uint count;           ///< gaussians this run wrote
    uint destFirst;       ///< the first of them in the whole cloud
    uint recordEntries;   ///< float4 entries a gaussian in the picture
    uint ownEntries;      ///< the record's own; the displaced three follow them
    uint width;           ///< entries a row of the picture
    uint stride;          ///< pixels a row of it, padded
    uint perRecord;       ///< floats a record in `records`
    uint displaced;       ///< the picture carries the flat surface and the relief
    uint carried;         ///< and the joints
    uint overArea;        ///< the footprint goes to the bake (a simplified block)
    uint emits;           ///< the picture's last entry a gaussian (before the layers') is the light it gives off
    /// The picture's last four entries a gaussian are what the material
    /// layers over its base, and the record's last thirteen floats take them.
    uint lobes;
    /// The picture's very last entry a gaussian is the surface's shape
    /// operator (Mesh2Splat's `writeCurvature`), which goes to `curvatures`.
    uint curved;
    /// The run's material: what the bake reads back of it, and what was read
    /// here (`samplings`).
    uint  sampled;
    float baseWeight;
    float roughness;
    float coatRoughness;
    /// The picture's very last entry a gaussian is where on its source it
    /// stands (Mesh2Splat's `writeSource`), which goes to `sources`.
    uint  sourced;
    uint  meshRank;       ///< the run's mesh, by its rank among the stage's prim paths
    uint  listed;         ///< the run is a subset's: its triangle i is `pieceTriangles[i]` of the mesh
    uint  hasUv;          ///< the mesh has st (else `sourceUv` is NaN)
    /// 0: a fibre is baked as a surface facing its own normal, not turned
    /// about its tangent (mesh2splat --fibre-plain-bake).
    uint  fibreBake;
};

StructuredBuffer<float4>     picture;
RWStructuredBuffer<float>    records;
RWStructuredBuffer<float4>   rays;
RWStructuredBuffer<float4>   influences;
RWStructuredBuffer<uint>     gradients;
RWStructuredBuffer<float>    curvatures;   // three a gaussian, where `curved`
RWStructuredBuffer<uint4>    samplings;    // one a gaussian
StructuredBuffer<uint>       pieceTriangles;   // a subset's triangles, in its mesh's numbering, where `listed`
RWStructuredBuffer<uint4>    sources;      // one a gaussian, where `sourced`
RWStructuredBuffer<float2>   sourceUv;     // one a gaussian, where `sourced`
ConstantBuffer<GatherParams> gather;

float4 entryOf(uint splat, uint component) {
    const uint index = splat * gather.recordEntries + component;
    return picture[(index / gather.width) * gather.stride + index % gather.width];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void m2sGather(uint3 tid: SV_DispatchThreadID) {
    const uint splat = tid.x;
    if (splat >= gather.count) {
        return;
    }
    const float4 position = entryOf(splat, 0);
    const float4 sizes = entryOf(splat, 1);
    const float4 rotation = entryOf(splat, 2);
    const float4 rgb = entryOf(splat, 3);
    const float4 shading = entryOf(splat, 4);
    const float4 surface = entryOf(splat, 5);

    const uint out = gather.destFirst + splat;
    const uint at = out * gather.perRecord;
    samplings[out] = uint4(gather.sampled, asuint(gather.baseWeight), asuint(gather.roughness),
                           asuint(gather.coatRoughness));
    records[at + 0] = position.x;
    records[at + 1] = position.y;
    records[at + 2] = position.z;
    records[at + 3] = position.w;
    records[at + 4] = sizes.x;
    records[at + 5] = sizes.y;
    records[at + 6] = sizes.z;
    records[at + 7] = rotation.x;
    records[at + 8] = rotation.y;
    records[at + 9] = rotation.z;
    records[at + 10] = rotation.w;
    records[at + 11] = rgb.x;
    records[at + 12] = rgb.y;
    records[at + 13] = rgb.z;
    records[at + 14] = shading.w;   // metallic
    records[at + 15] = surface.x;   // roughness
    records[at + 16] = surface.y;   // transmission
    records[at + 17] = shading.x;   // the shading normal
    records[at + 18] = shading.y;
    records[at + 19] = shading.z;
    // What it gives off: the record's last entry, where the stage emits.
    const uint sourceEntries = gather.sourced != 0 ? 1u : 0u;
    // The entries after the layers: the shape operator, then the source.
    const uint tailEntries = (gather.curved != 0 ? 1u : 0u) + sourceEntries;
    const uint layerEntries = gather.lobes != 0 ? 4u : 0u;
    const float4 emitted =
        gather.emits != 0 ? entryOf(splat, gather.recordEntries - 1 - layerEntries - tailEntries) : float4(0.0);
    records[at + 20] = emitted.x;
    records[at + 21] = emitted.y;
    records[at + 22] = emitted.z;
    // The harmonics' room, zero until a bake writes it: a cloud that is not
    // baked declares none, and one whose bake found nothing keeps these.
    for (uint k = 23; k < gather.perRecord; ++k) {
        records[at + k] = 0.0;
    }
    // WHAT THE MATERIAL LAYERS OVER ITS BASE: the record's last thirteen
    // floats, after the harmonics, in packing.slang's record order.
    if (gather.lobes != 0) {
        const uint last = gather.recordEntries - tailEntries;
        const float4 specular = entryOf(splat, last - 4);   // colour, weight
        const float4 coat = entryOf(splat, last - 3);       // weight, roughness, index, specular's index
        const float4 sheen = entryOf(splat, last - 2);      // colour, roughness
        const float4 darkening = entryOf(splat, last - 1);  // the coat's darkening
        const uint l = at + gather.perRecord - 13;
        records[l + 0] = specular.w;
        records[l + 1] = specular.x;
        records[l + 2] = specular.y;
        records[l + 3] = specular.z;
        records[l + 4] = coat.w;
        records[l + 5] = coat.x;
        records[l + 6] = coat.y;
        records[l + 7] = coat.z;
        records[l + 8] = sheen.x;
        records[l + 9] = sheen.y;
        records[l + 10] = sheen.z;
        records[l + 11] = sheen.w;
        records[l + 12] = darkening.x;
    }
    if (gather.sourced != 0) {
        const float4 at = entryOf(splat, gather.recordEntries - 1);
        const uint triangle = asuint(at.x);
        const uint meshTriangle = gather.listed != 0 ? pieceTriangles[triangle] : triangle;
        sources[out] = uint4(gather.meshRank, meshTriangle, (asuint(at.y) & 0xFFFFu) | (asuint(at.z) << 16),
                             asuint(at.w));
        sourceUv[out] = gather.hasUv != 0 ? surface.zw : float2(asfloat(0x7FC00000u));
    }
    if (gather.curved != 0) {
        const float4 shape = entryOf(splat, gather.recordEntries - 1 - sourceEntries);
        curvatures[out * 3 + 0] = shape.x;
        curvatures[out * 3 + 1] = shape.y;
        curvatures[out * 3 + 2] = shape.z;
    }

    // WHERE THE BAKE STANDS AND WHICH WAY IT LOOKS. A displaced gaussian is
    // baked from the flat surface under it -- the only one the tracer holds
    // -- and faces as the relief does.
    // Positive: the paths spread over it too (a simplified block). Negative:
    // only a transfer's cells are traced over it (PathTracer's
    // bakeCellOrigin), the paths stay at the centre.
    const float footprint = gather.overArea != 0 ? sizes.x : -sizes.x;
    if (gather.displaced != 0) {
        const float4 flat = entryOf(splat, gather.ownEntries);
        const float4 flatNormal = entryOf(splat, gather.ownEntries + 1);
        const float4 relief = entryOf(splat, gather.ownEntries + 2);
        rays[out * 3 + 0] = float4(flat.xyz, 0.0);
        rays[out * 3 + 1] = float4(flatNormal.xyz, footprint);
        rays[out * 3 + 2] = float4(relief.xyz, 1.0 + 0.25 * saturate(shading.w));
    } else if (sizes.w > 0.0 && gather.fibreBake != 0) {
        // A FIBRE (Mesh2Splat's `fibre`): record 1's w is the strand's radius.
        // The bake turns its normal about the tangent (PathTracer's
        // bakeFibre), so the third entry is the tangent -- the first axis of
        // the rotation, w x y z -- and minus the radius.
        const float qw = rotation.x;
        const float qx = rotation.y;
        const float qy = rotation.z;
        const float qz = rotation.w;
        const float3 tangent = float3(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz),
                                      2.0 * (qx * qz - qw * qy));
        rays[out * 3 + 0] = float4(position.xyz, 0.0);
        rays[out * 3 + 1] = float4(shading.xyz, footprint);
        rays[out * 3 + 2] = float4(normalize(tangent), -sizes.w);
    } else {
        // A fibre baked plain stands on its strand's side its normal faces.
        rays[out * 3 + 0] = float4(position.xyz + shading.xyz * max(sizes.w, 0.0), 0.0);
        rays[out * 3 + 1] = float4(shading.xyz, footprint);
        rays[out * 3 + 2] = float4(0.0, 0.0, 0.0, 0.25 * saturate(shading.w));
    }

    if (gather.carried != 0) {
        influences[out * 2 + 0] = entryOf(splat, 6);
        influences[out * 2 + 1] = entryOf(splat, 7);
        // Bits, not numbers: the effect packed halves into the floats.
        const float4 slopes = entryOf(splat, 8);
        gradients[out * 3 + 0] = asuint(slopes.x);
        gradients[out * 3 + 1] = asuint(slopes.y);
        gradients[out * 3 + 2] = asuint(slopes.z);
    }
}

/// A gaussian nothing carries, in a cloud a skeleton does: four joints of no
/// weight, which the skinner reads as "leave it where the bind pose put it".
/// The influences stay one to one with the gaussians.
[shader("compute")]
[numthreads(64, 1, 1)]
void m2sNoInfluence(uint3 tid: SV_DispatchThreadID) {
    const uint splat = tid.x;
    if (splat >= gather.count) {
        return;
    }
    const uint out = gather.destFirst + splat;
    influences[out * 2 + 0] = float4(0.0);
    influences[out * 2 + 1] = float4(0.0);
    // Nor do its weights change across it.
    gradients[out * 3 + 0] = 0u;
    gradients[out * 3 + 1] = 0u;
    gradients[out * 3 + 2] = 0u;
}
