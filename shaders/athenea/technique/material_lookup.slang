// Copyright (c) 2026 jesus luque.
//
// Which material a visibility sample wears, and what the shading kernels and
// the cutout visibility passes read to evaluate it: a row per material (its
// compiled function and where its values sit in the blob), the GeomSubset
// tables that override an instance's row, and the frame's view to world.
module material_lookup;
__exported import athenea.technique.material_surface;

public struct MaterialRecord {
    public uint function;   // 0: the fallback (displayColor); k: the k-th compiled module
    public uint blob;       // its first word in the blob
    public uint flags;
    /// A transmitting row's (kMaterialTransmits) constants, for a ray that
    /// does not evaluate it: the transmission's weight and colour, red,
    /// green and blue in the low three bytes, and its index over 1 to 4 in
    /// the high one, unorm (transmissionTint, transmissionIndex).
    public uint pad0;
};

/// What a transmitting row lets through a crossing, before Fresnel: its
/// weight times its colour, linear rgb.
public float3 transmissionTint(__constref MaterialRecord m) {
    return float3(float(m.pad0 & 0xffu), float((m.pad0 >> 8) & 0xffu), float((m.pad0 >> 16) & 0xffu)) / 255.0;
}

/// Its dielectric's index.
public float transmissionIndex(__constref MaterialRecord m) {
    return 1.0 + 3.0 * float(m.pad0 >> 24) / 255.0;
}

/// MaterialRecord.flags
public static const uint kMaterialCutout = 1u;   // its opacity says whether a sample is there: cut, never blended
/// A UsdPreviewSurface in transparent opacity mode: the path tracer keeps the
/// specular whole and lets (1 - opacity) straight through (MaterialPrograms.h).
public static const uint kMaterialTransparent = 2u;
/// It lets light through (a transmission, or a transparent opacity): a ray
/// that asks only whether the way is open looks at it rather than stopping
/// (the bake's cells, the path tracer's `pathThrough`).
public static const uint kMaterialTransmits = 8u;
/// Its transmission is a delta -- a thin wall, or a smooth solid -- so a
/// path tracer's shadow ray passes it tinted rather than stopping
/// (PathTracer's glassPasses, `athenea:glassShadows`).
public static const uint kMaterialGlassShadow = 16u;
/// And a thin wall: one face is the whole glass.
public static const uint kMaterialThinGlass = 32u;
/// It may give off light: the mesh lights probe its triangles (MeshLights.h).
public static const uint kMaterialEmits = 64u;
/// The least probability a transparent surface is kept with, by a raster
/// pixel's lot or a path's: held off zero so a window at opacity 0 still
/// reflects, one sample in twenty at twenty times the weight.
public static const float kTransparentKeep = 0.05;
/// The same everywhere on a surface: no texture, no primvar, no pattern of
/// position (technique::kMaterialUniform).
public static const uint kMaterialUniform = 4u;

public struct MaterialLookupParams {
    public float time;
    /// 1: a fractional opacity is cut by a pixel's lot (the raster route,
    /// which draws once). 0: only an opacity of zero cuts, and the path
    /// tracer casts the lot itself, one a sample.
    public uint  alphaDither;
    /// Which of the frame's glass a visibility pass keeps (screen-space
    /// refraction): kGlassLayerAll every surface, as every frame did;
    /// kGlassLayerBehind none that transmits, so the pass sees what stands
    /// behind the glass; kGlassLayerExit only a solid glass's back faces,
    /// where a ray that went into it comes out; kGlassLayerEntry only what
    /// transmits, the faces the eye would see.
    public uint  glassLayer;
    public uint  pad2;
};

public static const uint kGlassLayerAll = 0u;
public static const uint kGlassLayerBehind = 1u;
public static const uint kGlassLayerExit = 2u;
public static const uint kGlassLayerEntry = 3u;

public StructuredBuffer<MaterialRecord> materials;
public StructuredBuffer<uint>           triangleSubsets;   // per triangle: 0, or its GeomSubset + 1; top bit: invisible face
public StructuredBuffer<uint>           subsetRows;        // per mesh subset: its material row, 0 for the instance's
public ConstantBuffer<ViewToWorld>      toWorld;
public ConstantBuffer<MaterialLookupParams> lookup;

/// The row a surface wears: its instance's, unless its triangle is in a
/// GeomSubset that binds one of its own.
public uint materialRowOf(__constref Surface s) {
    uint row = (s.instance.flags >> 8) & 0xFFFFu;   // bits 24 and up are the mesh lights' (mesh_lights.slang)
    const uint subset = triangleSubsets[s.mesh.firstTriangle + s.triangle] & 0x7FFFFFFFu;
    if (subset != 0) {
        const uint subsetRow = subsetRows[s.mesh.subsetBase + subset - 1];
        row = subsetRow != 0 ? subsetRow : row;
    }
    return row;
}
