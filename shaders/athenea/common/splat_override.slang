// Copyright (c) 2026 jesus luque.
//
// WHAT A PRIM'S GAUSSIANS ARE MADE OF, SAID AGAIN FOR THE FRAME.
//
// A converted cloud carries the prim each gaussian came from -- the same id
// the Cryptomatte writes -- so the id a pixel hands back is also a selection:
// every gaussian of that prim, which is every gaussian that was standing on
// one material when `athenea mesh2splat` walked it. A table keyed on that id is
// therefore a material override, and picking is how you address it.
//
// It is read, never baked: the cloud's own `pbr` and colours stay as the file
// wrote them, and a row here is an opinion the frame holds over them. Clearing
// the row puts the file back, and nothing on disk is touched.
//
// Four float4 a row, so the host writes it without a struct layout to agree on:
//
//   row*4     (asfloat(id), metallic, roughness, transmission)
//   row*4 + 1 (tintR, tintG, tintB, replace)
//   row*4 + 2 (asfloat(albedoMap), asfloat(roughnessMap), asfloat(normalMap), metresPerTile)
//   row*4 + 3 (rotation, sharpness, normalStrength, 0)
//
// A negative metallic, roughness or transmission means "leave what the
// gaussian carries", which is what an untouched slider sends: a prim whose
// roughness came out of a map is not flattened by moving its tint.
//
// `replace` of 0 multiplies the gaussian's colour by the tint; 1 makes the
// tint the colour, which is what saying a feathered bird is clear glass needs:
// a texture multiplied by white is still the texture.
//
// MAPS, LAID ON BY THREE PLANES. A captured cloud has no texture coordinates,
// so a map is projected along the three world axes -- the gaussian's world
// position read on the plane each axis is the normal of -- and the three are
// mixed by |n|^sharpness of the gaussian's shading normal. `metresPerTile` is
// how much of the world one repeat of the image covers; `rotation` (radians)
// turns the image within each plane, which is what lining a floor's tiles up
// with its walls asks for. A map index of 0xFFFFFFFF is no map.
//
// The images are in this same buffer, after the rows, so the projection
// binds nothing it did not bind before (it is at Metal's thirty-one): at
// `count * 4` a header per map, (asfloat(first texel), asfloat(width),
// asfloat(height), asfloat(levels)), then the texels, one float4 each, in
// linear light, bottom row first, every level of its chain one after another.
// The host fills them from the texture table with `usd/texture_rows`, so the
// colour space and the filter are the ones a material would have had.
//
// THE LEVEL a gaussian reads is the one whose texel is its own size: its
// largest sigma in the world over what a texel covers. It depends on nothing
// but the gaussian, so it does not move with the camera and a map does not
// shimmer when the view does; a gaussian could not show a finer pattern than
// itself anyway.
//
// The albedo takes `replace` as the tint does: 1 (what a map row defaults
// to) makes map x tint the colour, 0 multiplies the gaussian's own by it. The
// roughness map's green channel is read, the glTF packing mesh2splat reads
// too (a grey file has it in every channel), times the row's roughness where
// one was said. The normal map is in the plane's own tangent frame, blended
// as a whiteout per plane -- the plane's image mirrored on the side facing
// down its axis, so that it is not read backwards there -- and the three
// mixed as the colours are.
module splat_override;

public static const uint kSplatOverrideRow = 4;
public static const uint kSplatOverrideNoMap = 0xFFFFFFFFu;

public struct SplatOverride {
    public float  metallic;       ///< < 0: the gaussian's own
    public float  roughness;
    public float  transmission;
    public float3 tint;           ///< multiplies the colour, or is it (`replace`)
    public bool   replace;
    public bool   found;
    public uint   albedoMap;      ///< header index, or kSplatOverrideNoMap
    public uint   roughnessMap;
    public uint   normalMap;
    public float  metresPerTile;
    public float  rotation;       ///< radians, within each plane
    public float  sharpness;      ///< the exponent on |n| that mixes the planes
    public float  normalStrength;
    public float  subsurface;     ///< the share of the diffuse that scatters inside (the cloud's table)
};

public SplatOverride splatOverrideNone() {
    SplatOverride o;
    o.metallic = -1.0;
    o.roughness = -1.0;
    o.transmission = -1.0;
    o.tint = float3(1.0);
    o.replace = false;
    o.found = false;
    o.albedoMap = kSplatOverrideNoMap;
    o.roughnessMap = kSplatOverrideNoMap;
    o.normalMap = kSplatOverrideNoMap;
    o.metresPerTile = 1.0;
    o.rotation = 0.0;
    o.sharpness = 4.0;
    o.normalStrength = 1.0;
    o.subsurface = 0.0;
    return o;
}

/// The row for `id`, or none. A linear walk: a frame holds a handful of these
/// -- one per prim somebody has touched -- and a table nobody touched costs
/// the `count == 0` test alone.
public SplatOverride splatOverrideFor(StructuredBuffer<float4> rows, uint count, uint id) {
    SplatOverride o = splatOverrideNone();
    for (uint k = 0; k < count; ++k) {
        const float4 head = rows[k * kSplatOverrideRow];
        if (asuint(head.x) != id) {
            continue;
        }
        const float4 grade = rows[k * kSplatOverrideRow + 1];
        const float4 maps = rows[k * kSplatOverrideRow + 2];
        const float4 lay = rows[k * kSplatOverrideRow + 3];
        o.metallic = head.y;
        o.roughness = head.z;
        o.transmission = head.w;
        o.tint = grade.xyz;
        o.replace = grade.w > 0.5;
        o.albedoMap = asuint(maps.x);
        o.roughnessMap = asuint(maps.y);
        o.normalMap = asuint(maps.z);
        o.metresPerTile = maps.w > 0.0 ? maps.w : 1.0;
        o.rotation = lay.x;
        o.sharpness = lay.y > 0.0 ? lay.y : 4.0;
        o.normalStrength = lay.z;
        o.subsurface = saturate(lay.w);
        o.found = true;
        return o;
    }
    return o;
}

/// The colour the row leaves a gaussian of colour `mine`. A row with an
/// albedo map leaves the colour to splatOverrideMaps.
public float3 splatOverrideColour(float3 mine, SplatOverride said) {
    if (said.albedoMap != kSplatOverrideNoMap) {
        return mine;
    }
    return said.replace ? said.tint : mine * said.tint;
}

/// What the row says, over what the gaussian carries.
public float splatOverrideOf(float mine, float said) {
    return said < 0.0 ? mine : said;
}

/// Whether the row lays any map on.
public bool splatOverrideHasMaps(SplatOverride said) {
    return said.albedoMap != kSplatOverrideNoMap || said.roughnessMap != kSplatOverrideNoMap ||
           said.normalMap != kSplatOverrideNoMap;
}

struct OverrideMap {
    uint first;
    uint width;
    uint height;
    uint levels;
};

OverrideMap overrideMapAt(StructuredBuffer<float4> rows, uint count, uint map) {
    const float4 h = rows[count * kSplatOverrideRow + map];
    OverrideMap m;
    m.first = asuint(h.x);
    m.width = max(asuint(h.y), 1u);
    m.height = max(asuint(h.z), 1u);
    m.levels = max(asuint(h.w), 1u);
    return m;
}

/// Level `level`'s first texel and size.
void overrideLevel(OverrideMap m, uint level, out uint first, out uint w, out uint h) {
    first = m.first;
    w = m.width;
    h = m.height;
    for (uint l = 0; l < level; ++l) {
        first += w * h;
        w = max(w >> 1, 1u);
        h = max(h >> 1, 1u);
    }
}

uint overrideWrap(int x, int size) {
    return uint(((x % size) + size) % size);
}

/// One level, bilinear, repeating both ways.
float4 overrideBilinear(StructuredBuffer<float4> rows, uint first, uint w, uint h, float2 uv) {
    const float2 at = uv * float2(float(w), float(h)) - 0.5;
    const float2 cell = floor(at);
    const float2 f = at - cell;
    const int x0 = int(cell.x);
    const int y0 = int(cell.y);
    const uint xa = overrideWrap(x0, int(w));
    const uint xb = overrideWrap(x0 + 1, int(w));
    const uint ya = overrideWrap(y0, int(h));
    const uint yb = overrideWrap(y0 + 1, int(h));
    const float4 a = rows[first + ya * w + xa];
    const float4 b = rows[first + ya * w + xb];
    const float4 c = rows[first + yb * w + xa];
    const float4 d = rows[first + yb * w + xb];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

/// Map `map` at `uv` (in tiles), at the level whose texel is `footprint`
/// tiles wide: the two levels about it, mixed.
float4 overrideSample(StructuredBuffer<float4> rows, uint count, uint map, float2 uv, float footprint) {
    const OverrideMap m = overrideMapAt(rows, count, map);
    // Wrapped into one tile first: a floor far from the origin keeps the
    // float's precision for its texels.
    uv = uv - floor(uv);
    const float lod = clamp(log2(max(footprint * float(max(m.width, m.height)), 1.0e-6)), 0.0,
                            float(m.levels - 1));
    const uint l0 = uint(floor(lod));
    const uint l1 = min(l0 + 1, m.levels - 1);
    uint f0, w0, h0;
    overrideLevel(m, l0, f0, w0, h0);
    const float4 a = overrideBilinear(rows, f0, w0, h0, uv);
    if (l1 == l0) {
        return a;
    }
    uint f1, w1, h1;
    overrideLevel(m, l1, f1, w1, h1);
    return lerp(a, overrideBilinear(rows, f1, w1, h1, uv), lod - float(l0));
}

float2 overrideTurn(float2 p, float c, float s) {
    return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}

/// THE MAPS OF ROW `said`, laid on a gaussian at `position` (world) whose
/// shading normal is `normal` (world) and whose largest sigma in the world is
/// `sigma`: the albedo, roughness and normal it leaves. Only what the row has
/// a map for changes.
public void splatOverrideMaps(StructuredBuffer<float4> rows, uint count, SplatOverride said, float3 position,
                              float sigma, inout float3 albedo, inout float roughness, inout float3 normal) {
    if (!splatOverrideHasMaps(said)) {
        return;
    }
    const float3 n = normalize(normal);
    float3 weight = pow(abs(n), float3(said.sharpness));
    weight /= max(weight.x + weight.y + weight.z, 1.0e-6);
    const float3 side = float3(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0, n.z < 0.0 ? -1.0 : 1.0);
    const float3 p = position / said.metresPerTile;
    const float footprint = sigma / said.metresPerTile;   // in tiles
    const float c = cos(said.rotation);
    const float s = sin(said.rotation);
    float3 colour = float3(0.0);
    float rough = 0.0;
    float3 bent = float3(0.0);
    [unroll] for (uint a = 0; a < 3; ++a) {
        const float w = weight[a];
        if (!(w > 1.0e-3)) {
            continue;
        }
        // Each plane read with the axis it is the normal of: x on (z, y),
        // y on (x, z), z on (x, y), as a whiteout blend takes them, the
        // first coordinate mirrored on the side facing down the axis.
        float2 planar = a == 0 ? p.zy : (a == 1 ? p.xz : p.xy);
        planar.x *= side[a];
        const float2 uv = overrideTurn(planar, c, s);
        if (said.albedoMap != kSplatOverrideNoMap) {
            colour += w * overrideSample(rows, count, said.albedoMap, uv, footprint).rgb;
        }
        if (said.roughnessMap != kSplatOverrideNoMap) {
            rough += w * overrideSample(rows, count, said.roughnessMap, uv, footprint).g;
        }
        if (said.normalMap != kSplatOverrideNoMap) {
            float3 t = overrideSample(rows, count, said.normalMap, uv, footprint).xyz * 2.0 - 1.0;
            t.xy *= said.normalStrength;
            // The image was turned by `rotation` and mirrored on this side,
            // so its slopes are turned back and mirrored back.
            t.xy = overrideTurn(t.xy, c, -s);
            t.x *= side[a];
            // Whiteout: the tangent slopes added to the surface's own in that
            // plane, the plane's normal component kept on the surface's side.
            if (a == 0) {
                const float3 b = float3(t.xy + n.zy, abs(t.z) * n.x);
                bent += w * b.zyx;
            } else if (a == 1) {
                const float3 b = float3(t.xy + n.xz, abs(t.z) * n.y);
                bent += w * b.xzy;
            } else {
                const float3 b = float3(t.xy + n.xy, abs(t.z) * n.z);
                bent += w * b;
            }
        }
    }
    if (said.albedoMap != kSplatOverrideNoMap) {
        const float3 laid = colour * said.tint;
        albedo = said.replace ? laid : albedo * laid;
    }
    if (said.roughnessMap != kSplatOverrideNoMap) {
        roughness = saturate(rough * (said.roughness >= 0.0 ? said.roughness : 1.0));
    }
    if (said.normalMap != kSplatOverrideNoMap && dot(bent, bent) > 1.0e-12) {
        normal = normalize(bent);
    }
}
