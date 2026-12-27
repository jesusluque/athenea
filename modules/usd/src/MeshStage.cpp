// Copyright (c) 2026 jesus luque.
#include "athenea/usd/MeshStage.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <optional>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/base/gf/interval.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/connectableAPI.h>
#include <pxr/usd/usdSkel/animMapper.h>
#include <pxr/usd/usdSkel/bakeSkinning.h>
#include <pxr/usd/usdSkel/binding.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/utils.h>

#include "athenea/core/Log.h"
#include "athenea/geom/Mesh.h"
#include "athenea/usd/PrimData.h"

PXR_NAMESPACE_USING_DIRECTIVE

namespace athenea::usd {
namespace {

/// One input of a shader, followed as far as it goes: a value, or the file a
/// texture reads.
struct Resolved {
    bool         hasValue = false;
    VtValue      value;
    StageTexture texture;
    /// Connected to something computed -- a mix, a noise, a hexagonal
    /// tiling -- which a constant or a map cannot hold: `node` says what.
    bool         computed = false;
    /// A map read through a placement the conversion's sampler does not
    /// apply: a tiledimage tiled or offset.
    bool         inexact = false;
    std::string  node;
};

[[nodiscard]] bool isImageNode(const TfToken& id) {
    const std::string& name = id.GetString();
    return name.rfind("ND_image_", 0) == 0 || name.rfind("ND_tiledimage_", 0) == 0 ||
           name == "UsdUVTexture";
}

[[nodiscard]] bool isNormalMapNode(const TfToken& id) {
    return id.GetString().rfind("ND_normalmap", 0) == 0;
}

/// The file a texture node reads, with what its colour space says.
[[nodiscard]] StageTexture fileOf(const UsdShadeShader& shader) {
    StageTexture texture;
    const UsdShadeInput file = shader.GetInput(TfToken("file"));
    if (!file) {
        return texture;
    }
    SdfAssetPath asset;
    if (!file.Get(&asset)) {
        return texture;
    }
    // Resolved where the resolver could, authored otherwise: the same rule
    // Light.cpp and Volume.cpp follow for every asset this engine opens.
    texture.file = !asset.GetResolvedPath().empty() ? asset.GetResolvedPath() : asset.GetAssetPath();
    const std::string space = file.GetAttr().GetColorSpace().GetString();
    texture.srgb = space.find("srgb") != std::string::npos || space.find("sRGB") != std::string::npos;
    if (space.empty()) {
        // UsdUVTexture says it another way.
        TfToken source;
        if (const UsdShadeInput hint = shader.GetInput(TfToken("sourceColorSpace"))) {
            hint.Get(&source);
            texture.srgb = source == TfToken("sRGB");
        }
    }
    // How a texel is read: UsdUVTexture's own scale and bias, which a height
    // map needs -- written 0..1, it stands for whatever they say.
    for (const auto& [name, into] : {std::pair{"scale", &texture.scale}, std::pair{"bias", &texture.bias}}) {
        GfVec4f value;
        if (const UsdShadeInput held = shader.GetInput(TfToken(name)); held && held.Get(&value)) {
            *into = {value[0], value[1], value[2], value[3]};
        }
    }
    // WHICH COORDINATES. `inputs:st` leads back to a primvar reader, whose
    // `varname` is the primvar. The sparrow's feather cards read their colour
    // off one atlas by `st` and their shape and normal off another by
    // `UVMap_001`, and read all by the first, the cards were cut to the
    // wrong texels.
    if (const UsdShadeInput st = shader.GetInput(TfToken("st"))) {
        for (const UsdAttribute& attribute : st.GetValueProducingAttributes()) {
            if (UsdShadeUtils::GetType(attribute.GetName()) != UsdShadeAttributeType::Output) {
                continue;
            }
            const UsdShadeShader reader(attribute.GetPrim());
            if (!reader) {
                continue;
            }
            if (const UsdShadeInput varname = reader.GetInput(TfToken("varname"))) {
                std::string name;
                TfToken token;
                if (varname.Get(&name)) {
                    texture.uvSet = name;
                } else if (varname.Get(&token)) {
                    texture.uvSet = token.GetString();
                }
            }
            break;
        }
    }
    // MaterialX says it with `inputs:texcoord`, back to a geometric property
    // reader whose `geomprop` is the primvar.
    if (const UsdShadeInput texcoord = shader.GetInput(TfToken("texcoord")); texcoord && texture.uvSet.empty()) {
        for (const UsdAttribute& attribute : texcoord.GetValueProducingAttributes()) {
            if (UsdShadeUtils::GetType(attribute.GetName()) != UsdShadeAttributeType::Output) {
                continue;
            }
            const UsdShadeShader reader(attribute.GetPrim());
            if (!reader) {
                continue;
            }
            if (const UsdShadeInput geomprop = reader.GetInput(TfToken("geomprop"))) {
                std::string name;
                TfToken token;
                if (geomprop.Get(&name)) {
                    texture.uvSet = name;
                } else if (geomprop.Get(&token)) {
                    texture.uvSet = token.GetString();
                }
            }
            break;
        }
    }
    return texture;
}

/// Follows `input` through node graphs, interface inputs and a normal map to
/// whatever finally produces it. Depth-limited: a graph may be a cycle, and
/// a converter chain may be long, and neither is worth following forever --
/// this reads what a splat can carry, not what a shading point would.
[[nodiscard]] Resolved resolve(const UsdShadeInput& input, int depth = 0) {
    Resolved out;
    if (!input || depth > 8) {
        return out;
    }
    const UsdShadeAttributeVector producing = input.GetValueProducingAttributes();
    for (const UsdAttribute& attribute : producing) {
        if (UsdShadeUtils::GetType(attribute.GetName()) == UsdShadeAttributeType::Output) {
            const UsdShadeShader shader(attribute.GetPrim());
            if (!shader) {
                continue;
            }
            TfToken id;
            shader.GetShaderId(&id);
            if (isImageNode(id)) {
                out.texture = fileOf(shader);
                // A TILED MAP IS A PLACEMENT AS WELL AS A FILE, and the
                // conversion samples the file at the mesh's own coordinates.
                if (id.GetString().rfind("ND_tiledimage_", 0) == 0) {
                    GfVec2f tiling(1.0F, 1.0F);
                    GfVec2f offset(0.0F, 0.0F);
                    if (const UsdShadeInput in = shader.GetInput(TfToken("uvtiling"))) {
                        in.Get(&tiling);
                    }
                    if (const UsdShadeInput in = shader.GetInput(TfToken("uvoffset"))) {
                        in.Get(&offset);
                    }
                    if (tiling != GfVec2f(1.0F, 1.0F) || offset != GfVec2f(0.0F, 0.0F)) {
                        out.inexact = true;
                        out.node = id.GetString();
                    }
                }
                // `outputs:a` is not `outputs:rgb`. A cut-out mask is read off
                // one channel of a map that holds something else, and which
                // channel is part of the connection, not of the file.
                const std::string output = attribute.GetBaseName().GetString();
                if (output.size() == 1 && output.find_first_of("rgba") == 0) {
                    out.texture.channel = output[0];
                }
                return out;
            }
            if (isNormalMapNode(id)) {
                // A normal map node stands between the file and the surface.
                // What we want is the file; what the node does to it -- the
                // tangent frame -- the conversion does for itself.
                return resolve(shader.GetInput(TfToken("in")), depth + 1);
            }
            // Something computed: a mix, a multiply, a noise. There is no
            // answer here without shading the point, so the caller's default
            // stands here, the material says so in the log, and a TX bake
            // reads the field back from the material itself
            // (StageMaterial::sampled).
            out.computed = true;
            out.node = id.GetString();
            continue;
        }
        const UsdShadeInput held(attribute);
        if (held && held.Get(&out.value)) {
            out.hasValue = !out.value.IsEmpty();
            if (out.hasValue) {
                return out;
            }
        }
    }
    // Unconnected, with its own value.
    if (!out.hasValue && input.Get(&out.value)) {
        out.hasValue = !out.value.IsEmpty();
    }
    return out;
}

void takeFloat(const Resolved& resolved, float& into) {
    if (!resolved.hasValue) {
        return;
    }
    if (resolved.value.IsHolding<float>()) {
        into = resolved.value.UncheckedGet<float>();
    } else if (resolved.value.IsHolding<double>()) {
        into = static_cast<float>(resolved.value.UncheckedGet<double>());
    }
}

/// A coverage: a float, or a colour (standard_surface's `opacity` is
/// color3), whose mean is what it covers of a grey.
void takeCoverage(const Resolved& resolved, float& into) {
    if (!resolved.hasValue) {
        return;
    }
    if (resolved.value.IsHolding<GfVec3f>()) {
        const GfVec3f& v = resolved.value.UncheckedGet<GfVec3f>();
        into = (v[0] + v[1] + v[2]) / 3.0F;
    } else if (resolved.value.IsHolding<GfVec3d>()) {
        const GfVec3d& v = resolved.value.UncheckedGet<GfVec3d>();
        into = static_cast<float>((v[0] + v[1] + v[2]) / 3.0);
    } else {
        takeFloat(resolved, into);
    }
    into = std::clamp(into, 0.0F, 1.0F);
}

/// An integer input (glTF's `alpha_mode`, UsdPreviewSurface's `opacityMode`
/// as MaterialX carries it), or a token that names one.
[[nodiscard]] int takeInt(const Resolved& resolved, int fallback) {
    if (!resolved.hasValue) {
        return fallback;
    }
    if (resolved.value.IsHolding<int>()) {
        return resolved.value.UncheckedGet<int>();
    }
    if (resolved.value.IsHolding<TfToken>()) {
        const TfToken& token = resolved.value.UncheckedGet<TfToken>();
        return token == TfToken("presence") ? 1 : token == TfToken("transparent") ? 0 : fallback;
    }
    return fallback;
}

void takeColour(const Resolved& resolved, std::array<float, 3>& into) {
    if (!resolved.hasValue) {
        return;
    }
    if (resolved.value.IsHolding<GfVec3f>()) {
        const GfVec3f& v = resolved.value.UncheckedGet<GfVec3f>();
        into = {v[0], v[1], v[2]};
    } else if (resolved.value.IsHolding<GfVec3d>()) {
        const GfVec3d& v = resolved.value.UncheckedGet<GfVec3d>();
        into = {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
    }
}

/// What a material says, as far as a gaussian can carry it.
///
/// A warning said once a material and topic, whichever of its meshes reads
/// it first: a ball of two meshes wearing one material said each thing once.
template <typename... Args>
void warnOnce(const std::string& material, const std::string& topic, std::format_string<Args...> format,
              Args&&... args) {
    static std::mutex said;
    static std::set<std::string> already;
    {
        const std::lock_guard<std::mutex> lock(said);
        if (!already.insert(material + "\n" + topic).second) {
            return;
        }
    }
    athenea::log::warn(format, std::forward<Args>(args)...);
}

/// Two vocabularies are read: MaterialX's `standard_surface`, which is what
/// every asset built from a .mtlx arrives as, and `UsdPreviewSurface`, which is
/// what a file written for the viewport uses. They name the same things
/// differently and nothing else in this engine has had to ask them directly --
/// every other route goes through Hydra, which hands over a network.
[[nodiscard]] StageMaterial materialOf(const UsdPrim& prim) {
    StageMaterial out;
    const UsdShadeMaterialBindingAPI binding(prim);
    const UsdShadeMaterial material = binding.ComputeBoundMaterial();
    if (!material) {
        // NO MATERIAL: the mesh is what the renderer draws it as -- its
        // displayColor where it has one colour, else Hydra's grey (PrimData's
        // displayColor). White, as this once returned, made a converted
        // floor of displayColor 0.4 reflect as 1 in a TX bake traced over the
        // gaussians, against 0.4 in the path tracer's bake of the mesh. A
        // colour a vertex is not averaged here; the grey stands.
        out.baseColour = {0.18F, 0.18F, 0.18F};
        const UsdGeomPrimvar display = UsdGeomPrimvarsAPI(prim).GetPrimvar(UsdGeomTokens->primvarsDisplayColor);
        VtVec3fArray colours;
        if (display && display.ComputeFlattened(&colours) && colours.size() == 1) {
            out.baseColour = {colours[0][0], colours[0][1], colours[0][2]};
        }
        return out;
    }
    out.path = material.GetPath().GetString();
    UsdShadeShader surface = material.ComputeSurfaceSource({TfToken("mtlx")});
    if (!surface) {
        surface = material.ComputeSurfaceSource();
    }
    if (!surface) {
        return out;
    }
    TfToken id;
    surface.GetShaderId(&id);
    // WHICH SURFACE, AND THEREFORE WHAT ITS INPUTS ARE CALLED.
    //
    // Three vocabularies reach this, and they agree on almost no name.
    // MaterialX's `standard_surface` is what an asset built from a .mtlx
    // carries; **OpenPBR** is what Blender 5 writes when it is asked for a
    // MaterialX network, and it calls the same things `base_metalness` and
    // `transmission_weight`; `UsdPreviewSurface` is what everything else
    // writes. Read with the wrong set the inputs simply are not there and
    // every material comes back at its defaults, in silence -- which is how
    // a concept car whose glass is `transmission = 1` arrived opaque.
    const bool preview = id == TfToken("UsdPreviewSurface");
    const bool openPbr = id == TfToken("ND_open_pbr_surface_surfaceshader") ||
                         id == TfToken("open_pbr_surface");
    // And glTF's, which MaterialX carries as `gltf_pbr`: `metallic`,
    // `roughness`, `ior`. Read as standard_surface's they were not there,
    // and a glTF metal arrived a dielectric of roughness 0.5.
    const bool gltf = id == TfToken("ND_gltf_pbr_surfaceshader") || id == TfToken("gltf_pbr");

    // WHAT AN INPUT NOBODY AUTHORED IS WORTH: each surface's own default,
    // which is what the mesh is rendered with. One set for all of them
    // (white, a dielectric, roughness 0.5) made a standard_surface left at
    // its defaults a matte white where the mesh is a 0.8 grey of roughness
    // 0.2, and a glTF material -- metal and fully rough by default -- the
    // opposite of what it is.
    const float colourDefault = preview ? 0.18F : gltf ? 1.0F : 0.8F;
    out.baseColour = {colourDefault, colourDefault, colourDefault};
    out.metallic = gltf ? 1.0F : 0.0F;
    out.roughness = preview ? 0.5F : gltf ? 1.0F : openPbr ? 0.3F : 0.2F;

    // Every input read, by name, for what the end of this decides the device
    // reads back (StageMaterial::sampled).
    std::map<std::string, Resolved> seen;
    const auto read = [&surface, &seen](const char* name) {
        Resolved r = resolve(surface.GetInput(TfToken(name)));
        seen[name] = r;
        return r;
    };
    const Resolved colour = read(preview ? "diffuseColor" : "base_color");
    takeColour(colour, out.baseColour);
    out.albedo = colour.texture;
    if (!out.albedo.empty()) {
        // Connected, the map is the colour and the constant is one, as for
        // metallic and roughness below.
        out.baseColour = {1.0F, 1.0F, 1.0F};
    }
    if (!preview && !gltf) {
        // The base layer's weight (`base`, OpenPBR's `base_weight`) scales
        // the colour it reflects, diffuse and metal alike.
        float weight = 1.0F;
        takeFloat(read(openPbr ? "base_weight" : "base"), weight);
        for (float& c : out.baseColour) {
            c *= weight;
        }
        out.baseWeight = weight;
    }

    // A MAP IS THE VALUE, NOT A FACTOR ON THE DEFAULT. The conversion
    // multiplies a material's constant into its map, which is glTF's
    // convention where the constant defaults to one. USD's is that a
    // connection replaces the value: an input connected to a texture has no
    // constant to speak of, and reading none left `roughness` at this
    // struct's own default of 0.5 -- so the sparrow's roughness map, which
    // runs to 1, was halved everywhere, and its head shone like a marble.
    // A metallic map with the default of 0 in front of it would have been
    // erased outright. Connected, the constant is one.
    const Resolved metallic = read(preview || gltf ? "metallic" : (openPbr ? "base_metalness" : "metalness"));
    takeFloat(metallic, out.metallic);
    out.metallicMap = metallic.texture;
    if (!out.metallicMap.empty()) {
        out.metallic = 1.0F;
    }

    const Resolved roughness = read(preview || gltf ? "roughness" : "specular_roughness");
    takeFloat(roughness, out.roughness);
    out.roughnessMap = roughness.texture;
    if (!out.roughnessMap.empty()) {
        out.roughness = 1.0F;
    }

    out.normal = read(openPbr ? "geometry_normal" : "normal").texture;

    if (preview) {
        const Resolved resolved = read("opacity");
        float opacity = 1.0F;
        takeCoverage(resolved, opacity);
        float threshold = 0.0F;
        takeFloat(read("opacityThreshold"), threshold);
        // A THRESHOLD MAKES IT A CUT-OUT, in either mode: where the opacity
        // reads at least the threshold the surface is whole, and below it is
        // not there. A map keeps the threshold for the conversion to cut by;
        // a constant is decided here.
        if (threshold > 0.0F) {
            out.opacityMap = resolved.texture;
            if (!out.opacityMap.empty()) {
                out.opacityThreshold = threshold;
            } else {
                out.opacity = opacity >= threshold ? 1.0F : 0.0F;
            }
        } else if (takeInt(read("opacityMode"), 0) == 1) {
            // `presence`: the older reading, where the whole response scales
            // and the surface is there by lot -- coverage, as MaterialX's.
            out.opacity = opacity;
            out.opacityMap = resolved.texture;
        } else {
            // `transparent`, the default. UsdPreviewSurface has no
            // transmission. What it has is an opacity, and a surface you can
            // see through is one whose opacity is less than one -- so that is
            // read as transmission, which is the only place a gaussian can
            // put it.
            out.transmission = std::clamp(1.0F - opacity, 0.0F, 1.0F);
            // And it is a COVERAGE, which bends nothing: the mesh blends the
            // surface over what stands behind it. A thin wall is that --
            // `(1 - T) surface + T behind`, untinted -- where a solid glass
            // would refract it, which a converted cloud does now that it
            // carries an index.
            out.thinWalled = out.transmission > 0.0F;
            // A MAP ON THE OPACITY IS COVERAGE, NOT A TRANSMISSION. Where it
            // reads low the surface is not there. Carrying it as transmission
            // would make a feather a pane of glass shaped like a rectangle,
            // which is what the wings were.
            out.opacityMap = resolved.texture;
        }
        takeFloat(read("ior"), out.ior);
    } else {
        takeFloat(read(gltf ? "ior" : openPbr ? "specular_ior" : "specular_IOR"), out.ior);
        out.schlickMetal = openPbr || gltf;
        if (!gltf) {
            // SUBSURFACE: what the transfer's diffusion solve needs; a
            // connected colour keeps the default and the base colour's mean
            // stands in for it where the solve runs.
            takeFloat(read(openPbr ? "subsurface_weight" : "subsurface"), out.subsurfaceWeight);
            takeColour(read("subsurface_color"), out.subsurfaceColour);
            float scale = 1.0F;
            if (openPbr) {
                float radius = 1.0F;
                takeFloat(read("subsurface_radius"), radius);
                takeColour(read("subsurface_radius_scale"), out.subsurfaceRadius);
                for (float& r : out.subsurfaceRadius) r *= radius;
            } else {
                takeColour(read("subsurface_radius"), out.subsurfaceRadius);
                takeFloat(read("subsurface_scale"), scale);
                for (float& r : out.subsurfaceRadius) r *= scale;
            }
        }
        if (openPbr) {
            const Resolved thin = read("geometry_thin_walled");
            if (thin.hasValue && thin.value.IsHolding<bool>()) {
                out.thinWalled = thin.value.UncheckedGet<bool>();
            } else if (thin.hasValue && thin.value.IsHolding<int>()) {
                out.thinWalled = thin.value.UncheckedGet<int>() != 0;
            }
        }
        takeFloat(read(openPbr ? "transmission_weight" : "transmission"), out.transmission);
        if (!gltf) {
            // glTF's transmission takes the base colour as its tint and has
            // no input of its own for it.
            takeColour(read("transmission_color"), out.transmissionColour);
            out.ownTransmissionColour = true;
        }
        // THE SAME COVERAGE, IN MATERIALX. `opacity` (`geometry_opacity` in
        // OpenPBR, `alpha` in glTF) is coverage there too -- where it reads
        // low the surface is not there -- and it is not transmission, which
        // has an input of its own. So a glass feather keeps its shape: the
        // transmission makes it glass and the map still cuts the card. A
        // constant under one is the surface drawn by that lot, which is what
        // the mesh does with it (`MaterialCompiler`'s cut-out), so it is
        // carried as the coverage it is. An image node gives its first
        // channel, not an alpha, so that is the channel read.
        const Resolved coverage = read(gltf ? "alpha" : openPbr ? "geometry_opacity" : "opacity");
        float opacity = 1.0F;
        takeCoverage(coverage, opacity);
        StageTexture cut = coverage.texture;
        if (!cut.empty() && cut.channel == 0) {
            cut.channel = 'r';
        }
        // glTF says what its alpha is: OPAQUE (0, the default) ignores it,
        // MASK (1) cuts at `alpha_cutoff`, BLEND (2) is coverage.
        const int alphaMode = gltf ? takeInt(read("alpha_mode"), 0) : 2;
        if (alphaMode == 0) {
            // Opaque: neither the constant nor the map is the surface's.
        } else if (alphaMode == 1) {
            float cutoff = 0.5F;
            takeFloat(read("alpha_cutoff"), cutoff);
            if (!cut.empty()) {
                out.opacityMap = cut;
                out.opacityThreshold = std::max(cutoff, 1e-6F);
            } else {
                out.opacity = opacity >= cutoff ? 1.0F : 0.0F;
            }
        } else {
            out.opacity = opacity;
            out.opacityMap = cut;
        }
    }

    // THE LIGHT IT GIVES OFF. A colour and a weight, which the four
    // vocabularies name four ways and give four defaults: standard_surface
    // and OpenPBR weigh a white colour by nothing (`emission`,
    // `emission_luminance`, both 0), glTF a black colour by one
    // (`emissive`, `emissive_strength`), and UsdPreviewSurface has the
    // colour alone (`emissiveColor`, black). OpenPBR's luminance is in nits
    // and its graph multiplies it into the colour as it stands -- which is
    // the radiance the mesh is rendered with here, so it is carried as that.
    // A map on either is the value: connected, the colour is one (or the
    // weight is), and what is left multiplies the map.
    {
        const char* colourName = preview ? "emissiveColor" : gltf ? "emissive" : "emission_color";
        const char* weightName = preview ? nullptr
                                 : gltf  ? "emissive_strength"
                                 : openPbr ? "emission_luminance"
                                           : "emission";
        std::array<float, 3> colour = preview || gltf ? std::array<float, 3>{0.0F, 0.0F, 0.0F}
                                                      : std::array<float, 3>{1.0F, 1.0F, 1.0F};
        float weight = preview ? 1.0F : gltf ? 1.0F : 0.0F;
        const Resolved colourIn = read(colourName);
        takeColour(colourIn, colour);
        Resolved weightIn;
        if (weightName != nullptr) {
            weightIn = read(weightName);
            takeFloat(weightIn, weight);
        }
        if (!colourIn.texture.empty()) {
            out.emissionMap = colourIn.texture;
            colour = {1.0F, 1.0F, 1.0F};
            if (!weightIn.texture.empty()) {
                athenea::log::info("mesh2splat: '{}' maps both the emission's colour and its weight; the "
                                   "weight's map is not read", out.path);
            }
        } else if (!weightIn.texture.empty()) {
            // A grey map on the weight: one channel, the first unless the
            // connection says which.
            out.emissionMap = weightIn.texture;
            if (out.emissionMap.channel == 0) {
                out.emissionMap.channel = 'r';
            }
            weight = 1.0F;
        }
        out.emission = {colour[0] * weight, colour[1] * weight, colour[2] * weight};
        if (out.emissionMap.empty() || !out.emits()) {
            out.emissionMap = {};   // a map on nothing gives off nothing
        }
    }

    // WHAT IT LAYERS OVER ITS BASE: the dielectric reflection's weight and
    // tint, a clear coat, a sheen (proposal 026). A map on one of them is
    // kept beside the constant (`layerMaps`, task TX) and sampled per
    // gaussian by the conversion; past three a material has, the constant
    // stands and the log says which.
    {
        using Target = StageMaterial::LayerTarget;
        const auto mapped = [&](const Resolved& in, Target target, const char* name, bool grey) {
            if (in.texture.empty() || target == Target{0}) {
                return;
            }
            if (out.layerMaps.size() >= 3) {
                athenea::log::info("mesh2splat: '{}' maps '{}' past the three layer maps a conversion samples; a "
                                   "gaussian carries its constant", out.path, name);
                return;
            }
            StageMaterial::LayerMap map{target, in.texture};
            if (grey && map.texture.channel == 0) {
                map.texture.channel = 'r';   // a grey map read on its first channel
            }
            out.layerMaps.push_back(map);
        };
        Target scalarTarget = Target::SpecularWeight;
        Target colourTarget = Target::SpecularColour;
        const auto constant = [&](const char* name, float& into) {
            const Resolved in = read(name);
            takeFloat(in, into);
            mapped(in, scalarTarget, name, true);
        };
        const auto colourOf = [&](const char* name, std::array<float, 3>& into) {
            const Resolved in = read(name);
            takeColour(in, into);
            mapped(in, colourTarget, name, false);
        };
        if (preview) {
            // UsdPreviewSurface's coat is a Schlick of the surface's own
            // index (`coat_F0` is `R_sq`), and its default roughness 0.01.
            out.coatRoughness = 0.01F;
            scalarTarget = Target::CoatWeight;
            constant("clearcoat", out.coatWeight);
            scalarTarget = Target::CoatRoughness;
            constant("clearcoatRoughness", out.coatRoughness);
            out.coatIor = out.ior;
            // THE SPECULAR WORKFLOW: `specularColor` is the reflectivity head
            // on, and the metalness is not read. Carried as an index whose
            // reflectivity is the colour's brightest channel, tinted by the
            // colour over it -- the head-on reflection exactly, a white edge.
            if (takeInt(read("useSpecularWorkflow"), 0) == 1) {
                std::array<float, 3> f0{0.0F, 0.0F, 0.0F};
                colourTarget = Target{0};   // an index, not a tint: its map is not sampled
                colourOf("specularColor", f0);
                const float top = std::max({f0[0], f0[1], f0[2]});
                out.metallic = 0.0F;
                out.metallicMap = {};
                if (top > 0.0F) {
                    const float s = std::sqrt(std::clamp(top, 0.0F, 0.99F));
                    out.ior = (1.0F + s) / (1.0F - s);
                    out.specularColour = {f0[0] / top, f0[1] / top, f0[2] / top};
                } else {
                    out.specularWeight = 0.0F;
                }
            }
        } else {
            scalarTarget = Target::SpecularWeight;
            constant(openPbr ? "specular_weight" : gltf ? "specular" : "specular", out.specularWeight);
            colourTarget = Target::SpecularColour;
            colourOf("specular_color", out.specularColour);
            if (gltf) {
                scalarTarget = Target::CoatWeight;
                constant("clearcoat", out.coatWeight);
                out.coatRoughness = 0.0F;
                scalarTarget = Target::CoatRoughness;
                constant("clearcoat_roughness", out.coatRoughness);
            } else {
                // OpenPBR's coat sits at 1.6 and standard_surface's at 1.5,
                // the roughness of either at 0 and 0.1.
                out.coatIor = openPbr ? 1.6F : 1.5F;
                out.coatRoughness = openPbr ? 0.0F : 0.1F;
                scalarTarget = Target::CoatWeight;
                constant(openPbr ? "coat_weight" : "coat", out.coatWeight);
                scalarTarget = Target::CoatRoughness;
                constant("coat_roughness", out.coatRoughness);
                scalarTarget = Target{0};   // an index and a switch: their maps are not sampled
                constant(openPbr ? "coat_ior" : "coat_IOR", out.coatIor);
                if (openPbr) {
                    out.coatDarkening = 1.0F;
                    constant("coat_darkening", out.coatDarkening);
                }
            }
            // The sheen: a colour and a weight (glTF's has the colour alone).
            // OpenPBR calls it FUZZ (`fuzz_weight`, `fuzz_color`,
            // `fuzz_roughness`, 0.5 by default); read as `sheen_*` its inputs
            // were not there, and a test ball whose authored sheen the mesh
            // never had was given one.
            float sheenWeight = gltf ? 1.0F : 0.0F;
            std::array<float, 3> sheenColour = gltf ? std::array<float, 3>{0.0F, 0.0F, 0.0F}
                                                    : std::array<float, 3>{1.0F, 1.0F, 1.0F};
            if (openPbr) {
                out.sheenRoughness = 0.5F;
            }
            if (!gltf) {
                scalarTarget = Target::SheenWeight;
                constant(openPbr ? "fuzz_weight" : "sheen", sheenWeight);
            }
            colourTarget = Target::SheenColour;
            colourOf(openPbr ? "fuzz_color" : "sheen_color", sheenColour);
            scalarTarget = Target::SheenRoughness;
            constant(openPbr ? "fuzz_roughness" : "sheen_roughness", out.sheenRoughness);
            out.sheenWeight = std::clamp(sheenWeight, 0.0F, 1.0F);
            out.sheenColour = {sheenColour[0] * sheenWeight, sheenColour[1] * sheenWeight,
                               sheenColour[2] * sheenWeight};
        }
        // Inside what a gaussian keeps: weights and colours 0 to 1, an index
        // 1 to 3 (packing.slang's byte).
        const auto unit = [](float v) { return std::clamp(v, 0.0F, 1.0F); };
        out.specularWeight = unit(out.specularWeight);
        out.coatWeight = unit(out.coatWeight);
        out.coatRoughness = unit(out.coatRoughness);
        out.sheenRoughness = unit(out.sheenRoughness);
        for (int k = 0; k < 3; ++k) {
            out.specularColour[k] = unit(out.specularColour[k]);
            out.sheenColour[k] = unit(out.sheenColour[k]);
        }
        out.coatIor = std::clamp(out.coatIor, 1.0F, 2.98F);
        out.coatDarkening = unit(out.coatDarkening);
    }

    // WHAT THE DEVICE READS BACK (StageMaterial::sampled): every field whose
    // input a constant or a plain map cannot carry, decided here once a
    // material. A material of constants and plain maps samples nothing and
    // converts exactly as it did.
    {
        using M = StageMaterial;
        const bool standardSurface = id.GetString().rfind("ND_standard_surface", 0) == 0 ||
                                     id == TfToken("standard_surface");
        const bool known = preview || openPbr || gltf || standardSurface;
        const auto graph = [&](const char* name) {
            const auto it = seen.find(name);
            if (it == seen.end()) {
                seen[name] = resolve(surface.GetInput(TfToken(name)));
            }
            const Resolved& r = seen[name];
            return r.computed || r.inexact;
        };
        const auto connected = [&](const char* name) {
            graph(name);
            const Resolved& r = seen[name];
            return r.computed || r.inexact || !r.texture.empty();
        };
        if (!known) {
            // A VOCABULARY NOT READ HERE (Disney's principled, a studio's
            // own): its inputs are not where these readers look, and every
            // field would stand at its default. The device reads them back.
            out.sampled = M::kSampleBaseColour | M::kSampleRoughness | M::kSampleMetallic | M::kSampleEmission;
        } else {
            const bool tinted = !preview && !gltf;
            if (graph(preview ? "diffuseColor" : "base_color") ||
                (tinted && (graph(openPbr ? "base_weight" : "base") || graph("subsurface_color")))) {
                out.sampled |= M::kSampleBaseColour;
            }
            // THE COAT'S COLOUR tints the base under it (standard_surface's
            // `mix(1, coat_color, coat)` over the base, OpenPBR's coat
            // absorption): folded into the base colour by the device, which
            // sees it on the lobes it tints.
            if (tinted && out.coatWeight > 0.0F) {
                std::array<float, 3> coatColour{1.0F, 1.0F, 1.0F};
                takeColour(seen.count("coat_color") ? seen["coat_color"] : read("coat_color"), coatColour);
                const bool white = coatColour[0] == 1.0F && coatColour[1] == 1.0F && coatColour[2] == 1.0F;
                if (!white || connected("coat_color")) {
                    out.sampled |= M::kSampleBaseColour;
                    // AND ITS METAL A SCHLICK. The coat's colour multiplies
                    // the metal's whole reflection, grazing included, and the
                    // conversion folds it into the metal's two ends. A
                    // conductor's Fresnel goes white at grazing whatever its
                    // ends say, so folded into one the rim whitened: the
                    // brass ball's mean came back a fifth too blue. A
                    // Schlick's F0 and F90 are linear in the tint, so the
                    // fold is exact there (decisions.md, matx).
                    if (out.metallic > 0.0F || !out.metallicMap.empty()) {
                        out.schlickMetal = true;
                    }
                }
            }
            if (graph(preview || gltf ? "roughness" : "specular_roughness")) {
                out.sampled |= M::kSampleRoughness;
            }
            if (graph(preview ? "clearcoatRoughness" : gltf ? "clearcoat_roughness" : "coat_roughness")) {
                out.sampled |= M::kSampleCoatRoughness;
            }
            if (graph(preview || gltf ? "metallic" : openPbr ? "base_metalness" : "metalness")) {
                out.sampled |= M::kSampleMetallic;
            }
            if (graph(preview ? "emissiveColor" : gltf ? "emissive" : "emission_color") ||
                (!preview && graph(gltf ? "emissive_strength" : openPbr ? "emission_luminance" : "emission"))) {
                out.sampled |= M::kSampleEmission;
            }
            // THE SUBSURFACE'S MEDIUM, where a graph or a map gives its
            // colour or its radius (a marble's veins, a skin's scatter
            // map): the solve's mean free path and colour are then the
            // part's area-weighted mean of what the device reads back, not
            // the defaults read here. A metre where a bust's marble said
            // five centimetres lit it two and a half times too bright.
            // A WEIGHT A GRAPH OR A MAP COMPUTES read 0 here, and no solve
            // ran: the part's mean is read back too, and the solve runs on it.
            if (!preview && connected(openPbr ? "subsurface_weight" : "subsurface")) {
                out.subsurfaceWeight = 1.0F;
                out.sampled |= M::kSampleSubsurface | M::kSampleSubsurfaceWeight;
            }
            if (!preview && out.subsurfaceWeight > 0.0F &&
                (connected("subsurface_color") || connected("subsurface_radius") ||
                 connected(openPbr ? "subsurface_radius_scale" : "subsurface_scale"))) {
                out.sampled |= M::kSampleSubsurface;
            }
        }
        // A colour the material lets light through keeps what is read here:
        // the conversion tints it towards the transmission colour, which a
        // colour read back from the lobes has no room for.
        if (out.transmission > 0.0F && (out.sampled & M::kSampleBaseColour) != 0) {
            out.sampled &= ~uint32_t{M::kSampleBaseColour};
            warnOnce(out.path, "transmits", "mesh2splat: '{}' transmits; its base colour is read as a constant, "
                                            "not from the material on the device", out.path);
        }
        // SAID, NOT LEFT TO BE NOTICED: every input a graph computes, and
        // what becomes of it. Once a material and input, whatever meshes
        // wear it.
        if (!known) {
            warnOnce(out.path, id.GetString(),
                     "mesh2splat: '{}' is a {} these readers do not know: a TX bake (--transfer) reads its base "
                     "colour, roughness, metalness and emission back from the material on the device; without "
                     "one they stand at their defaults", out.path, id.GetString());
        }
        for (const auto& [name, r] : seen) {
            if (!r.computed && !r.inexact) {
                continue;
            }
            warnOnce(out.path, name,
                     "mesh2splat: '{}': '{}' is {} ({}); {}", out.path, name,
                     r.computed ? "computed by a graph" : "a map through a placement the conversion does not apply",
                     r.node,
                     out.sampled != 0 ? "a TX bake (--transfer) reads what it can of it back from the material "
                                        "on the device; otherwise the value read here stands"
                                      : "the value read here stands");
        }
    }

    // DISPLACEMENT: a height along the normal, which a gaussian can carry for
    // almost nothing -- it is where it stands -- and a mesh only by being cut
    // into triangles finer than the relief.
    const auto takeHeight = [&out](const Resolved& height, float scale) {
        StageTexture map = height.texture;
        if (!map.empty()) {
            if (map.channel == 0) {
                map.channel = 'r';   // an image node gives one value on its first channel
            }
            // The texel's own scale and bias, on the channel read, and the
            // node's scale over both.
            const size_t c = map.channel == 'g' ? 1 : map.channel == 'b' ? 2 : map.channel == 'a' ? 3 : 0;
            out.displacementScale = map.scale[c] * scale;
            out.displacementBias = map.bias[c] * scale;
            out.displacementMap = map;
        } else {
            float constant = 0.0F;
            takeFloat(height, constant);
            out.displacementBias = constant * scale;
        }
    };
    if (preview) {
        takeHeight(read("displacement"), 1.0F);
    } else if (const UsdShadeShader displacement = material.ComputeDisplacementSource({TfToken("mtlx")})) {
        TfToken kind;
        displacement.GetShaderId(&kind);
        if (kind == TfToken("ND_displacement_float")) {
            float scale = 1.0F;
            takeFloat(resolve(displacement.GetInput(TfToken("scale"))), scale);
            takeHeight(resolve(displacement.GetInput(TfToken("displacement"))), scale);
        } else {
            athenea::log::info("mesh2splat: '{}' displaces by a vector ({}), which is not read; only a height is",
                           out.path, kind.GetString());
        }
    }
    return out;
}

/// An affine map's three rows, in the order a kernel applies them: row `r`
/// holds the coefficients of the r-th coordinate of the result. USD stores a
/// matrix for row vectors (`v' = v M`), so a row here is a column there.
/// Where a prototype's mesh stands, once per instance of the PointInstancer
/// that holds it: empty for a mesh no instancer holds. The prototype root's
/// own transform is in the instance's (IncludeProtoXform), so the mesh is
/// taken relative to that root, then placed by each instance and the
/// instancer. The innermost instancer only: one nested inside another's
/// prototype is not expanded twice.
struct InstancedAt {
    bool                    instanced = false;   ///< under a prototype of some instancer
    std::vector<GfMatrix4d> toWorld;             ///< one a drawn instance
};

[[nodiscard]] InstancedAt instancesOf(const UsdPrim& prim, UsdGeomXformCache& transforms, UsdTimeCode at) {
    InstancedAt out;
    for (UsdPrim child = prim, up = prim.GetParent(); up; child = up, up = up.GetParent()) {
        const UsdGeomPointInstancer instancer(up);
        if (!instancer) {
            continue;
        }
        SdfPathVector prototypes;
        instancer.GetPrototypesRel().GetForwardedTargets(&prototypes);
        // Which prototype `prim` is under: the target at or above it.
        int which = -1;
        UsdPrim root;
        for (size_t k = 0; k < prototypes.size(); ++k) {
            if (prim.GetPath().HasPrefix(prototypes[k])) {
                which = static_cast<int>(k);
                root = prim.GetStage()->GetPrimAtPath(prototypes[k]);
                break;
            }
        }
        if (which < 0 || !root) {
            continue;   // under the instancer but no prototype of it
        }
        out.instanced = true;
        VtArray<GfMatrix4d> placed;
        if (!instancer.ComputeInstanceTransformsAtTime(&placed, at, at)) {
            return out;
        }
        VtIntArray indices;
        instancer.GetProtoIndicesAttr().Get(&indices, at);
        const GfMatrix4d relative =
            transforms.GetLocalToWorldTransform(prim) * transforms.GetLocalToWorldTransform(root).GetInverse();
        const GfMatrix4d parent = transforms.GetLocalToWorldTransform(up);
        for (size_t i = 0; i < placed.size() && i < indices.size(); ++i) {
            if (indices[i] == which) {
                out.toWorld.push_back(relative * placed[i] * parent);
            }
        }
        return out;
    }
    return out;
}

[[nodiscard]] std::array<float, 12> rowsOf(const GfMatrix4d& m) {
    std::array<float, 12> rows{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            rows[static_cast<size_t>(r) * 4 + static_cast<size_t>(c)] = static_cast<float>(m[c][r]);
        }
        rows[static_cast<size_t>(r) * 4 + 3] = static_cast<float>(m[3][r]);
    }
    return rows;
}

/// The map a normal takes: the inverse transpose of the linear part. In USD's
/// row-vector convention that is the inverse's own rows, which is why this is
/// three lines rather than a transpose and an inverse.
[[nodiscard]] std::array<float, 12> normalRowsOf(const GfMatrix4d& m) {
    const GfMatrix4d inverse = m.GetInverse();
    std::array<float, 12> rows{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            rows[static_cast<size_t>(r) * 4 + static_cast<size_t>(c)] = static_cast<float>(inverse[r][c]);
        }
    }
    return rows;
}

}   // namespace

struct MeshStage::Impl {
    UsdStageRefPtr        stage;
    std::string           source;
    std::optional<double> posedAt;   ///< the time the skinning was baked for
};

/// Puts a skinned stage in the pose it holds at `time`.
///
/// A conversion reads `UsdGeomMesh` directly, and a skinned mesh's `points`
/// attribute does not animate: the deformation is the skeleton's, and USD
/// resolves it through UsdSkel. `UsdSkelBakeSkinning` writes the posed points
/// as time samples on the meshes themselves, so the reads below need to know
/// nothing about skinning -- which is what keeps this away from Hydra and from
/// a second implementation of UsdSkel.
///
/// It is baked into the **session layer** and for one instant only, so the
/// file on disk is untouched and the cost is one pose and not a range. A stage
/// with no SkelRoot in it comes back unchanged.
Result<void> poseStage(const UsdStageRefPtr& stage, double time) {
    UsdEditContext edit(stage, stage->GetSessionLayer());
    if (!UsdSkelBakeSkinning(stage->Traverse(), GfInterval(time, time))) {
        return Error::make(ErrorCode::InvalidArgument, "cannot pose the stage's skinning at time {}",
                           time);
    }
    return ok();
}

Result<MeshStage> MeshStage::open(const std::filesystem::path& path) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': not a stage this can open", path.string());
    }
    MeshStage held;
    held.impl_ = std::make_unique<Impl>();
    held.impl_->stage = stage;
    held.impl_->source = path.string();
    return held;
}

MeshStage::MeshStage(MeshStage&&) noexcept = default;
MeshStage& MeshStage::operator=(MeshStage&&) noexcept = default;
MeshStage::~MeshStage() = default;

Result<std::vector<float>> MeshStage::skeletonTransforms(const std::string& skeleton,
                                                         const std::vector<double>& times) const {
    if (impl_ == nullptr) {
        return Error(ErrorCode::InvalidArgument, "no stage");
    }
    const UsdPrim prim = impl_->stage->GetPrimAtPath(SdfPath(skeleton));
    if (!prim || !prim.IsA<UsdSkelSkeleton>()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': not a Skeleton on this stage", skeleton);
    }
    UsdSkelCache cache;
    const UsdSkelSkeletonQuery query = cache.GetSkelQuery(UsdSkelSkeleton(prim));
    if (!query) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': its skeleton cannot be queried", skeleton);
    }
    VtTokenArray joints;
    UsdSkelSkeleton(prim).GetJointsAttr().Get(&joints);
    const size_t count = joints.size();
    if (count == 0) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': a skeleton with no joints", skeleton);
    }
    std::vector<float> out(times.size() * count * 16, 0.0F);
    for (size_t frame = 0; frame < times.size(); ++frame) {
        VtMatrix4fArray xforms;
        if (!query.ComputeSkinningTransforms(&xforms, UsdTimeCode(times[frame])) ||
            xforms.size() != count) {
            return Error::make(ErrorCode::InvalidArgument, "'{}': no joint transforms at time {}",
                               skeleton, times[frame]);
        }
        float* held = out.data() + frame * count * 16;
        // A copy, not a computation: USD laid the matrices out and they go
        // over as they are.
        std::memcpy(held, xforms.data(), count * 16 * sizeof(float));
    }
    return out;
}

Result<std::vector<std::string>> MeshStage::joints(const std::string& skeleton) const {
    if (impl_ == nullptr) {
        return Error(ErrorCode::InvalidArgument, "no stage");
    }
    const UsdPrim prim = impl_->stage->GetPrimAtPath(SdfPath(skeleton));
    if (!prim || !prim.IsA<UsdSkelSkeleton>()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': not a Skeleton on this stage", skeleton);
    }
    VtTokenArray held;
    UsdSkelSkeleton(prim).GetJointsAttr().Get(&held);
    std::vector<std::string> out;
    out.reserve(held.size());
    for (const TfToken& token : held) {
        out.push_back(token.GetString());
    }
    return out;
}

double MeshStage::timeCodesPerSecond() const {
    if (impl_ == nullptr) {
        return 24.0;
    }
    return impl_->stage->GetTimeCodesPerSecond();
}

std::pair<double, double> MeshStage::timeRange() const {
    if (impl_ == nullptr) {
        return {0.0, 0.0};
    }
    return {impl_->stage->GetStartTimeCode(), impl_->stage->GetEndTimeCode()};
}

char MeshStage::upAxis() const {
    if (impl_ == nullptr) {
        return 'y';
    }
    return UsdGeomGetStageUpAxis(impl_->stage) == UsdGeomTokens->z ? 'z' : 'y';
}

double MeshStage::metersPerUnit() const {
    if (impl_ == nullptr) {
        return 1.0;
    }
    return UsdGeomGetStageMetersPerUnit(impl_->stage);
}

std::pair<char, double> MeshStage::authoredFrame() const {
    if (impl_ == nullptr) {
        return {'y', 1.0};
    }
    std::optional<char> axis;
    std::optional<double> unit;
    const SdfPath root = SdfPath::AbsoluteRootPath();
    for (const SdfLayerHandle& layer : impl_->stage->GetLayerStack(false)) {
        if (!axis && layer->HasField(root, UsdGeomTokens->upAxis)) {
            const VtValue v = layer->GetField(root, UsdGeomTokens->upAxis);
            if (v.IsHolding<TfToken>()) {
                axis = v.UncheckedGet<TfToken>() == UsdGeomTokens->z ? 'z' : 'y';
            }
        }
        if (!unit && layer->HasField(root, UsdGeomTokens->metersPerUnit)) {
            const VtValue v = layer->GetField(root, UsdGeomTokens->metersPerUnit);
            if (v.IsHolding<double>()) {
                unit = v.UncheckedGet<double>();
            }
        }
    }
    return {axis.value_or(upAxis()), unit.value_or(metersPerUnit())};
}

Result<StageCamera> MeshStage::camera(const std::string& path, double time) const {
    if (impl_ == nullptr) {
        return Error(ErrorCode::InvalidArgument, "no stage");
    }
    const SdfPath at(path);
    if (!at.IsAbsolutePath()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': not an absolute prim path", path);
    }
    const UsdGeomCamera camera(impl_->stage->GetPrimAtPath(at));
    if (!camera) {
        return Error::make(ErrorCode::NotFound, "'{}': no camera there", path);
    }
    const UsdTimeCode when(time);
    StageCamera out;
    camera.GetFocalLengthAttr().Get(&out.focalLength, when);
    camera.GetHorizontalApertureAttr().Get(&out.horizontalAperture, when);
    GfVec2f clipping(1.0F, 1000000.0F);
    camera.GetClippingRangeAttr().Get(&clipping, when);
    out.nearClip = clipping[0];
    UsdGeomXformCache transforms(when);
    out.toWorld = rowsOf(transforms.GetLocalToWorldTransform(camera.GetPrim()));
    return out;
}

std::string MeshStage::source() const {
    return impl_ == nullptr ? std::string{} : impl_->source;
}

/// The joints a stage's meshes are carried by, resolved once for the whole
/// stage: one skinning query a skinnable prim, and the skeleton each is bound
/// to. Inherited bindings are UsdSkel's business, not ours.
struct SkelBindings {
    UsdSkelCache                                cache;
    std::map<SdfPath, UsdSkelSkinningQuery>     queries;
    std::map<SdfPath, UsdSkelSkeleton>          skeletons;
};

SkelBindings resolveSkinning(const UsdStageRefPtr& stage) {
    SkelBindings out;
    for (const UsdPrim& prim : stage->Traverse()) {
        if (!prim.IsA<UsdSkelRoot>()) {
            continue;
        }
        const UsdSkelRoot root(prim);
        if (!out.cache.Populate(root, UsdTraverseInstanceProxies())) {
            continue;
        }
        std::vector<UsdSkelBinding> bindings;
        if (!out.cache.ComputeSkelBindings(root, &bindings, UsdTraverseInstanceProxies())) {
            continue;
        }
        for (const UsdSkelBinding& binding : bindings) {
            for (const UsdSkelSkinningQuery& query : binding.GetSkinningTargets()) {
                const SdfPath at = query.GetPrim().GetPath();
                out.queries.emplace(at, query);
                out.skeletons.emplace(at, binding.GetSkeleton());
            }
        }
    }
    return out;
}

/// One mesh's influences, in the SKELETON'S joint order.
///
/// A mesh may name its own subset of the skeleton's joints (`skel:joints`),
/// and then the indices UsdSkel hands back are into that subset. The mapper
/// that USD keeps for it goes the other way -- skeleton order to the mesh's --
/// so it is run over the identity to get the mesh index's skeleton index, and
/// the influences are written in the skeleton's order. One cloud then has one
/// joint order whatever mixture of meshes it came from.
StageSkinning skinningOf(const UsdSkelSkinningQuery& query, const UsdSkelSkeleton& skeleton,
                         size_t points, double time, const GfMatrix4d& toWorld) {
    StageSkinning out;
    if (!query.HasJointInfluences()) {
        return out;
    }
    VtIntArray   indices;
    VtFloatArray weights;
    if (!query.ComputeVaryingJointInfluences(points, &indices, &weights)) {
        return out;
    }
    const int perPoint = query.GetNumInfluencesPerComponent();
    if (perPoint <= 0 || indices.size() != weights.size() ||
        indices.size() != points * static_cast<size_t>(perPoint)) {
        return out;
    }
    VtTokenArray joints;
    skeleton.GetJointsAttr().Get(&joints);

    // The mesh's joint index to the skeleton's.
    std::vector<int> toSkeleton;
    if (const UsdSkelAnimMapperRefPtr& mapper = query.GetJointMapper()) {
        VtIntArray identity(joints.size());
        for (size_t k = 0; k < joints.size(); ++k) {
            identity[k] = static_cast<int>(k);
        }
        VtIntArray mapped;
        if (mapper->Remap(identity, &mapped)) {
            toSkeleton.assign(mapped.begin(), mapped.end());
        }
    }

    out.bound = true;
    out.skeleton = skeleton.GetPrim().GetPath().GetString();
    out.joints.reserve(joints.size());
    for (const TfToken& joint : joints) {
        out.joints.push_back(joint.GetString());
    }
    out.perPoint = static_cast<uint32_t>(perPoint);
    out.influences.resize(indices.size() * 2);
    for (size_t k = 0; k < indices.size(); ++k) {
        int joint = indices[k];
        if (!toSkeleton.empty()) {
            joint = joint >= 0 && static_cast<size_t>(joint) < toSkeleton.size() ? toSkeleton[joint] : 0;
        }
        out.influences[k * 2] = static_cast<float>(std::max(joint, 0));
        out.influences[k * 2 + 1] = weights[k];
    }
    // OUT OF THE CLOUD'S SPACE, NOT OUT OF THE MESH'S.
    //
    // The conversion packs its triangles in world space, so the gaussians
    // stand there and not in the mesh's own space, while UsdSkel's bind
    // transform starts from the mesh's. The two are composed here, once, so
    // that what the file carries is the one matrix a renderer needs: the
    // cloud's own space into the space the joints are measured from.
    const GfMatrix4d bind = toWorld.GetInverse() * query.GetGeomBindTransform(UsdTimeCode(time));
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            out.geomBindTransform[static_cast<size_t>(row) * 4 + static_cast<size_t>(column)] =
                static_cast<float>(bind[row][column]);
        }
    }
    out.dualQuaternion = query.GetSkinningMethod() == UsdSkelTokens->dualQuaternion;
    return out;
}

/// A LINEAR BASISCURVES PRIM AS A MESH OF SEGMENTS (StageMesh::fibres).
///
/// What the host does is bookkeeping: the segments' corner indices (a, b, b)
/// laid out from the curves' vertex counts, the widths copied into the
/// second set of texture coordinates, the root UV carried as the first. The
/// builder puts them where the conversion reads a triangle's corners, and the
/// chain of gaussians along each segment is the effect's (m2sFibreEmit).
[[nodiscard]] static Result<std::optional<StageMesh>> readFibres(const UsdPrim& prim, const UsdTimeCode& at,
                                                                 UsdGeomXformCache& transforms,
                                                          geom::MeshBuilder& builder) {
    const UsdGeomBasisCurves curves(prim);
    TfToken type;
    curves.GetTypeAttr().Get(&type);
    if (type != UsdGeomTokens->linear) {
        athenea::log::info("mesh2splat: '{}' is a {} curve; --fibres reads linear ones only, skipped",
                           prim.GetPath().GetString(), type.GetString());
        return std::optional<StageMesh>{};
    }
    VtVec3fArray points;
    VtIntArray   counts;
    VtFloatArray widths;
    curves.GetPointsAttr().Get(&points, at);
    curves.GetCurveVertexCountsAttr().Get(&counts, at);
    curves.GetWidthsAttr().Get(&widths, at);
    if (points.empty() || counts.empty()) {
        return std::optional<StageMesh>{};
    }
    const TfToken widthsAre = curves.GetWidthsInterpolation();
    if (widths.empty() || (widths.size() != points.size() && widths.size() != 1)) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': --fibres needs widths per point or one ({} for {} points, {})",
                           prim.GetPath().GetString(), widths.size(), points.size(), widthsAre.GetString());
    }
    // The faces: one a segment, three corners (a, b, b).
    std::vector<int32_t> faceCounts;
    std::vector<int32_t> faceIndices;
    int32_t first = 0;
    for (const int32_t n : counts) {
        for (int32_t k = 0; k + 1 < n; ++k) {
            faceCounts.push_back(3);
            faceIndices.insert(faceIndices.end(), {first + k, first + k + 1, first + k + 1});
        }
        first += n;
    }
    if (static_cast<size_t>(first) != points.size()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': curveVertexCounts add up to {} for {} points",
                           prim.GetPath().GetString(), first, points.size());
    }
    // The widths, per point, as (width, 0).
    std::vector<GfVec2f> widthPairs(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        widthPairs[i] = GfVec2f(widths[widths.size() == 1 ? 0 : i], 0.0F);
    }
    const UsdGeomPrimvarsAPI primvars(prim);
    VtVec2fArray uvs;
    VtIntArray   uvIndices;
    TfToken      uvInterpolation = UsdGeomTokens->vertex;
    bool         hasUvs = false;
    for (const char* name : {"st", "st0", "uv", "UVMap"}) {
        const UsdGeomPrimvar primvar = primvars.GetPrimvar(TfToken(name));
        if (primvar && primvar.Get(&uvs, at) && !uvs.empty()) {
            uvInterpolation = primvar.GetInterpolation();
            primvar.GetIndices(&uvIndices, at);
            hasUvs = true;
            break;
        }
    }
    if (hasUvs && (uvInterpolation != UsdGeomTokens->vertex || !uvIndices.empty() || uvs.size() != points.size())) {
        athenea::log::info("mesh2splat: '{}': --fibres reads a UV per point, unindexed; this one is {}, read "
                           "without it", prim.GetPath().GetString(), uvInterpolation.GetString());
        hasUvs = false;
    }
    std::vector<geom::PrimvarInput> inputs;
    if (hasUvs) {
        geom::PrimvarInput primvar;
        primvar.name = "st";
        primvar.interpolation = geom::Interpolation::Vertex;
        primvar.components = 2;
        primvar.values = {std::as_bytes(std::span<const GfVec2f>(uvs.cdata(), uvs.size())), false};
        inputs.push_back(std::move(primvar));
    }
    {
        geom::PrimvarInput primvar;
        primvar.name = "st2";
        primvar.interpolation = geom::Interpolation::Vertex;
        primvar.components = 2;
        primvar.values = {std::as_bytes(std::span<const GfVec2f>(widthPairs.data(), widthPairs.size())), false};
        inputs.push_back(std::move(primvar));
    }
    geom::MeshInput input;
    input.source = prim.GetPath().GetString();
    input.points = {std::as_bytes(std::span<const GfVec3f>(points.cdata(), points.size())), false};
    input.faceVertexCounts = std::span<const int32_t>(faceCounts.data(), faceCounts.size());
    input.faceVertexIndices = std::span<const int32_t>(faceIndices.data(), faceIndices.size());
    input.smoothNormals = false;
    input.primvars = inputs;
    auto built = builder.build(input);
    if (!built) {
        return std::move(built).error();
    }
    StageMesh out;
    out.path = input.source;
    out.mesh = std::move(*built);
    const GfMatrix4d toWorld = transforms.GetLocalToWorldTransform(prim);
    out.toWorld = rowsOf(toWorld);
    out.normalToWorld = normalRowsOf(toWorld);
    out.displacementUnit = static_cast<float>(std::cbrt(std::abs(toWorld.GetDeterminant3())));
    out.material = materialOf(prim);
    out.uv2 = "widths";
    out.fibres = true;
    return std::optional<StageMesh>{std::move(out)};
}

Result<std::vector<StageMesh>> MeshStage::read(geom::MeshBuilder& builder, const MeshStageOptions& options) {
    if (impl_ == nullptr) {
        return Error(ErrorCode::InvalidArgument, "no stage");
    }
    const SdfPath under = options.prim.empty() ? SdfPath::AbsoluteRootPath() : SdfPath(options.prim);
    if (!options.prim.empty() && !under.IsAbsolutePath()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': not an absolute prim path", options.prim);
    }
    const UsdTimeCode at(options.time);
    // POSED, OR CARRIED, AND NEVER BOTH. A cloud that keeps its joints is
    // built in the bind pose, because that is where the skeleton's transforms
    // expect to find it; posing the stage first would skin it twice.
    if (!options.skinned && (!impl_->posedAt.has_value() || *impl_->posedAt != options.time)) {
        ATHENEA_TRY(poseStage(impl_->stage, options.time));
        impl_->posedAt = options.time;
    }
    if (!options.hidden.empty()) {
        const UsdEditContext session(impl_->stage, impl_->stage->GetSessionLayer());
        for (const std::string& path : options.hidden) {
            const UsdGeomImageable imageable(impl_->stage->GetPrimAtPath(SdfPath(path)));
            if (!imageable) {
                return Error::make(ErrorCode::NotFound, "--hide {}: no prim that can be seen there", path);
            }
            imageable.CreateVisibilityAttr().Set(UsdGeomTokens->invisible);
        }
    }
    const SkelBindings bindings = options.skinned ? resolveSkinning(impl_->stage) : SkelBindings{};
    UsdGeomXformCache transforms(at);
    std::vector<StageMesh> meshes;
    // INTO INSTANCES TOO. The default predicate stops at an `instanceable`
    // prim, so a mesh under one -- a wheel authored once and referenced four
    // times -- was missing from the conversion without a word, while Hydra
    // drew it. Each instance proxy is read as the mesh it stands for, at its
    // own path and with its own transform.
    for (const UsdPrim& prim : impl_->stage->Traverse(UsdTraverseInstanceProxies())) {
        if (options.fibres && prim.IsA<UsdGeomBasisCurves>() && prim.GetPath().HasPrefix(under) &&
            UsdGeomImageable(prim).ComputeVisibility(at) != UsdGeomTokens->invisible) {
            auto fibre = readFibres(prim, at, transforms, builder);
            if (!fibre) return std::move(fibre).error();
            if (fibre->has_value()) {
                meshes.push_back(std::move(**fibre));
            }
            continue;
        }
        if (!prim.IsA<UsdGeomMesh>() || !prim.GetPath().HasPrefix(under)) {
            continue;
        }
        // What the renderer draws, and nothing else: an invisible mesh, or
        // one under an invisible prim or instancer, makes no gaussians.
        if (UsdGeomImageable(prim).ComputeVisibility(at) == UsdGeomTokens->invisible) {
            continue;
        }
        // A prototype stands where its instancer puts it, once an instance,
        // and never at its own place (the renderer does not draw it there).
        const InstancedAt instances = instancesOf(prim, transforms, at);
        if (instances.instanced && instances.toWorld.empty()) {
            continue;
        }
        const UsdGeomMesh mesh(prim);
        // Held for as long as the build takes: every stream below is a span
        // over one of these arrays.
        VtVec3fArray points;
        VtIntArray   counts;
        VtIntArray   indices;
        VtIntArray   holes;
        mesh.GetPointsAttr().Get(&points, at);
        mesh.GetFaceVertexCountsAttr().Get(&counts, at);
        mesh.GetFaceVertexIndicesAttr().Get(&indices, at);
        mesh.GetHoleIndicesAttr().Get(&holes, at);
        if (points.empty() || counts.empty() || indices.empty()) {
            athenea::log::info("mesh2splat: '{}' has no geometry, skipped", prim.GetPath().GetString());
            continue;
        }
        TfToken orientation;
        mesh.GetOrientationAttr().Get(&orientation);
        TfToken scheme;
        mesh.GetSubdivisionSchemeAttr().Get(&scheme);

        VtVec3fArray normals;
        TfToken      normalsInterpolation = UsdGeomTokens->vertex;
        const bool   hasNormals = mesh.GetNormalsAttr().Get(&normals, at) && !normals.empty();
        if (hasNormals) {
            normalsInterpolation = mesh.GetNormalsInterpolation();
        }
        const UsdGeomPrimvarsAPI primvars(prim);
        VtVec2fArray uvs;
        VtIntArray   uvIndices;
        TfToken      uvInterpolation = UsdGeomTokens->faceVarying;
        bool         hasUvs = false;
        std::string  primary;
        for (const char* name : {"st", "st0", "uv", "UVMap"}) {
            const UsdGeomPrimvar primvar = primvars.GetPrimvar(TfToken(name));
            if (primvar && primvar.Get(&uvs, at) && !uvs.empty()) {
                primary = name;
                uvInterpolation = primvar.GetInterpolation();
                // AT THE SAME TIME AS THE VALUES. Blender writes
                // `primvars:st:indices` as time samples when the export
                // carries animation, and `GetIndices` without a time asks the
                // default, which such an attribute has not got: the indices
                // came back empty and the face-varying values were then read
                // positionally, so the sparrow's wings sampled one texel and
                // came out a flat mauve.
                primvar.GetIndices(&uvIndices, at);
                hasUvs = true;
                break;
            }
        }
        if (!hasUvs && !options.withoutTexcoords) {
            athenea::log::info("mesh2splat: '{}' has no texture coordinates, skipped",
                           prim.GetPath().GetString());
            continue;
        }
        // A SECOND SET, where a map of the material reads by a primvar that is
        // not the first: carried as `st2`, and the conversion samples that map
        // by it. One second set; a third map's would have to be a third.
        // A GLASS THE CALLER SAYS IS A SHEET (MeshStageOptions::thinGlass).
        const auto sheet = [&options](StageMaterial m) {
            const std::string name = m.path.substr(m.path.find_last_of('/') + 1);
            if (m.transmission > 0.0F &&
                std::any_of(options.thinGlass.begin(), options.thinGlass.end(),
                            [&](const std::string& want) { return want == m.path || want == name; })) {
                m.thinWalled = true;
            }
            return m;
        };
        StageMaterial material = sheet(materialOf(prim));
        // A MESH OF SEVERAL MATERIALS: the GeomSubsets of its `materialBind`
        // family, each binding its own. Read as Hydra reads them -- face
        // indices, handed to the builder, which says on the device which
        // subset each triangle is in -- so the conversion can run each with
        // its own material instead of the whole mesh with the mesh's.
        std::vector<StageSubset> subsets;
        std::vector<VtIntArray>  subsetFaces;
        for (const UsdGeomSubset& subset : UsdShadeMaterialBindingAPI(prim).GetMaterialBindSubsets()) {
            TfToken element;
            subset.GetElementTypeAttr().Get(&element);
            if (!element.IsEmpty() && element != UsdGeomTokens->face) {
                continue;
            }
            VtIntArray faces;
            if (!subset.GetIndicesAttr().Get(&faces, at) || faces.empty()) {
                continue;
            }
            subsets.push_back({subset.GetPath().GetString(), sheet(materialOf(subset.GetPrim()))});
            subsetFaces.push_back(std::move(faces));
        }
        std::string second;
        const auto secondOf = [&primary](const StageMaterial& one) {
            for (const StageTexture* texture : {&one.albedo, &one.normal, &one.metallicMap, &one.roughnessMap,
                                                &one.opacityMap, &one.displacementMap}) {
                if (!texture->empty() && !texture->uvSet.empty() && texture->uvSet != primary) {
                    return texture->uvSet;
                }
            }
            return std::string();
        };
        second = secondOf(material);
        for (size_t k = 0; k < subsets.size() && second.empty(); ++k) {
            second = secondOf(subsets[k].material);
        }
        VtVec2fArray uvs2;
        VtIntArray   uv2Indices;
        TfToken      uv2Interpolation = UsdGeomTokens->faceVarying;
        bool         hasUvs2 = false;
        if (!second.empty()) {
            const UsdGeomPrimvar primvar = primvars.GetPrimvar(TfToken(second));
            if (primvar && primvar.Get(&uvs2, at) && !uvs2.empty()) {
                uv2Interpolation = primvar.GetInterpolation();
                primvar.GetIndices(&uv2Indices, at);
                hasUvs2 = true;
            } else {
                athenea::log::info("mesh2splat: '{}' reads a map by '{}', which the mesh has not got; read by '{}'",
                               prim.GetPath().GetString(), second, primary);
                second.clear();
            }
        }

        const auto interpolationOf = [](const TfToken& token) {
            if (token == UsdGeomTokens->constant) return geom::Interpolation::Constant;
            if (token == UsdGeomTokens->uniform) return geom::Interpolation::Uniform;
            if (token == UsdGeomTokens->varying) return geom::Interpolation::Varying;
            if (token == UsdGeomTokens->faceVarying) return geom::Interpolation::FaceVarying;
            return geom::Interpolation::Vertex;
        };

        std::vector<geom::PrimvarInput> inputs;
        if (hasNormals) {
            geom::PrimvarInput primvar;
            primvar.name = "normals";
            primvar.interpolation = interpolationOf(normalsInterpolation);
            primvar.components = 3;
            primvar.values = {std::as_bytes(std::span<const GfVec3f>(normals.cdata(), normals.size())), false};
            inputs.push_back(std::move(primvar));
        }
        if (hasUvs) {
            geom::PrimvarInput primvar;
            primvar.name = "st";
            primvar.interpolation = interpolationOf(uvInterpolation);
            primvar.components = 2;
            primvar.values = {std::as_bytes(std::span<const GfVec2f>(uvs.cdata(), uvs.size())), false};
            primvar.indices = std::span<const int32_t>(uvIndices.cdata(), uvIndices.size());
            inputs.push_back(std::move(primvar));
        }
        // The extra set (MeshStageOptions::extraUv), under its own name.
        VtVec2fArray uvsExtra;
        VtIntArray   uvExtraIndices;
        bool         hasUvsExtra = false;
        if (!options.extraUv.empty()) {
            const UsdGeomPrimvar primvar = primvars.GetPrimvar(TfToken(options.extraUv));
            if (primvar && primvar.Get(&uvsExtra, at) && !uvsExtra.empty()) {
                primvar.GetIndices(&uvExtraIndices, at);
                geom::PrimvarInput input;
                input.name = options.extraUv;
                input.interpolation = interpolationOf(primvar.GetInterpolation());
                input.components = 2;
                input.values = {std::as_bytes(std::span<const GfVec2f>(uvsExtra.cdata(), uvsExtra.size())), false};
                input.indices = std::span<const int32_t>(uvExtraIndices.cdata(), uvExtraIndices.size());
                inputs.push_back(std::move(input));
                hasUvsExtra = true;
            }
        }
        if (hasUvs2) {
            geom::PrimvarInput primvar;
            primvar.name = "st2";
            primvar.interpolation = interpolationOf(uv2Interpolation);
            primvar.components = 2;
            primvar.values = {std::as_bytes(std::span<const GfVec2f>(uvs2.cdata(), uvs2.size())), false};
            primvar.indices = std::span<const int32_t>(uv2Indices.cdata(), uv2Indices.size());
            inputs.push_back(std::move(primvar));
        }

        geom::MeshInput input;
        input.source = prim.GetPath().GetString();
        input.points = {std::as_bytes(std::span<const GfVec3f>(points.cdata(), points.size())), false};
        input.faceVertexCounts = std::span<const int32_t>(counts.cdata(), counts.size());
        input.faceVertexIndices = std::span<const int32_t>(indices.cdata(), indices.size());
        input.holeIndices = std::span<const int32_t>(holes.cdata(), holes.size());
        input.leftHanded = orientation == UsdGeomTokens->leftHanded;
        // Hydra's rule, and `geom::MeshBuilder`'s: a mesh that is subdivided
        // gets smooth normals, one that is not keeps its facets.
        input.smoothNormals =
            !hasNormals && scheme != UsdGeomTokens->none && scheme != UsdGeomTokens->bilinear;
        input.primvars = inputs;
        for (const VtIntArray& faces : subsetFaces) {
            input.subsets.emplace_back(faces.cdata(), faces.size());
        }

        auto built = builder.build(input);
        if (!built) {
            return std::move(built).error();
        }
        StageMesh out;
        out.path = input.source;
        out.mesh = std::move(*built);
        const GfMatrix4d toWorld = transforms.GetLocalToWorldTransform(prim);
        out.toWorld = rowsOf(toWorld);
        out.normalToWorld = normalRowsOf(toWorld);
        out.displacementUnit = static_cast<float>(std::cbrt(std::abs(toWorld.GetDeterminant3())));
        out.material = std::move(material);
        out.uv2 = hasUvs2 ? second : std::string();
        out.hasExtraUv = hasUvsExtra;
        // Where the exporter put it: on the mesh, or -- Blender's object
        // properties -- on the Xform above it.
        UsdAttribute atlas;
        for (UsdPrim p = prim; p && !atlas; p = p.GetParent()) {
            atlas = p.GetAttribute(TfToken("userProperties:lightmap_atlas"));
        }
        if (atlas) {
            VtValue value;
            if (atlas.Get(&value, at)) {
                if (value.IsHolding<int>()) {
                    out.lightmapAtlas = value.UncheckedGet<int>();
                } else if (value.IsHolding<float>()) {
                    out.lightmapAtlas = static_cast<int32_t>(value.UncheckedGet<float>());
                } else if (value.IsHolding<double>()) {
                    out.lightmapAtlas = static_cast<int32_t>(value.UncheckedGet<double>());
                }
            }
        }
        out.subsets = std::move(subsets);
        if (instances.instanced) {
            // One entry an instance, sharing the mesh on the device: its
            // buffers are counted references, so a copy costs no memory.
            for (size_t i = 0; i < instances.toWorld.size(); ++i) {
                StageMesh placed = out;
                placed.path = out.path + "[" + std::to_string(i) + "]";
                placed.toWorld = rowsOf(instances.toWorld[i]);
                placed.normalToWorld = normalRowsOf(instances.toWorld[i]);
                meshes.push_back(std::move(placed));
            }
            continue;
        }
        if (options.skinned) {
            const auto query = bindings.queries.find(prim.GetPath());
            const auto skeleton = bindings.skeletons.find(prim.GetPath());
            if (query != bindings.queries.end() && skeleton != bindings.skeletons.end()) {
                out.skinning = skinningOf(query->second, skeleton->second, points.size(), options.time,
                                          toWorld);
            }
        }
        meshes.push_back(std::move(out));
    }
    if (meshes.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "'{}': no meshes to convert", impl_->source);
    }
    return meshes;
}


Result<std::vector<MaterialGroup>> stageMaterialGroups(const std::filesystem::path& path, const std::string& prim,
                                                       const std::vector<std::string>& hidden, double time) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::NotFound, "'{}': not a stage USD opens", path.string());
    }
    const SdfPath under = prim.empty() ? SdfPath::AbsoluteRootPath() : SdfPath(prim);
    const UsdTimeCode at(time);
    std::vector<SdfPath> leftOut;
    for (const std::string& h : hidden) {
        leftOut.emplace_back(h);
    }
    std::map<std::string, std::set<std::string>> groups;
    for (const UsdPrim& p : stage->Traverse()) {
        if (!p.IsA<UsdGeomMesh>() || !p.GetPath().HasPrefix(under)) {
            continue;
        }
        if (UsdGeomImageable(p).ComputeVisibility(at) == UsdGeomTokens->invisible ||
            std::any_of(leftOut.begin(), leftOut.end(), [&](const SdfPath& h) { return p.GetPath().HasPrefix(h); })) {
            continue;
        }
        const std::string mesh = p.GetPath().GetString();
        const UsdShadeMaterial own = UsdShadeMaterialBindingAPI(p).ComputeBoundMaterial();
        groups[own ? own.GetPath().GetString() : std::string()].insert(mesh);
        for (const UsdGeomSubset& subset : UsdShadeMaterialBindingAPI(p).GetMaterialBindSubsets()) {
            const UsdShadeMaterial bound = UsdShadeMaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial();
            if (bound) {
                groups[bound.GetPath().GetString()].insert(mesh);
            }
        }
    }
    std::vector<MaterialGroup> out;
    for (auto& [material, meshes] : groups) {
        out.push_back({material, std::vector<std::string>(meshes.begin(), meshes.end())});
    }
    return out;
}

Result<std::string> stageFirstCamera(const std::filesystem::path& path) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::NotFound, "'{}': not a stage USD opens", path.string());
    }
    for (const UsdPrim& p : stage->Traverse()) {
        if (p.IsA<UsdGeomCamera>()) {
            return p.GetPath().GetString();
        }
    }
    return std::string();
}

Result<std::vector<std::pair<std::string, bool>>> stageLights(const std::filesystem::path& path) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::NotFound, "'{}': not a stage USD opens", path.string());
    }
    std::vector<std::pair<std::string, bool>> out;
    for (const UsdPrim& p : stage->Traverse()) {
        const std::string type = p.GetTypeName().GetString();
        if (type.size() > 5 && type.compare(type.size() - 5, 5, "Light") == 0) {
            out.emplace_back(p.GetPath().GetString(), type == "DomeLight" || type == "DomeLight_1");
        }
    }
    return out;
}

namespace {

std::array<double, 16> rowsOf16(const GfMatrix4d& m) {
    std::array<double, 16> out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[static_cast<size_t>(r * 4 + c)] = m[r][c];
        }
    }
    return out;
}

GfMatrix4d upTurn(char upAxis, double degrees) {
    GfMatrix4d turn(1.0);
    turn.SetRotate(GfRotation(upAxis == 'z' ? GfVec3d(0.0, 0.0, 1.0) : GfVec3d(0.0, 1.0, 0.0), degrees));
    return turn;
}

}   // namespace

std::array<double, 16> turnedAboutUp(const std::array<double, 16>& local, char upAxis, double degrees) {
    GfMatrix4d m;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            m[r][c] = local[static_cast<size_t>(r * 4 + c)];
        }
    }
    return rowsOf16(m * upTurn(upAxis, degrees));
}

Result<std::vector<DomeTurn>> stageDomeTurns(const std::filesystem::path& path, double degrees, double time) {
    UsdStageRefPtr stage = UsdStage::Open(path.string());
    if (!stage) {
        return Error::make(ErrorCode::NotFound, "'{}': not a stage USD opens", path.string());
    }
    const char upAxis = UsdGeomGetStageUpAxis(stage) == UsdGeomTokens->z ? 'z' : 'y';
    const GfMatrix4d turn = upTurn(upAxis, degrees);
    UsdGeomXformCache cache{UsdTimeCode(time)};
    std::vector<DomeTurn> out;
    for (const UsdPrim& p : stage->Traverse()) {
        const std::string type = p.GetTypeName().GetString();
        if (type != "DomeLight" && type != "DomeLight_1") {
            continue;
        }
        const GfMatrix4d world = cache.GetLocalToWorldTransform(p);
        const GfMatrix4d parent = cache.GetParentToWorldTransform(p);
        out.push_back({p.GetPath().GetString(), rowsOf16(world * turn * parent.GetInverse())});
    }
    return out;
}

}   // namespace athenea::usd
