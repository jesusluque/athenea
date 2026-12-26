// Copyright (c) 2026 jesus luque.
//
// USD's arrays as they are, for the device to read. A prim's Sync keeps the
// VtValues it was handed (reference counted: no copy), and the commit uploads
// each array's bytes -- float or half -- to be interleaved and decoded on the
// GPU like any file's records. Nothing here loops over elements.
#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>
#include <string>

#include <pxr/base/vt/array.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>

#include "athenea/render/Camera.h"
#include "athenea/render/SplatVolume.h"

#include <pxr/base/vt/value.h>

#include "athenea/scene/GpuClouds.h"

namespace athenea::usd {

struct ParticleFieldArrays {
    pxr::VtValue positions;        ///< VtVec3fArray or VtVec3hArray
    pxr::VtValue orientations;     ///< VtQuatfArray or VtQuathArray; empty: identity
    pxr::VtValue scales;           ///< VtVec3fArray or VtVec3hArray; empty: unit
    pxr::VtValue opacities;        ///< VtFloatArray or VtHalfArray; empty: opaque
    /// `radiance:sphericalHarmonicsDegree` where it is authored; -1 where it
    /// is not. The schema's fallback is 3, and Hydra hands over only what is
    /// authored, so `splatStreams` supplies it (and reads a shorter array as
    /// the highest whole degree it holds).
    int          shDegree = -1;
    /// VtVec3fArray or VtVec3hArray, (degree+1)^2 per particle, DC first: the
    /// coefficients as the 3DGS papers keep them, the colour of the constant
    /// term being 0.5 + SH0 * dc (OpenUSD's own PLY and SPZ converters, and
    /// its reference renderer hdParticleField, write and read them so).
    pxr::VtValue shCoefficients;
    /// What a relit gaussian reflects with, one value each
    /// (`primvars:athenea:splat:metallic` and `:roughness`, AtheneaSplatLightingAPI).
    /// Empty for a capture, which was trained with its light already in it.
    pxr::VtValue metallic;         ///< VtFloatArray or VtHalfArray
    pxr::VtValue roughness;
    pxr::VtValue transmission;
    /// AtheneaSplatCryptomatteAPI: which prim each gaussian came from, as
    /// Cryptomatte names one, and what those ids are called. Written by
    /// `athenea mesh2splat`, which knows each gaussian's source mesh; empty for a
    /// capture, whose gaussians have no ancestry to inherit.
    pxr::VtValue cryptoObject;     ///< VtIntArray, one a gaussian
    /// AtheneaSplatLightingAPI's transfer: how much of an environment reaches
    /// each gaussian, nine floats a gaussian, and twenty-seven more where the
    /// indirect half was baked too.
    pxr::VtValue transferDirect;   ///< VtFloatArray
    pxr::VtValue transferIndirect; ///< VtFloatArray
    /// A TX transfer's reflected field: 48 floats a gaussian (sixteen rgb
    /// coefficients), beside the indirect half.
    pxr::VtValue transferReflected; ///< VtFloatArray
    /// The same direct half as two zonal lobes in each gaussian's own frame,
    /// ten floats a gaussian, which turn with it (a cloud a skeleton carries).
    pxr::VtValue transferZonal;    ///< VtFloatArray
    /// Which ways out of each gaussian are open: two int32 a gaussian, the
    /// bits of an 8 x 8 octahedral grid, baked beside the transfer.
    pxr::VtValue shadowBits;       ///< VtIntArray
    /// Nonzero where the gaussian came from a thin-walled glass.
    pxr::VtValue thinWalled;       ///< VtIntArray, one a gaussian
    pxr::VtValue schlickMetal;     ///< VtIntArray, one a gaussian: its metal is a Schlick
    pxr::VtValue materialRoughness; ///< `:materialRoughness`, VtFloatArray or VtHalfArray, one a gaussian
    pxr::VtValue curvature;        ///< VtFloatArray, three a gaussian: the shape operator (uu, uv, vv)
    /// The shading normal each gaussian keeps apart from its frame
    /// (`primvars:athenea:splat:normal`), in the field's own space. Empty for a
    /// capture, which is relit with the frame's short axis.
    pxr::VtValue normals;          ///< VtVec3fArray or VtVec3hArray, one a gaussian
    /// `primvars:athenea:splat:linear`: the colours are linear light. False
    /// for a capture, whose colours are the sRGB it was trained in.
    bool         linear = false;
    /// The radiance each gaussian gives off by itself
    /// (`primvars:athenea:splat:emission`), linear. Empty for a capture and
    /// for a conversion of materials that emit nothing.
    pxr::VtValue emission;         ///< VtVec3fArray or VtVec3hArray, one a gaussian
    /// A hard surfel's p (`primvars:athenea:splat:hardness`), one a gaussian.
    pxr::VtValue hardness;         ///< VtFloatArray or VtHalfArray
    /// What the material layered over its base (`primvars:athenea:splat:
    /// specularWeight`, `:specularColor`, `:specularIor`, `:coatWeight`,
    /// `:coatRoughness`, `:coatIor`, `:sheenColor`, `:sheenRoughness`), one
    /// value or one colour a gaussian. Empty for a capture and for a
    /// conversion whose materials name none of it.
    pxr::VtValue specularWeight;   ///< VtFloatArray or VtHalfArray
    pxr::VtValue specularColour;   ///< VtVec3fArray or VtVec3hArray
    pxr::VtValue specularIor;
    pxr::VtValue coatWeight;
    pxr::VtValue coatRoughness;
    pxr::VtValue coatIor;
    pxr::VtValue sheenColour;      ///< VtVec3fArray or VtVec3hArray
    pxr::VtValue sheenRoughness;
    pxr::VtValue coatDarkening;    ///< `:coatDarkening`, VtFloatArray or VtHalfArray
    /// THE LAMPS' LAYERS: one array a group of lamps, named by the group
    /// (`primvars:athenea:splat:lightLayer:<group>`), the light each gaussian
    /// sends out from that group per unit of its radiance (`athenea lights
    /// merge` writes them). Empty for a cloud with no lamps.
    std::vector<std::pair<std::string, pxr::VtValue>> lightLayers;   ///< VtVec3fArray or VtVec3hArray each
    std::string  cryptoManifest;   ///< {"<path>":"<hex8>"} as the primvar holds it
    /// THE SHARE OF EACH PRIM'S DIFFUSE THAT SCATTERS INSIDE: constant
    /// `athenea:splat:subsurfaceIds` (Cryptomatte ids, VtIntArray) and
    /// `athenea:splat:subsurfaceWeights` (VtFloatArray), one pair a prim whose
    /// material scatters; `athenea mesh2splat --transfer` writes them.
    pxr::VtValue subsurfaceIds;
    pxr::VtValue subsurfaceWeights;
    /// A LEVEL OF DETAIL OF A CLOUD THAT MOVES: the same cloud converted at
    /// several cells, each its own prim with its own rig, named alike by
    /// `athenea:lod:group`; `athenea:lod:cell` is this one's cell in its own units,
    /// and `athenea:lod:threshold` the pixels a cell may span before a finer
    /// level is drawn instead. An empty group: the cloud is drawn as it is.
    std::string  lodGroup;
    float        lodCell = 0.0F;
    float        lodThreshold = 1.0F;
    /// AtheneaSplatSkinningAPI: the rig that carries the cloud. `jointIndices`
    /// and `jointWeights` are four a gaussian and do not change over time;
    /// `skinningXforms` is one matrix a joint and is the only thing that
    /// does. Empty for a cloud nothing moves.
    pxr::VtValue jointIndices;     ///< VtIntArray, 4 a gaussian
    pxr::VtValue jointWeights;     ///< VtFloatArray, 4 a gaussian
    /// How those weights change across each gaussian: VtHalfArray, two
    /// halves for each joint but the last (`athenea:splat:jointWeightGradients`).
    /// Empty for a cloud converted without them.
    pxr::VtValue jointWeightGradients;
    pxr::VtValue skinningXforms;   ///< VtMatrix4dArray or VtMatrix4fArray, one a joint
    /// The same joints at the other end of the shutter. Hydra hands back the
    /// authored samples that *bracket* the shutter, at their own instants,
    /// not the shutter's own ends -- so what a frame wants is the shutter
    /// over that span, and the prim works it out where it knows both.
    /// Empty and zero: nothing moves, or no shutter was open.
    pxr::VtValue skinningXformsEnd;
    float        motionScale = 0.0F;
    pxr::VtValue geomBindTransform;///< GfMatrix4d
    /// AtheneaSplatVisibilityAPI: what the cloud casts on the space around it,
    /// baked by part (`athenea visibility`). `visibilityParts` is 12 floats a
    /// part, `visibilityTexels` two f16 a word; empty for a cloud with none.
    pxr::VtValue visibilityParts;  ///< VtFloatArray
    pxr::VtValue visibilityTexels; ///< VtIntArray (words)
    pxr::VtValue visibilityPartOf; ///< VtIntArray, one a gaussian
    pxr::VtValue visibilityAmbient;///< VtIntArray (words), a probe's mean, for domes
    /// A PARTICIPATING MEDIUM (`primvars:athenea:splat:volume`, proposal
    /// 105, what `athenea vdb2splat` writes): the extinction's peak a
    /// gaussian, its albedo and its temperature, and the medium's constants
    /// as a Volume's primvars name them (`athenea:densityScale`,
    /// `athenea:albedo`, `athenea:anisotropy`) and its emission.
    bool                volume = false;
    pxr::VtValue        volumeSigma;         ///< VtHalfArray or VtFloatArray
    pxr::VtValue        volumeAlbedo;        ///< VtVec3hArray or VtVec3fArray
    pxr::VtValue        volumeTemperature;   ///< VtHalfArray or VtFloatArray
    render::SplatVolume volumeLook;
    /// BLENDER'S GAUSSIAN-SPLAT POINT CLOUD, arriving as a UsdGeomPoints
    /// (HdAtheneaPoints): `primvars:radiance:base`, the DC coefficient and
    /// the opacity a splat, in place of `opacities` and the DC; and
    /// `primvars:radiance:sh_N`, one array a basis function after DC, in
    /// place of `shCoefficients`. Empty for a ParticleField.
    pxr::VtValue              radianceBase;   ///< VtVec4fArray or VtVec4hArray
    std::vector<pxr::VtValue> shPlanes;       ///< VtVec3fArray or VtVec3hArray each
    /// A BOUND MATERIAL'S BASE COLOUR (usd::SplatMaterialChannels): one
    /// colour a particle, or one for all of them, in place of the DC. Empty
    /// where no material says one.
    pxr::VtValue baseColour;                  ///< VtVec3fArray or VtVec3hArray
    /// The space it is in, as Hydra resolved it for the primvar (a colour
    /// primvar carries one): sRGB where it says so, linear light otherwise,
    /// USD's default.
    bool         baseColourSrgb = false;
    /// Which of the arrays a material's value filled -- one element standing
    /// for every particle -- as `kUniform*` bits.
    uint32_t     uniform = 0;
    static constexpr uint32_t kUniformMetallic = 1, kUniformRoughness = 2, kUniformTransmission = 4,
                              kUniformEmission = 8, kUniformBaseColour = 16;
};

/// A volume's field asset, as UsdVolOpenVDBAsset names it.
struct InstancerLink {
    pxr::SdfPath      instancer;
    pxr::VtArray<int> indices;
};

struct VolumeFieldAsset {
    std::string path;       ///< the .vdb, resolved
    std::string gridName;   ///< the grid in it; empty: the first
    int         fieldIndex = -1;   ///< among the grids of that name (UsdVol fieldIndex); -1 unauthored
    std::string dataType;          ///< UsdVol fieldDataType; empty unauthored
    std::string roleHint;          ///< UsdVol vectorDataRoleHint; empty unauthored
    bool        field3d = false;   ///< a Field3DAsset, not an OpenVDBAsset
};

/// A volume as Sync reads it: which field is its medium, where it stands,
/// how it scatters.
struct VolumeArrays {
    pxr::SdfPath         field;       ///< the field prim (an openvdbAsset bprim)
    std::string          fieldName;   ///< the volume's name for it ("density")
    /// Every field it names, as its `field:NAME` relationships do, in
    /// Hydra's order: (name, field prim).
    std::vector<std::pair<std::string, pxr::SdfPath>> fields;
    /// The Material bound to the Volume, whose `volume` terminal says how
    /// the medium scatters (MaterialX `volume`, `anisotropic_vdf`); empty,
    /// or one without a volume terminal, leaves the three primvars below.
    pxr::SdfPath         material;
    render::Mat4         objectToWorld = render::Mat4::identity();
    float                densityScale = 1.0F;
    std::array<float, 3> albedo{0.8F, 0.8F, 0.8F};
    float                g = 0.0F;
    bool                 visible = true;
    /// The instancers above it, innermost first (as a mesh's): one record
    /// an instance, every one reading the same grid.
    std::vector<InstancerLink> instancing;
    /// What the light linking scene index resolved its collections into.
    std::vector<pxr::TfToken> categories;
};

struct PointsArrays {
    pxr::VtValue positions;   ///< VtVec3fArray or VtVec3hArray
    pxr::VtValue colours;     ///< displayColor: VtVec3fArray (one or per point) or GfVec3f; linear
};

/// A primvar as Hydra holds it.
struct PrimvarArrays {
    std::string        name;
    uint32_t           interpolation = 0;   ///< geom::Interpolation's values
    pxr::VtValue       values;
    pxr::VtArray<int>  indices;             ///< empty unless indexed
};

/// A numeric primvar's bytes (float, half or double; scalar or array) and
/// components per element. Empty for anything else.
[[nodiscard]] scene::FloatStream primvarStreamOf(const pxr::VtValue& value, uint32_t* components);

/// A mesh's topology and points as Hydra holds them (all reference counted).
/// A GeomSubset of a mesh (materialBind family): its faces and its material.
struct MeshSubset {
    pxr::VtArray<int> faces;
    pxr::SdfPath      material;
};

/// What skins a mesh, read from usdSkelImaging's ext computation prims (the
/// aggregator's and the computation's inputs), as VtValues: uploaded as
/// they are and skinned on the device (geom::Skinner).
struct SkinningArrays {
    pxr::VtValue restPoints;               ///< VtVec3fArray
    pxr::VtValue geomBindXform;            ///< GfMatrix4f or GfMatrix4d
    pxr::VtValue influences;               ///< VtVec2fArray (joint, weight)
    int          numInfluencesPerComponent = 0;
    bool         hasConstantInfluences = false;
    pxr::VtValue blendShapeOffsets;        ///< VtVec4fArray
    pxr::VtValue blendShapeOffsetRanges;   ///< VtVec2iArray, a point
    pxr::VtValue blendShapeWeights;        ///< VtFloatArray, a sub-shape
    pxr::VtValue skinningXforms;           ///< VtMatrix4fArray, a joint
    pxr::VtValue skinningDualQuats;        ///< VtVec4fArray, two a joint, or VtQuatfArray pairs
    pxr::VtValue skinningScaleXforms;      ///< VtMatrix3fArray, a joint (empty for none)
    pxr::VtValue skelLocalToWorld;         ///< GfMatrix4d
    pxr::VtValue primWorldToLocal;         ///< GfMatrix4d
    bool         dualQuaternion = false;
};

struct MeshArrays {
    pxr::VtValue           points;              ///< VtVec3fArray or VtVec3hArray
    pxr::VtArray<int>      faceVertexCounts;
    pxr::VtArray<int>      faceVertexIndices;
    pxr::VtArray<int>      holeIndices;
    pxr::VtArray<int>      invisibleFaces;   ///< Hydra's: kept in the topology, not drawn
    /// Subdivision: the scheme (none, bilinear, catmullClark, loop), the
    /// display style's refine level, and UsdGeomMesh's creases and corners.
    pxr::TfToken           scheme;
    int                    refineLevel = 0;
    pxr::VtArray<int>      creaseIndices, creaseLengths, cornerIndices;
    pxr::VtArray<float>    creaseSharpnesses, cornerSharpnesses;
    bool                   leftHanded = false;
    bool                   smoothNormals = true;
    /// Hydra marked the topology dirty: the mesh is a new one, not the last
    /// one deformed.
    bool                   topologyChanged = true;
    /// The points at the shutter's open and close, when they differ from
    /// `points`: empty otherwise.
    pxr::VtValue           pointsStart;
    pxr::VtValue           pointsEnd;
    double                 pointsTimeStart = 0.0;   ///< the samples' times, in frames about the frame
    double                 pointsTimeEnd = 0.0;
    /// The mesh is skinned: `points` are its rest points and these skin them.
    std::optional<SkinningArrays> skinning;
    std::vector<PrimvarArrays> primvars;
    std::vector<MeshSubset>    subsets;
};

/// UsdGeomBasisCurves as Hydra holds it: the engine lays a tube over each
/// span on the device and draws it as a mesh.
struct CurveArrays {
    pxr::VtValue           points;              ///< VtVec3fArray or VtVec3hArray
    pxr::VtArray<int>      curveVertexCounts;
    pxr::VtArray<int>      curveIndices;
    pxr::TfToken           type;                ///< linear | cubic
    pxr::TfToken           basis;               ///< bezier | bspline | catmullRom
    pxr::TfToken           wrap;                ///< nonperiodic | periodic | pinned
    pxr::VtValue           widths;              ///< VtFloatArray, or empty
    uint32_t               widthsInterpolation = 0;   ///< HdInterpolation's values
    bool                   topologyChanged = true;
    std::vector<PrimvarArrays> primvars;
};

/// An instancer's primvars as Hydra holds them.
/// An instancer's per-instance arrays and its own transform at one time.
struct InstancerSample {
    pxr::VtValue translations;   ///< VtVec3fArray / VtVec3dArray / VtVec3hArray
    pxr::VtValue rotations;      ///< VtQuathArray / VtQuatfArray / VtQuatdArray (ix, iy, iz, real)
    pxr::VtValue scales;         ///< VtVec3fArray / VtVec3dArray / VtVec3hArray
    pxr::VtValue transforms;     ///< VtMatrix4dArray / VtMatrix4fArray, row-major
    render::Mat4 instancerTransform = render::Mat4::identity();
};

struct InstancerArrays {
    pxr::VtValue translations;   ///< VtVec3fArray / VtVec3dArray / VtVec3hArray
    pxr::VtValue rotations;      ///< VtQuathArray / VtQuatfArray / VtQuatdArray (ix, iy, iz, real)
    pxr::VtValue scales;         ///< VtVec3fArray / VtVec3dArray / VtVec3hArray
    pxr::VtValue transforms;     ///< VtMatrix4dArray / VtMatrix4fArray, row-major
    render::Mat4 instancerTransform = render::Mat4::identity();
    /// `primvars:athenea:instanceData` (VtFloatArray): each element's own
    /// material for an instanced cloud, as many floats an element as it holds
    /// over the instancer's elements (up to 16, the Unreal plugin's custom
    /// data: render::SplatInstance::instanceData).
    pxr::VtValue instanceData;
    /// Under a shutter, when anything of the instancer moves: the samples
    /// that bracket it, at their own times (as Hydra hands them). An array a
    /// sample lacks, or that did not move, is the frame's.
    std::optional<InstancerSample> start;
    std::optional<InstancerSample> end;
    double                         timeStart = 0.0;
    double                         timeEnd = 0.0;
};

/// One level of a prototype's instancing: the instancer, and which of its
/// elements the level below (the prototype, or a nested instancer) takes.
/// A prim's transform at the shutter's open and close, each only when it
/// differs from the frame's.
struct MeshTransforms {
    std::optional<render::Mat4> start;
    std::optional<render::Mat4> end;
    double                      timeStart = 0.0;   ///< the samples' times, in frames about the frame
    double                      timeEnd = 0.0;
};

/// A coordinate system bound to a prim (UsdShadeCoordSysAPI), by the name a
/// material refers to it by, with its transform to world -- resolved by the
/// coordSys prim hdsi makes under the target, not by parsing paths.
struct CoordSysBinding {
    std::string  name;
    render::Mat4 toWorld = render::Mat4::identity();
};

/// What a mesh looks like before materials: displayColor, displayOpacity.
struct MeshLook {
    std::array<float, 3> displayColor{0.18F, 0.18F, 0.18F};
    float                displayOpacity = 1.0F;
    bool                 doubleSided = false;
    pxr::SdfPath         material;   ///< the bound material; empty: displayColor
    /// What the light linking scene index resolved this prim's collections
    /// into: the categories a light's link is tested against. Empty: only an
    /// unlinked light reaches it.
    std::vector<pxr::TfToken> categories;
    std::vector<CoordSysBinding> coordSys;   ///< the prim's bound coordinate systems
    /// A plate (`primvars:athenea:plate`, constant): 0 an ordinary mesh; 1
    /// an image whose alpha is straight, 2 one whose colour is premultiplied
    /// by it. A plate is not shaded: it shows its material's first texture,
    /// laid over the finished frame where nothing nearer stands
    /// (plate_composite.slang).
    uint32_t                  plate = 0;
    /// Unlit (`primvars:athenea:unlit`, constant, nonzero): drawn and hidden
    /// behind as any mesh, and shown as its material's first texture -- at
    /// `st_lightmap` where the mesh has it, else `st` -- with no light, lobe
    /// or dome: a surface whose light is in its texture already (a lightmap).
    bool                      unlit = false;
    /// UsdLux's MeshLightAPI, where the prim has it: the LightAPI inputs as
    /// Hydra hands them to a mesh (the light container's `isLight` and
    /// `materialSyncMode`, the light network's node for the rest), so the
    /// mesh lights the scene (technique::MeshLights).
    struct MeshLight {
        std::array<float, 3> colour{1.0F, 1.0F, 1.0F};
        float                intensity = 1.0F;
        float                exposure = 0.0F;
        bool                 normalize = false;
        bool                 enableTemperature = false;
        float                temperature = 6500.0F;
        uint32_t             mode = 0;   ///< 0 materialGlowTintsLight, 1 independent, 2 noMaterialResponse
        bool operator==(const MeshLight&) const = default;
    };
    std::optional<MeshLight>  meshLight;
    /// The light group its emission is in (`primvars:athenea:lightGroup`, or
    /// the MeshLightAPI's `athenea:lightGroup`): empty for none.
    std::string               lightGroup;
};

/// The bytes of a float array a VtValue holds (float or half, any tuple
/// size), and how many elements it has. Empty for anything else.
[[nodiscard]] scene::FloatStream streamOf(const pxr::VtValue& value, size_t* elements = nullptr);

/// WHAT A COLOUR SPACE'S NAME SAYS OF A CLOUD'S COLOURS, as USD's
/// `UsdColorSpaceAPI` resolves one for its harmonics: true for linear Rec.709
/// light (`lin_rec709_scene`), false for sRGB-encoded Rec.709
/// (`srgb_rec709_scene`), nothing for a name that says neither -- a space a
/// cloud is not converted from here, which leaves the cloud as
/// `primvars:athenea:splat:linear` (or its absence) says.
[[nodiscard]] std::optional<bool> cloudColoursLinear(const std::string& name);

/// The space a ParticleField's colours are in, as its stage says it:
/// `primvars:athenea:splat:linear` where that is authored, else the colour
/// space `UsdColorSpaceAPI` resolves for its harmonics -- authored on the
/// attribute, or `colorSpace:name` on the prim or an ancestor -- read by
/// `cloudColoursLinear`. Nothing where neither says, and the cloud is then
/// taken for a capture, sRGB.
[[nodiscard]] std::optional<bool> fieldColoursLinear(const pxr::UsdPrim& field);

/// Streams over `arrays`, which must outlive the upload.
[[nodiscard]] scene::SplatStreams splatStreams(const ParticleFieldArrays& arrays, std::string source);
[[nodiscard]] scene::PointStreams pointStreams(const PointsArrays& arrays, std::string source);

}   // namespace athenea::usd
