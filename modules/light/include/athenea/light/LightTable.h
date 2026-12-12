// Copyright (c) 2026 jesus luque.
//
// The scene's lights on the device: one record per light, in world space and
// in the units USD authored, since what a record becomes -- exposure, the
// blackbody of a colour temperature, the area a `normalize` divides by -- is
// derived in the shader (shaders/athenea/light/lights.slang).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <slang-rhi.h>
#include <slang-rhi/shader-cursor.h>

#include "athenea/core/Result.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/algo/RadixSort.h"

#include <memory>
#include <optional>
#include "athenea/io/Ies.h"
#include "athenea/render/Camera.h"

namespace athenea::gpu {
class ShaderLibrary;
class Device;
}

namespace athenea::material {
class TextureStore;
}

namespace athenea::light {

enum class LightKind : uint32_t {
    Distant = 0,
    Sphere = 1,
    Disk = 2,
    Rect = 3,
    Dome = 4,
    Cylinder = 5,   ///< along its own x axis, as UsdLux has it; emits outward
};

/// A light as USD authored it. Angles are radians; `lightToWorld` puts the
/// light where UsdLux has it, shining down its own -Z.
struct Light {
    LightKind    kind = LightKind::Distant;
    render::Mat4 lightToWorld = render::Mat4::identity();
    float        colour[3] = {1.0F, 1.0F, 1.0F};
    float        intensity = 1.0F;
    float        exposure = 0.0F;
    float        radius = 0.5F;        ///< sphere and disk
    float        width = 1.0F;         ///< rect
    float        height = 1.0F;        ///< rect
    float        angle = 0.0F;         ///< distant: the sun's angular diameter
    float        length = 1.0F;        ///< cylinder, along its x axis
    /// UsdLux shaping: an IES profile, read by io::readIes; angleScale as
    /// UsdLux defines it (positive divides theta, negative scales from
    /// 180, zero none); normalize divides by the profile's power so its mean
    /// intensity over the sphere is one.
    std::shared_ptr<const io::IesProfile> ies;
    std::string  iesFile;              ///< where the profile comes from (Hydra); the engine reads it into `ies`
    float        iesAngleScale = 0.0F;
    bool         iesNormalize = false;
    /// Instanced: `instanceCount` placements, 3 float4 rows each, before the
    /// light's own transform -- world::Instancing's rows, handed over as a
    /// buffer since this module sits below world. The table copies the
    /// record once per instance and a kernel places each copy.
    const gpu::Buffer* instanceRows = nullptr;
    uint32_t     instanceCount = 0;
    /// Under a shutter, when an instancer in the chain moves: the chain's
    /// rows at the samples bracketing it, and when those are. The copies are
    /// placed between them as `instanceRows` places them at the frame.
    const gpu::Buffer* instanceRowsStart = nullptr;
    const gpu::Buffer* instanceRowsEnd = nullptr;
    float        instanceTimeStart = 0.0F;
    float        instanceTimeEnd = 1.0F;
    /// Whether the path tracer places this light between shutter samples:
    /// the light itself moves, or the instancer chain above it does.
    [[nodiscard]] bool movesUnderShutter() const noexcept {
        return moves || (instanceRows != nullptr && instanceCount > 0 && instanceRowsStart != nullptr &&
                         instanceRowsEnd != nullptr);
    }
    /// Under a shutter, when the light moves: its transform at the samples
    /// bracketing it, and when those are (in the shutter's units). The
    /// record keeps `lightToWorld`, the frame's; the path tracer's samples
    /// place the light between these. Under an instancer, the copies take
    /// these as the prototype's own at the samples.
    bool         moves = false;
    render::Mat4 lightToWorldStart = render::Mat4::identity();
    render::Mat4 lightToWorldEnd = render::Mat4::identity();
    float        timeStart = 0.0F;
    float        timeEnd = 1.0F;
    float        temperature = 6500.0F;
    bool         enableTemperature = false;
    bool         normalize = false;
    bool         shadow = true;
    /// UsdLux ShadowAPI's other controls: `shadow:color` (black), and the
    /// distance and falloff zone the shadow reaches (both -1, unlimited).
    float        shadowColour[3] = {0.0F, 0.0F, 0.0F};
    float        shadowDistance = -1.0F;
    float        shadowFalloff = -1.0F;
    float        shadowFalloffGamma = 1.0F;
    float        coneAngle = 0.0F;     ///< shaping: the half angle; 0 or 180 means none
    float        coneSoftness = 0.0F;
    /// Which category this light lights, and which casts its shadows: the
    /// bit a prim must have for the light to reach it. kLightUnlinked: every
    /// prim, which is what a light with no collection means.
    uint32_t     lightCategory = 0xFFFFFFFFU;
    uint32_t     shadowCategory = 0xFFFFFFFFU;
    /// A dome's lat-long image, resolved. Empty: the light is its colour.
    std::string  texture;
    /// The colour space it is authored in (USD's `colorSpace`), as
    /// TextureStore reads a name. Empty: the file decides.
    std::string  textureColourSpace;
    /// The collections USD resolved into category names. Empty: unlinked,
    /// which reaches every prim. Whoever owns both lights and prims turns
    /// these into the bits below.
    std::string  lightLink;
    std::string  shadowLink;
    /// Filled in by whoever owns the texture store, before the table is set.
    uint32_t     textureId = 0xFFFFFFFFU;
    uint32_t     sampler = 0;
    /// The light group it belongs to (`athenea:lightGroup`, or RenderMan's
    /// `ri:light:lightGroup`); empty for none. Whoever renders the frame
    /// numbers the groups a frame asks for into `groupIndex`: 0 none, else
    /// 1 + the group's index, which a kernel accumulates the light's direct
    /// contribution under.
    std::string  group;
    uint32_t     groupIndex = 0;
};

/// What shaders/athenea/light/lights.slang reads.
struct LightRecord {
    uint32_t kind = 0;
    uint32_t flags = 0;
    float    sizeX = 0.0F;
    float    sizeY = 0.0F;
    float    colour[3] = {0.0F, 0.0F, 0.0F};
    float    exposure = 0.0F;
    float    temperature = 6500.0F;
    float    coneCos = -1.0F;
    float    coneSoftness = 0.0F;
    uint32_t texture = 0xFFFFFFFFU;   ///< a dome's image in the texture table; none: its colour alone
    uint32_t sampler = 0;
    uint32_t lightCategory = 0xFFFFFFFFU;    ///< the bit a prim needs for this light to light it
    uint32_t shadowCategory = 0xFFFFFFFFU;   ///< and for it to cast this light's shadow
    /// Its share of the frame's power, accumulated: what a sample searches to
    /// choose one light instead of visiting them all.
    float    cumulative = 0.0F;
    uint32_t ies = 0xFFFFFFFFU;       ///< its IES profile's row; none: no profile
    float    iesAngleScale = 0.0F;
    uint32_t pad0 = 0;
    uint32_t group = 0;   ///< 0: no light group; else 1 + its index among the frame's
    float    rows[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};   ///< light to world, rows of a 3x4
    /// UsdLux ShadowAPI: what a shadow is tinted (a non-physical control,
    /// as the spec says), how far from the light it reaches, and the zone
    /// over which it fades to nothing, with a gamma on the fade.
    float    shadowColour[3] = {0.0F, 0.0F, 0.0F};
    float    shadowDistance = -1.0F;    ///< -1: no limit
    float    shadowFalloff = -1.0F;     ///< -1: no fade
    float    shadowFalloffGamma = 1.0F;
    /// A dome with an image: where its distribution (shaders/athenea/light/
    /// dome_cdf.slang) starts in the values buffer. None: sampled around the
    /// surface, or no image at all.
    uint32_t cdf = 0xFFFFFFFFU;
    uint32_t pad2 = 0;
};

/// One IES profile on the device: where its angle lists and candela table
/// sit in the values buffer, and its power, which ies_prepare computes.
struct IesRecord {
    uint32_t verticalOffset = 0;
    uint32_t verticalCount = 0;
    uint32_t horizontalOffset = 0;
    uint32_t horizontalCount = 0;
    uint32_t candelaOffset = 0;
    uint32_t photometricType = 1;
    float    multiplier = 1.0F;
    float    power = 1.0F;   ///< mean intensity over the sphere, for normalize
};

/// LightRecord::flags
inline constexpr uint32_t kLightShadow = 1;
inline constexpr uint32_t kLightNormalize = 2;
inline constexpr uint32_t kLightTemperature = 4;
constexpr uint32_t kLightIesNormalize = 8;   ///< divide the IES intensity by the profile's power
/// A mesh light's cluster emits from both faces (shaders/athenea/light/mesh_lights.slang).
constexpr uint32_t kLightTwoSided = 16;

/// A light with no collection: it reaches every prim.
inline constexpr uint32_t kLightUnlinked = 0xFFFFFFFFU;

class LightTable {
public:
    /// The table needs the library for the kernel that accumulates each
    /// light's share of the frame's power on the device.
    [[nodiscard]] static Result<LightTable> create(gpu::ShaderLibrary& library);

    /// The texture table a dome's image lives in. With one, each dome whose
    /// image loaded gets the distribution it is importance sampled by (its
    /// record's `cdf`), built on the device at every `set`; without one, a
    /// dome is sampled around the surface. Not owned; null to stop.
    void setTextures(const material::TextureStore* textures) noexcept { textures_ = textures; }

    /// The widest mip level a dome's distribution is built from: a level is
    /// chosen at most this many texels across (dome_cdf.slang says why).
    static constexpr uint32_t kDomeCdfWidth = 1024;

    /// The frame's lights, uploaded. The buffer is remade when it must grow.
    /// `sceneRadius` is how far the scene reaches, in its own units: a dome
    /// or a sun spreads its light over all of it, so its power, set against
    /// an area light's, is its radiance over the scene's cross-section.
    [[nodiscard]] Result<void> set(std::span<const Light> lights, float sceneRadius = 1.0F);

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    /// A number that changes whenever `set` was handed lights that differ
    /// from the last ones (as bytes), and on every frame where lights are
    /// placed or moved on the device. Never 0.
    [[nodiscard]] uint64_t revision() const noexcept { return revision_; }
    [[nodiscard]] bool     anyShadow() const noexcept { return shadows_; }
    /// Whether any of them is a dome, which a frame paints where it drew nothing.
    [[nodiscard]] bool     anyDome() const noexcept { return domes_; }
    [[nodiscard]] const gpu::Buffer& records() const noexcept { return records_; }

    /// `lights` and `lightCount`, by name; and the light BVH's `lightNodes`,
    /// `lightTreeNodes` and `lightUnboundedCount`.
    void bind(rhi::ShaderCursor cursor) const;
    /// Whether the frame's lights have a tree to choose from: any bounded
    /// light at all. A frame of only domes and suns chooses by power.
    [[nodiscard]] bool hasBvh() const noexcept { return treeNodes_ > 0; }
    /// How far the scene reaches, as `set` was last told.
    [[nodiscard]] float sceneRadius() const noexcept { return lastRadius_; }
    /// The tree's nodes live in the IES values buffer, sixteen floats each
    /// from `nodeBase`: a kernel on Metal binds thirty-one buffers at most.
    [[nodiscard]] const gpu::Buffer& nodeValues() const noexcept { return iesValues_; }
    [[nodiscard]] uint32_t nodeBase() const noexcept { return nodeBase_; }
    [[nodiscard]] uint32_t treeNodes() const noexcept { return treeNodes_; }
    [[nodiscard]] uint32_t unboundedCount() const noexcept { return unbounded_; }

    /// The record a light becomes, for tests and for the table itself.
    [[nodiscard]] static LightRecord recordOf(const Light& light);

    /// THE MESH LIGHTS' REGION (technique::MeshLights): the first `words`
    /// floats of the light words buffer, which the device owns and writes.
    /// It sits in front of the IES values and the trees so that every kernel
    /// that binds the lights already binds it, and no kernel at Metal's
    /// thirty-one buffers takes one more. Asked for before `set`, which
    /// grows the buffer: the region keeps what it holds while it keeps its
    /// size, and `meshGeneration` counts the times it was made anew (empty).
    void reserveMesh(uint32_t words) noexcept { meshWanted_ = words; }
    [[nodiscard]] uint32_t meshWords() const noexcept { return meshWords_; }
    [[nodiscard]] uint64_t meshGeneration() const noexcept { return meshGeneration_; }
    /// The light words buffer, region first: what MeshLights' kernels write.
    [[nodiscard]] const gpu::Buffer& words() const noexcept { return iesValues_; }

private:
    uint64_t                 revision_ = 1;
    std::vector<LightRecord> lastRecords_;
    std::vector<float>       lastValues_;
    float                    lastRadius_ = -1.0F;
    gpu::Device* device_ = nullptr;
    gpu::Buffer  records_;
    std::optional<gpu::ComputeKernel> prefix_;   ///< light_prefix: each light's cumulative share, on the device
    std::optional<gpu::ComputeKernel> iesPrepare_;   ///< ies_prepare: each profile's power
    std::optional<gpu::ComputeKernel> instancesMotion_;   ///< light_instances: a moving instanced light's samples
    std::optional<gpu::ComputeKernel> instances_;    ///< light_instances: an instanced light's placements
    std::optional<gpu::ComputeKernel> cdfRows_;      ///< dome_cdf: each row's conditional
    std::optional<gpu::ComputeKernel> cdfMarginal_;  ///< dome_cdf: the marginal over the rows
    const material::TextureStore*     textures_ = nullptr;
    gpu::Buffer  iesRecords_;
    gpu::Buffer  iesValues_;
    /// The light BVH (light_bvh.slang): built after the prefix, from the
    /// bounded lights, with the compute LBVH's own hierarchy and refit
    /// kernels; the unbounded lights follow the tree in the same buffer.
    std::optional<gpu::ComputeKernel> bvhLeaves_, bvhPack_, bvhParents_, bvhSettle_, bvhUnbounded_, bvhLeafIndices_;
    std::optional<gpu::ComputeKernel> hierarchy_, refit_, countNonzero_, boundsChunks_, boundsReduce_;
    std::optional<gpu::RadixSort>     sort_;
    uint32_t     nodeBase_ = 0;
    uint32_t     motionBase_ = 0;     ///< in iesValues: 26 floats a record (rows at both samples, their times); 0: none moves
    bool         anyMoves_ = false;
    uint32_t     treeNodes_ = 0;
    uint32_t     unbounded_ = 0;
    [[nodiscard]] Result<void> buildBvh(const std::vector<uint32_t>& bounded, const std::vector<uint32_t>& unbounded);
    uint32_t     iesCount_ = 0;
    uint32_t     meshWanted_ = 0;      ///< reserveMesh's
    uint32_t     meshWords_ = 0;       ///< the region the buffer holds now
    uint64_t     meshGeneration_ = 1;
    [[nodiscard]] Result<void> uploadWords(const std::vector<float>& head);
    uint32_t     count_ = 0;
    uint32_t     capacity_ = 0;
    bool         shadows_ = false;
    bool         domes_ = false;
};

}   // namespace athenea::light
