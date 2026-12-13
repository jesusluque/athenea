// Copyright (c) 2026 jesus luque.
//
// mesh2splat's conversion, as an AOFX effect: a textured mesh in, gaussian
// splats out. The algorithm is mesh2splat's (Electronic Arts; BSD 3-Clause
// with a clause on EA's marks -- the notice and the licence are at the head of
// mesh2splat.slang, the file derived from it, and in THIRD_PARTY_NOTICES.md);
// this file is the declaration and the plumbing.
//
// WHY A MESH ARRIVES AS A PICTURE
//
// An AOFX effect is handed images and gives one back. That is the contract,
// and a mesh is not an image -- so the host packs the triangles into one:
// six float4 entries a triangle, `(position, u)` and `(normal, v)` for each of
// its three corners, laid out row by row. The gaussians leave the same way, as
// records in the engine's own encoding, four entries each and six where the
// PBR channels are asked for. What the host cannot know beforehand is how many
// there will be, so it gives a budget (`maxSplats`) and this effect attaches
// the count it actually wrote.
//
// Nothing here knows about USD, the engine, or where the mesh came from. The
// host reads the stage, and this runs on whatever device the machine has.
#include <aofx/Effect.h>
#include <aofx/Entry.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "aofx_kernels_mesh2splat.h"

namespace {

/// Must match `M2sParams` in mesh2splat.slang exactly.
struct Mesh2SplatUniforms {
    uint32_t triangles = 0;
    uint32_t meshWidth = 0;
    uint32_t meshStride = 0;
    uint32_t recordPixels = 4;

    uint32_t dstWidth = 0;
    uint32_t dstHeight = 0;
    uint32_t dstStride = 0;
    uint32_t maxSplats = 0;

    float boundsMin[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float boundsExtent[4] = {1.0F, 1.0F, 1.0F, 1.0F};

    uint32_t resolution = 512;
    uint32_t maxCells = 1u << 16;
    float    sigmaX = 0.65F;
    float    sigmaY = 0.65F;

    float    flatness = 0.1F;
    float    opacity = 1.0F;
    float    transmission = 0.0F;
    uint32_t useNormalMap = 0;

    float materialColour[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    float transmissionColour[4] = {1.0F, 1.0F, 1.0F, 1.0F};

    uint32_t countWidth = 1;
    float    metallic = 0.0F;
    float    roughness = 0.5F;
    uint32_t countStride = 1;

    uint32_t hasAlbedo = 0;
    uint32_t albedoWidth = 0;
    uint32_t albedoHeight = 0;
    uint32_t albedoStride = 0;

    uint32_t hasNormal = 0;
    uint32_t normalWidth = 0;
    uint32_t normalHeight = 0;
    uint32_t normalStride = 0;

    uint32_t hasMetallicRoughness = 0;
    uint32_t mrWidth = 0;
    uint32_t mrHeight = 0;
    uint32_t mrStride = 0;

    uint32_t hasInfluences = 0;
    /// 0 none, else the channel the cut-out is read from: 1 r, 2 g, 3 b, 4 a.
    uint32_t opacityChannel = 0;
    uint32_t opacityWidth = 0;
    uint32_t opacityHeight = 0;

    uint32_t opacityStride = 0;
    float    opacityCut = 0.5F;
    /// A second set of texture coordinates (the Texcoord2 clip), and which
    /// maps read by it rather than by the mesh clip's own.
    uint32_t hasUv2 = 0;
    uint32_t albedoUv2 = 0;

    uint32_t normalUv2 = 0;
    uint32_t mrUv2 = 0;
    uint32_t opacityUv2 = 0;
    /// Triangles before this are an earlier slice's: a mesh whose gaussians
    /// do not fit one run's picture is converted in slices, in its own order.
    uint32_t firstTriangle = 0;

    /// The cell bounded in world units (0: no bound), and whether every
    /// triangle's cell is measured against the box's longest side.
    float    cellMin = 0.0F;
    float    cellMax = 0.0F;
    uint32_t cellByLongest = 0;
    /// What a fully transmitting material still stops, 1 keeping all of it.
    float    glassOpacity = 1.0F;

    /// A height along the normal: the Displacement clip read on this channel
    /// (1 r, 2 g, 3 b, 4 a; 0 no map, the bias alone), as `texel * scale +
    /// bias` in world units.
    uint32_t displaceChannel = 0;
    uint32_t displaceWidth = 0;
    uint32_t displaceHeight = 0;
    uint32_t displaceStride = 0;

    float    displaceScale = 1.0F;
    float    displaceBias = 0.0F;
    /// 0: no displacement. Otherwise the most gaussians a cell is split into
    /// along each of its two axes where the relief stretches it.
    uint32_t displaceRefine = 0;
    uint32_t displaceUv2 = 0;

    /// 0: a gaussian a cell. Otherwise how far the maps may move across a
    /// block of cells for the block to be one gaussian, and the largest block
    /// (2^levels cells a side).
    float    simplify = 0.0F;
    uint32_t simplifyLevels = 3;
    /// 1: the cut-out is a threshold (UsdPreviewSurface's `opacityThreshold`,
    /// glTF's MASK), and what it keeps is whole rather than its value.
    uint32_t opacityBinary = 0;
    /// 1: `opacity`, the mask and `glassOpacity` are the surface's coverage,
    /// and each gaussian takes what one of the stack over a point needs for
    /// it; 0: each gaussian's own opacity, as before.
    uint32_t coverage = 1;

    /// What the surface gives off: the Emission clip, where there is one,
    /// times `emissionColour`, written in a record entry of its own.
    uint32_t hasEmission = 0;
    uint32_t emissionWidth = 0;
    uint32_t emissionHeight = 0;
    uint32_t emissionStride = 0;

    float    emissionColour[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    /// 0: not written. Otherwise the entry of a record it goes in: the last.
    uint32_t emissionEntry = 0;
    /// 0: the clip's rgb; else one channel as grey, 1 r, 2 g, 3 b, 4 a.
    uint32_t emissionChannel = 0;
    uint32_t emissionUv2 = 0;
    uint32_t emissionPad = 0;

    /// 1: the glass is a sheet, and covers what it reflects at `ior` rather
    /// than `glassOpacity`.
    uint32_t thinWall = 0;
    float    ior = 1.5F;
    /// The material's own coverage (its constant opacity), multiplied into
    /// `opacity`: the user's and the material's are two numbers.
    float    materialOpacity = 1.0F;
    uint32_t coveragePad = 0;

    /// WHAT THE MATERIAL LAYERS OVER ITS BASE (proposal 026), written in
    /// three entries of their own after everything else: (specular colour,
    /// weight), (coat weight, roughness, index, the specular's index), (sheen
    /// colour, roughness). Constants of the material.
    float    specular[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    float    coat[4] = {0.0F, 0.0F, 1.5F, 1.5F};
    float    sheen[4] = {0.0F, 0.0F, 0.0F, 0.3F};
    /// 0: not written. Otherwise the first of the four entries.
    uint32_t lobesEntry = 0;
    /// The coat's darkening (OpenPBR `coat_darkening`), in the fourth entry.
    float    coatDarkening = 0.0F;
    /// How much the surface's turn across a gaussian widens its roughness
    /// (m2sSpread); 0 leaves the material's.
    float    normalSpread = 0.0F;
    /// 0: not written. Otherwise the entry, after all the others, of the
    /// surface's shape operator in the gaussian's own two axes (m2sShape).
    uint32_t curvatureEntry = 0;

    /// MAPS ON THE LAYERS (task TX): up to three clips, Layer0..2, each read
    /// for one input in place of its constant -- `layerTarget` 1 specular
    /// weight, 2 specular colour, 3 coat weight, 4 coat roughness, 5 sheen
    /// colour, 6 sheen weight, 7 sheen roughness, 0 none -- on `layerChannel`
    /// (0 rgb, 1..4 one channel), by the second coordinates where
    /// `layerUv2`. The fourth of each is unused.
    uint32_t layerTarget[4] = {0, 0, 0, 0};
    uint32_t layerChannel[4] = {0, 0, 0, 0};
    uint32_t layerUv2[4] = {0, 0, 0, 0};
    uint32_t layerWidth[4] = {0, 0, 0, 0};
    uint32_t layerHeight[4] = {0, 0, 0, 0};
    uint32_t layerStride[4] = {0, 0, 0, 0};
    /// The sheen's weight alone, for a map on its colour or on its weight;
    /// then its colour alone.
    float    sheenWeight = 0.0F;
    float    sheenColourAlone[3] = {0.0F, 0.0F, 0.0F};

    /// WHERE THE SURFACE STOPS OR FOLDS (m2sHoldEdges): the Edges clip is
    /// there, and how many of its sizes a gaussian may reach across a hard
    /// edge of its triangle.
    uint32_t hasEdges = 0;
    float    edgeReach = 1.5F;
    /// 0: not written. Otherwise the entry, after all the others, of where on
    /// its source the gaussian stands (m2sWrite): its triangle, its cell in
    /// that triangle's grid and its rank among the triangle's gaussians.
    uint32_t sourceEntry = 0;
    /// The share of triangles smaller than a cell that keep their one
    /// gaussian (m2sFloorKept): 1 all of them.
    float    floorKeep = 1.0F;

    /// WHAT THE SURFACE ASKS OF THE DENSITY (m2sMeasure): 1 measures, after
    /// the count, how the triangles turn under a cell and how fine and busy
    /// the albedo is there, and attaches it as `measures`.
    uint32_t measure = 0;
    /// The albedo's spread across a cell, in the root of its luminance, that
    /// counts as detail.
    float    detailFloor = 0.02F;
    uint32_t measurePad[2] = {0, 0};

    /// FIBRES (m2sFibreEmit): the triangles are a curve's segments.
    uint32_t fibre = 0;
    uint32_t fibrePerSegment = 2;
    float    fibreAxial = 0.75F;
    float    fibreOpacity = 1.0F;
    float    fibreScale = 1.0F;
    uint32_t fibrePad[3] = {0, 0, 0};
};
static_assert(sizeof(Mesh2SplatUniforms) == 608, "must match M2sParams exactly");

/// The counters' words and where the measures lie in them: must match
/// `kCounterWords`, `kCurvatureAt` and the rest in mesh2splat.slang.
constexpr uint32_t kCounterWords = 64;
constexpr uint32_t kMeasuresAt = 8;
constexpr uint32_t kMeasureWords = 50;   // two histograms of 24, then two sums

class Mesh2Splat final : public aofx::Effect {
public:
    void describe(aofx::EffectDesc& into) override {
        into.identifier = "rt.sparrow.aofx.mesh2splat";
        into.label = "Mesh to Splats";
        into.grouping = "Convert";
        into.description =
            "Turns a textured mesh into 3D gaussian splats: a gaussian per texel of the "
            "triangle's own projection, as wide as that texel is in the world. Based on "
            "mesh2splat (Electronic Arts, BSD-3-Clause+).";

        // The mesh is a picture of numbers, not a picture: the host packs it,
        // and nothing upstream of this node should be asked to show it.
        const auto clip = [&into](const char* name, const char* label, bool optional) {
            aofx::ClipDesc desc;
            desc.name = name;
            desc.label = label;
            desc.optional = optional;
            into.inputs.push_back(desc);
        };
        clip("Mesh", "Mesh", false);
        clip("Albedo", "Albedo", true);
        clip("Normal", "Normal map", true);
        clip("MetallicRoughness", "Metallic-roughness", true);
        // A cut-out, not a transmission: where it reads below the cut there is
        // no surface, so no gaussian is counted and none is written.
        clip("Opacity", "Opacity cut-out", true);
        // Not a picture of colour: the joints each corner of each triangle is
        // carried by, laid out exactly as the Mesh clip is.
        clip("Influences", "Joint influences", true);
        // A mesh with two sets of texture coordinates: the first rides in the
        // Mesh clip, this is the second, laid out exactly as the Mesh clip is,
        // and `albedoUv2`, `normalUv2`, `mrUv2` and `opacityUv2` say which
        // maps are read by it.
        clip("Texcoord2", "Second texture coordinates", true);
        // A height map: each gaussian stands off the surface by what it reads
        // there, along the normal, and turns with the relief.
        clip("Displacement", "Displacement height", true);
        // What the surface gives off by itself: multiplied into
        // `emissionColour`, its rgb or one channel of it (`emissionChannel`).
        clip("Emission", "Emission", true);
        // Maps on the layers over the base (task TX): what each stands for is
        // the `layer<k>Target` parameter.
        clip("Layer0", "Layer map 0", true);
        clip("Layer1", "Layer map 1", true);
        clip("Layer2", "Layer map 2", true);
        // Which edges of each triangle are hard -- open, folded, or shared by
        // more than two -- laid out exactly as the Mesh clip is, the three
        // bits as a number in each triangle's first entry. A gaussian reaches
        // across a hard edge no further than `edgeReach` of its size.
        clip("Edges", "Hard edges", true);

        aofx::ParamDesc opacityChannel;
        opacityChannel.name = "opacityChannel";
        opacityChannel.label = "Cut-out channel";
        opacityChannel.hint =
            "Which channel of the opacity clip holds the cut-out: 1 red, 2 green, 3 blue, 4 "
            "alpha. A feather atlas is usually the alpha of a map that holds something else.";
        opacityChannel.type = aofx::ParamType::Integer;
        opacityChannel.defaults = {4.0};
        opacityChannel.hardMin = {1.0};
        opacityChannel.hardMax = {4.0};
        into.params.push_back(opacityChannel);

        aofx::ParamDesc opacityCut;
        opacityCut.name = "opacityCut";
        opacityCut.label = "Cut at";
        opacityCut.hint =
            "Below this the surface is not there. A cut-out is not a transmission: a gaussian "
            "under the cut is not written at all, so the budget goes to the surface that exists.";
        opacityCut.type = aofx::ParamType::Double;
        opacityCut.defaults = {0.5};
        opacityCut.hardMin = {0.0};
        opacityCut.hardMax = {1.0};
        into.params.push_back(opacityCut);

        aofx::ParamDesc opacityBinary;
        opacityBinary.name = "opacityBinary";
        opacityBinary.label = "Cut-out is a threshold";
        opacityBinary.hint =
            "Where the cut is the material's own threshold (UsdPreviewSurface's opacityThreshold, "
            "glTF's MASK), what it keeps is the whole surface rather than the value it read.";
        opacityBinary.type = aofx::ParamType::Boolean;
        opacityBinary.defaults = {0.0};
        into.params.push_back(opacityBinary);

        aofx::ParamDesc coverage;
        coverage.name = "coverage";
        coverage.label = "Opacity is coverage";
        coverage.hint =
            "Opacity, the cut-out's value and the glass opacity say how much of what stands behind "
            "the surface it covers, and each gaussian takes what one of the several over a point "
            "needs for that. Off, they are each gaussian's own opacity, and a surface of overlapping "
            "gaussians covers far more than they say: a mask of 0.5 covered 96%.";
        coverage.type = aofx::ParamType::Boolean;
        coverage.defaults = {1.0};
        into.params.push_back(coverage);

        aofx::ParamDesc thinWall;
        thinWall.name = "thinWall";
        thinWall.label = "Thin wall";
        thinWall.hint =
            "The glass is a sheet: it sends what it does not reflect straight on, so it covers only what "
            "it reflects head on at its index, 2R/(1+R), instead of the glass opacity.";
        thinWall.type = aofx::ParamType::Boolean;
        thinWall.defaults = {0.0};
        into.params.push_back(thinWall);

        aofx::ParamDesc ior;
        ior.name = "ior";
        ior.label = "Index";
        ior.hint = "The thin wall's index of refraction.";
        ior.type = aofx::ParamType::Double;
        ior.defaults = {1.5};
        ior.hardMin = {1.0};
        into.params.push_back(ior);

        aofx::ParamDesc materialOpacity;
        materialOpacity.name = "materialOpacity";
        materialOpacity.label = "Material opacity";
        materialOpacity.hint = "The material's own constant coverage, multiplied into the opacity.";
        materialOpacity.type = aofx::ParamType::Double;
        materialOpacity.defaults = {1.0};
        materialOpacity.hardMin = {0.0};
        materialOpacity.hardMax = {1.0};
        into.params.push_back(materialOpacity);

        aofx::ParamDesc triangles;
        triangles.name = "triangles";
        triangles.label = "Triangles";
        triangles.hint = "How many triangles the mesh image holds.";
        triangles.type = aofx::ParamType::Integer;
        triangles.defaults = {0.0};
        triangles.hardMin = {0.0};
        triangles.hardMax = {1.0e9};
        into.params.push_back(triangles);

        aofx::ParamDesc resolution;
        resolution.name = "resolution";
        resolution.label = "Resolution";
        resolution.hint =
            "Cells across the longest side of the box the density is measured over -- the model's, "
            "or the mesh's own where the host attaches it. This is the density: it is the resolution "
            "mesh2splat renders the projected triangles at, and a gaussian stands on every cell "
            "one covers.";
        resolution.type = aofx::ParamType::Integer;
        resolution.defaults = {512.0};
        resolution.hardMin = {1.0};
        resolution.hardMax = {65536.0};
        resolution.displayMin = {32.0};
        resolution.displayMax = {4096.0};
        into.params.push_back(resolution);

        aofx::ParamDesc maxSplats;
        maxSplats.name = "maxSplats";
        maxSplats.label = "Most splats";
        maxSplats.hint =
            "The budget. Past it nothing more is written and the count says how many were "
            "wanted, so a second run can be given room.";
        maxSplats.type = aofx::ParamType::Integer;
        maxSplats.defaults = {1000000.0};
        maxSplats.hardMin = {1.0};
        into.params.push_back(maxSplats);

        aofx::ParamDesc sigma;
        sigma.name = "sigma";
        sigma.label = "Sigma";
        sigma.hint = "How wide a gaussian is against its texel. 0.65 is mesh2splat's.";
        sigma.type = aofx::ParamType::Double;
        sigma.dimension = 2;
        sigma.defaults = {0.65, 0.65};
        sigma.hardMin = {0.001};
        sigma.hardMax = {4.0};
        into.params.push_back(sigma);

        aofx::ParamDesc flatness;
        flatness.name = "flatness";
        flatness.label = "Thickness";
        flatness.hint = "The third size, as a fraction of the smaller of the other two. A length instead of a fraction makes how thin a gaussian is depend on how big the model is, and a ray tracer sees a ghost where a rasteriser sees a surface.";
        flatness.type = aofx::ParamType::Double;
        flatness.defaults = {0.1};
        flatness.hardMin = {0.0};
        into.params.push_back(flatness);

        aofx::ParamDesc opacity;
        opacity.name = "opacity";
        opacity.label = "Opacity";
        opacity.type = aofx::ParamType::Double;
        opacity.defaults = {1.0};
        opacity.hardMin = {0.0};
        opacity.hardMax = {1.0};
        into.params.push_back(opacity);

        aofx::ParamDesc colour;
        colour.name = "materialColour";
        colour.label = "Colour";
        colour.hint = "Multiplied into the albedo, as their material factor is.";
        colour.type = aofx::ParamType::Colour;
        colour.dimension = 3;
        colour.defaults = {1.0, 1.0, 1.0};
        into.params.push_back(colour);

        aofx::ParamDesc transmission;
        transmission.name = "transmission";
        transmission.label = "Transmission";
        transmission.hint =
            "What the material lets through, which a gaussian cannot: it keeps 1 - this much "
            "opacity and takes the transmission colour. Not part of mesh2splat.";
        transmission.type = aofx::ParamType::Double;
        transmission.defaults = {0.0};
        transmission.hardMin = {0.0};
        transmission.hardMax = {1.0};
        into.params.push_back(transmission);

        aofx::ParamDesc glass;
        glass.name = "glassOpacity";
        glass.label = "Glass Opacity";
        glass.hint =
            "What a fully transmitting material still covers, scaled by how much it transmits: 1 "
            "keeps the surface whole, which is what a gaussian did before this existed, and low "
            "is a window you can see through. A translucent material is not a transparent one, "
            "so the default keeps everything and the caller says otherwise.";
        glass.type = aofx::ParamType::Double;
        glass.defaults = {1.0};
        glass.hardMin = {0.0};
        glass.hardMax = {1.0};
        into.params.push_back(glass);

        aofx::ParamDesc spread;
        spread.name = "normalSpread";
        spread.label = "Normal Spread";
        spread.hint =
            "How much the turn of the surface under a gaussian widens its roughness and its coat's: "
            "a gaussian has one normal, and a reflection off a strip of chrome it spans turns with "
            "the surface. 0 keeps the material's roughness; 1 adds the normals' spread across the "
            "gaussian's width as slope variance (Toksvig).";
        spread.type = aofx::ParamType::Double;
        spread.defaults = {0.0};
        spread.hardMin = {0.0};
        spread.hardMax = {4.0};
        into.params.push_back(spread);

        aofx::ParamDesc reach;
        reach.name = "edgeReach";
        reach.label = "Edge reach";
        reach.hint =
            "With the Edges clip: a gaussian's size square to a hard edge of its triangle is held to "
            "its distance from that edge over this, so a part narrower than a cell -- a flange folded "
            "into a panel gap -- does not stand out over the surface beside it. 0 holds nothing.";
        reach.type = aofx::ParamType::Double;
        reach.defaults = {1.5};
        reach.hardMin = {0.0};
        reach.hardMax = {8.0};
        into.params.push_back(reach);

        aofx::ParamDesc floorKeep;
        floorKeep.name = "floorKeep";
        floorKeep.label = "Sub-cell triangles kept";
        floorKeep.hint =
            "A triangle no cell centre falls in is written as one gaussian at its middle. This is the share "
            "of those that are, chosen by a hash of the triangle, so a budget smaller than the count thins "
            "the whole mesh instead of keeping its first triangles. 1 keeps all of them.";
        floorKeep.type = aofx::ParamType::Double;
        floorKeep.defaults = {1.0};
        floorKeep.hardMin = {0.0};
        floorKeep.hardMax = {1.0};
        into.params.push_back(floorKeep);

        // FIBRES: the Mesh input is a curve's segments, (a, b, b) a triangle,
        // the widths in Texcoord2's first channel, and each segment becomes a
        // chain of gaussians along it (proposal 106).
        const auto fibreParam = [&into](const char* name, const char* label, const char* hint,
                                        aofx::ParamType type, double value, double lo, double hi) {
            aofx::ParamDesc d;
            d.name = name;
            d.label = label;
            d.hint = hint;
            d.type = type;
            d.defaults = {value};
            d.hardMin = {lo};
            d.hardMax = {hi};
            into.params.push_back(d);
        };
        fibreParam("fibre", "Fibres",
                   "The triangles are curve segments (a, b, b), their widths in Texcoord2's first channel: "
                   "each becomes a chain of gaussians along it, its first axis on the tangent.",
                   aofx::ParamType::Boolean, 0.0, 0.0, 1.0);
        fibreParam("fibrePerSegment", "Fibre gaussians a segment", "Evenly spaced along it.",
                   aofx::ParamType::Integer, 2.0, 1.0, 8.0);
        fibreParam("fibreAxial", "Fibre sigma along",
                   "A fibre gaussian's deviation along the strand, over the spacing between them: 0.5 for one "
                   "a segment, 0.75 for two (neighbours at opacity 1 meet at 0.96).",
                   aofx::ParamType::Double, 0.75, 0.05, 4.0);
        fibreParam("fibreOpacity", "Fibre opacity",
                   "A fibre gaussian's peak opacity o. Its deviation across is width / (o sqrt(2 pi)), so the "
                   "integral of its alpha across the strand is the strand's width whatever o is.",
                   aofx::ParamType::Double, 1.0, 0.01, 1.0);
        fibreParam("fibreScale", "Fibre width unit", "The widths' unit in the world.",
                   aofx::ParamType::Double, 1.0, 0.0, 1.0e6);

        aofx::ParamDesc curved;
        curved.name = "writeCurvature";
        curved.label = "Write curvature";
        curved.hint =
            "One entry more a record, after everything else: how the surface's normal turns across the "
            "gaussian, as the shape operator in its own two axes (uu, uv, vv, 0), from the corners' normals.";
        curved.type = aofx::ParamType::Boolean;
        curved.defaults = {0.0};
        into.params.push_back(curved);

        aofx::ParamDesc sourced;
        sourced.name = "writeSource";
        sourced.label = "Write source";
        sourced.hint =
            "One entry more a record, the very last: where on the mesh the gaussian stands -- its triangle, "
            "its cell (i, j) in that triangle's walk and its rank among the triangle's gaussians, as the bits "
            "of four unsigned integers -- so a host can relate it to the surface and order the cloud by it.";
        sourced.type = aofx::ParamType::Boolean;
        sourced.defaults = {0.0};
        into.params.push_back(sourced);

        aofx::ParamDesc measure;
        measure.name = "measure";
        measure.label = "Measure the surface";
        measure.hint =
            "Attach, as 'measures', what the surface asks of the density: how far the normal turns across "
            "one cell (a histogram by area, in half octaves) and, where an albedo map moves across a cell, "
            "how big its texel is against the cell (the same), then the area measured and the area "
            "whose albedo moves. Fifty numbers; the host decides the cell from them.";
        measure.type = aofx::ParamType::Boolean;
        measure.defaults = {0.0};
        into.params.push_back(measure);

        aofx::ParamDesc detailFloor;
        detailFloor.name = "detailFloor";
        detailFloor.label = "Detail floor";
        detailFloor.hint =
            "How much the albedo's brightness (the root of its luminance) must spread across one cell "
            "for the measure to count it as detail.";
        detailFloor.type = aofx::ParamType::Double;
        detailFloor.defaults = {0.02};
        detailFloor.hardMin = {0.0};
        detailFloor.hardMax = {1.0};
        into.params.push_back(detailFloor);

        aofx::ParamDesc metallic;
        metallic.name = "metallic";
        metallic.label = "Metallic";
        metallic.hint =
            "What the material is worth on its own, multiplied into the map where there is one, as "
            "glTF multiplies its factors.";
        metallic.type = aofx::ParamType::Double;
        metallic.defaults = {0.0};
        metallic.hardMin = {0.0};
        metallic.hardMax = {1.0};
        into.params.push_back(metallic);

        aofx::ParamDesc roughness;
        roughness.name = "roughness";
        roughness.label = "Roughness";
        roughness.hint = "The same, for how rough the surface is. A gaussian with none is plastic.";
        roughness.type = aofx::ParamType::Double;
        roughness.defaults = {0.5};
        roughness.hardMin = {0.0};
        roughness.hardMax = {1.0};
        into.params.push_back(roughness);

        aofx::ParamDesc tint;
        tint.name = "transmissionColour";
        tint.label = "Transmission colour";
        tint.type = aofx::ParamType::Colour;
        tint.dimension = 3;
        tint.defaults = {1.0, 1.0, 1.0};
        into.params.push_back(tint);

        aofx::ParamDesc tintsBase;
        tintsBase.name = "transmissionTintsBase";
        tintsBase.label = "Transmission takes the base colour";
        tintsBase.hint =
            "How much of the material's colour what it transmits keeps, times the transmission colour: 1, "
            "as glTF tints its transmission by the base colour; 0, as OpenPBR and standard_surface, whose "
            "transmission takes its own colour alone.";
        tintsBase.type = aofx::ParamType::Double;
        tintsBase.defaults = {1.0};
        tintsBase.hardMin = {0.0};
        tintsBase.hardMax = {1.0};
        into.params.push_back(tintsBase);

        aofx::ParamDesc useNormalMap;
        useNormalMap.name = "useNormalMap";
        useNormalMap.label = "Turn by the normal map";
        useNormalMap.hint =
            "Orient each gaussian by the sampled normal rather than the surface's own. Off, the "
            "map is still carried in the PBR channels.";
        useNormalMap.type = aofx::ParamType::Boolean;
        useNormalMap.defaults = {0.0};
        into.params.push_back(useNormalMap);

        aofx::ParamDesc pbr;
        pbr.name = "writePbr";
        pbr.label = "Write PBR channels";
        pbr.hint =
            "Six entries a record instead of four: the shading normal, metallic, roughness and "
            "the texture coordinate travel with every gaussian.";
        pbr.type = aofx::ParamType::Boolean;
        pbr.defaults = {1.0};
        into.params.push_back(pbr);

        aofx::ParamDesc joints;
        joints.name = "writeInfluences";
        joints.label = "Write joint influences";
        joints.hint =
            "Three entries more a record: the four joints the gaussian is carried by and how much, "
            "blended from the corners of its triangle, and how those weights change across it "
            "(three joints' gradients along its two axes, as halves; the fourth's is minus their "
            "sum). What a cloud a skeleton deforms needs, and it wants the Influences clip and the "
            "PBR entries with it.";
        joints.type = aofx::ParamType::Boolean;
        joints.defaults = {0.0};
        into.params.push_back(joints);

        // Which maps read by the second set of coordinates (the Texcoord2
        // clip) rather than by the Mesh clip's own.
        for (const char* name : {"albedoUv2", "normalUv2", "mrUv2", "opacityUv2", "displaceUv2", "emissionUv2"}) {
            aofx::ParamDesc bySecond;
            bySecond.name = name;
            bySecond.label = std::string(name) + ": read by the second coordinates";
            bySecond.hint = "The map is sampled by the Texcoord2 clip's coordinates, not the Mesh clip's.";
            bySecond.type = aofx::ParamType::Boolean;
            bySecond.defaults = {0.0};
            into.params.push_back(bySecond);
        }

        // THE LIGHT IT GIVES OFF. Additive, as the ABI asks: a host that sends
        // none of these gets records exactly as before.
        aofx::ParamDesc emission;
        emission.name = "writeEmission";
        emission.label = "Write emission";
        emission.hint =
            "One entry more a record, the last: the linear radiance the surface gives off there "
            "(emissionColour, times the Emission clip where there is one).";
        emission.type = aofx::ParamType::Boolean;
        emission.defaults = {0.0};
        into.params.push_back(emission);

        aofx::ParamDesc emissionColour;
        emissionColour.name = "emissionColour";
        emissionColour.label = "Emission";
        emissionColour.hint =
            "What the material gives off, linear and unbounded: its colour times its weight. "
            "Multiplied into the Emission clip where there is one.";
        emissionColour.type = aofx::ParamType::Colour;
        emissionColour.dimension = 3;
        emissionColour.defaults = {0.0, 0.0, 0.0};
        into.params.push_back(emissionColour);

        aofx::ParamDesc emissionChannel;
        emissionChannel.name = "emissionChannel";
        emissionChannel.label = "Emission channel";
        emissionChannel.hint =
            "0 reads the Emission clip's colour; 1 red, 2 green, 3 blue, 4 alpha read that channel "
            "as grey -- a map on the emission's weight rather than its colour.";
        emissionChannel.type = aofx::ParamType::Integer;
        emissionChannel.defaults = {0.0};
        emissionChannel.hardMin = {0.0};
        emissionChannel.hardMax = {4.0};
        into.params.push_back(emissionChannel);

        // WHAT THE MATERIAL LAYERS OVER ITS BASE. Additive, as the ABI asks: a
        // host that sends none of these gets records exactly as before.
        const auto boolean = [&into](const char* name, const char* label, const char* hint) {
            aofx::ParamDesc d;
            d.name = name;
            d.label = label;
            d.hint = hint;
            d.type = aofx::ParamType::Boolean;
            d.defaults = {0.0};
            into.params.push_back(d);
        };
        const auto scalar = [&into](const char* name, const char* label, const char* hint, double value,
                                    double low, double high) {
            aofx::ParamDesc d;
            d.name = name;
            d.label = label;
            d.hint = hint;
            d.type = aofx::ParamType::Double;
            d.defaults = {value};
            d.hardMin = {low};
            d.hardMax = {high};
            into.params.push_back(d);
        };
        const auto rgb = [&into](const char* name, const char* label, const char* hint, double value) {
            aofx::ParamDesc d;
            d.name = name;
            d.label = label;
            d.hint = hint;
            d.type = aofx::ParamType::Colour;
            d.dimension = 3;
            d.defaults = {value, value, value};
            into.params.push_back(d);
        };
        boolean("writeLobes", "Write specular, coat and sheen",
                "Four entries more a record, after everything else: (specularColour, specularWeight), "
                "(coatWeight, coatRoughness, coatIor, specularIor), (sheenColour, sheenRoughness), "
                "(coatDarkening, 0, 0, 0).");
        scalar("specularWeight", "Specular weight", "How much of the dielectric reflection is kept.", 1.0, 0.0, 1.0);
        rgb("specularColour", "Specular colour", "The dielectric reflection's tint, and a metal's edge colour.", 1.0);
        scalar("specularIor", "Specular index", "The dielectric reflection's index of refraction.", 1.5, 1.0, 3.0);
        scalar("coatWeight", "Coat weight", "How much clear coat lies over the surface.", 0.0, 0.0, 1.0);
        scalar("coatRoughness", "Coat roughness", "The coat's roughness.", 0.0, 0.0, 1.0);
        scalar("coatIor", "Coat index", "The coat's index of refraction.", 1.5, 1.0, 3.0);
        rgb("sheenColour", "Sheen", "The sheen's colour times its weight.", 0.0);
        scalar("sheenRoughness", "Sheen roughness", "The sheen's roughness.", 0.3, 0.0, 1.0);
        scalar("coatDarkening", "Coat darkening",
               "How much the coat darkens what is under it (OpenPBR's coat_darkening).", 0.0, 0.0, 1.0);
        scalar("sheenWeight", "Sheen weight", "The sheen's weight alone, for a map on its colour.", 0.0, 0.0, 1.0);
        rgb("sheenColourAlone", "Sheen colour alone", "The sheen's colour alone, for a map on its weight.", 0.0);
        for (const char* k : {"0", "1", "2"}) {
            const std::string n(k);
            const std::string target = "layer" + n + "Target", targetLabel = "Layer map " + n + " input";
            const std::string channel = "layer" + n + "Channel", channelLabel = "Layer map " + n + " channel";
            const std::string uv2 = "layer" + n + "Uv2", uv2Label = "Layer map " + n + " by the second set";
            scalar(target.c_str(), targetLabel.c_str(),
                   "What the clip stands for, in place of its constant: 0 nothing, 1 specular weight, 2 specular "
                   "colour, 3 coat weight, 4 coat roughness, 5 sheen colour, 6 sheen weight, 7 sheen roughness.",
                   0.0, 0.0, 7.0);
            scalar(channel.c_str(), channelLabel.c_str(),
                   "0 the clip's rgb; else one channel, 1 red, 2 green, 3 blue, 4 alpha.", 0.0, 0.0, 4.0);
            scalar(uv2.c_str(), uv2Label.c_str(),
                   "1: sampled by the Texcoord2 clip's coordinates.", 0.0, 0.0, 1.0);
        }

        aofx::ParamDesc displace;
        displace.name = "displace";
        displace.label = "Displace";
        displace.hint =
            "Stand each gaussian off the surface by the height the material gives: the "
            "Displacement clip on `displaceChannel`, times `displaceScale`, plus `displaceBias`, "
            "in world units. Three entries more a record: the point it stands on with the "
            "height, the surface's normal, and the relief's.";
        displace.type = aofx::ParamType::Boolean;
        displace.defaults = {0.0};
        into.params.push_back(displace);
        for (const auto& [name, label, fallback] :
             {std::tuple{"displaceChannel", "Height channel", 1.0}, std::tuple{"displaceScale", "Height scale", 1.0},
              std::tuple{"displaceBias", "Height bias", 0.0},
              std::tuple{"displaceRefine", "Most gaussians a cell, along each axis", 8.0}}) {
            aofx::ParamDesc desc;
            desc.name = name;
            desc.label = label;
            desc.hint = std::string(name) == "displaceRefine"
                            ? "Where the relief stretches a cell, it is split into as many gaussians "
                              "along each axis as the stretch asks for, up to this."
                            : "How the Displacement clip is read into a height.";
            desc.type = std::string(name) == "displaceChannel" || std::string(name) == "displaceRefine"
                            ? aofx::ParamType::Integer
                            : aofx::ParamType::Double;
            desc.defaults = {fallback};
            into.params.push_back(desc);
        }

        aofx::ParamDesc simplify;
        simplify.name = "simplify";
        simplify.label = "Simplify";
        simplify.hint =
            "Where the surface is the same across a block of cells -- colour, metallic, roughness, "
            "cut-out and normal each moving by no more than this -- the block is one gaussian of "
            "its size. 0 is a gaussian a cell.";
        simplify.type = aofx::ParamType::Double;
        simplify.defaults = {0.0};
        simplify.hardMin = {0.0};
        into.params.push_back(simplify);
        aofx::ParamDesc simplifyLevels;
        simplifyLevels.name = "simplifyLevels";
        simplifyLevels.label = "Largest block";
        simplifyLevels.hint = "The largest block that may become one gaussian is 2^this cells a side.";
        simplifyLevels.type = aofx::ParamType::Integer;
        simplifyLevels.defaults = {3.0};
        simplifyLevels.hardMin = {1.0};
        simplifyLevels.hardMax = {5.0};
        into.params.push_back(simplifyLevels);

        aofx::ParamDesc first;
        first.name = "firstTriangle";
        first.label = "First triangle";
        first.hint = "Triangles before this are not converted: a mesh whose gaussians do not fit one "
                     "run is converted in slices, each starting where the budget cut the last.";
        first.type = aofx::ParamType::Integer;
        first.defaults = {0.0};
        first.hardMin = {0.0};
        into.params.push_back(first);

        aofx::ParamDesc cells;
        cells.name = "maxCells";
        cells.label = "Most cells a triangle";
        cells.hint =
            "One thread walks one triangle's cells, so a triangle far larger than the rest is "
            "bounded here. What it costs is counted and reported.";
        cells.type = aofx::ParamType::Integer;
        cells.defaults = {65536.0};
        cells.hardMin = {1.0};
        into.params.push_back(cells);

        // The cell, bounded in world units: additive parameters, as the ABI
        // asks; a host that does not send them gets the unbounded cell.
        aofx::ParamDesc cellMin;
        cellMin.name = "cellMin";
        cellMin.label = "Smallest cell";
        cellMin.hint = "No cell finer than this, in the mesh's units; 0 leaves it to the resolution.";
        cellMin.type = aofx::ParamType::Double;
        cellMin.defaults = {0.0};
        cellMin.hardMin = {0.0};
        into.params.push_back(cellMin);

        aofx::ParamDesc cellMax;
        cellMax.name = "cellMax";
        cellMax.label = "Largest cell";
        cellMax.hint = "No cell coarser than this, in the mesh's units; 0 leaves it to the resolution.";
        cellMax.type = aofx::ParamType::Double;
        cellMax.defaults = {0.0};
        cellMax.hardMin = {0.0};
        into.params.push_back(cellMax);

        aofx::ParamDesc byLongest;
        byLongest.name = "cellByLongest";
        byLongest.label = "One cell a mesh";
        byLongest.hint =
            "Measure every triangle's cell against the box's longest side, so a mesh has one cell "
            "whichever way its triangles face. Off, a triangle's cell is the wider of its "
            "projection's two ranges, as mesh2splat has it.";
        byLongest.type = aofx::ParamType::Boolean;
        byLongest.defaults = {0.0};
        into.params.push_back(byLongest);
    }

    [[nodiscard]] std::vector<aofx::KernelDesc> kernels() const override {
        return {aofx::KernelDesc{"m2sClear", "m2sClear", k_mesh2splat, k_mesh2splatBytes},
                aofx::KernelDesc{"m2sCount", "m2sCount", k_mesh2splat, k_mesh2splatBytes},
                aofx::KernelDesc{"m2sScan", "m2sScan", k_mesh2splat, k_mesh2splatBytes},
                aofx::KernelDesc{"m2sEmit", "m2sEmit", k_mesh2splat, k_mesh2splatBytes},
                aofx::KernelDesc{"m2sMeasure", "m2sMeasure", k_mesh2splat, k_mesh2splatBytes}};
    }

    bool process(const aofx::RenderRequest& request) override {
        const aofx::InputPlane*  meshPlane = request.input("Mesh");
        const aofx::OutputPlane* target = request.output("Color");
        if (meshPlane == nullptr || target == nullptr || !meshPlane->buffer.isValid() ||
            !target->buffer.isValid() || request.gpu == nullptr) {
            request.complaint = "mesh2splat needs its Mesh input and somewhere to write";
            return false;
        }
        const auto triangles = static_cast<uint32_t>(std::max(request.number("triangles", 0.0), 0.0));
        if (triangles == 0) {
            request.complaint = "mesh2splat was given no triangles: the host sets 'triangles'";
            return false;
        }

        Mesh2SplatUniforms uniforms;
        uniforms.triangles = triangles;
        uniforms.meshWidth = static_cast<uint32_t>(meshPlane->buffer.width);
        uniforms.meshStride = static_cast<uint32_t>(meshPlane->buffer.stride);
        uniforms.recordPixels = request.number("writePbr", 1.0) >= 0.5 ? 6U : 4U;
        // The joints a gaussian is carried by ride in three more entries --
        // two of (joint, weight) and one of the weights' gradients -- and
        // they need the PBR ones ahead of them: 4, 6, 9 and nothing between.
        const aofx::InputPlane* carried = request.input("Influences");
        const bool withJoints = request.number("writeInfluences", 0.0) >= 0.5 && carried != nullptr &&
                                carried->buffer.isValid();
        if (withJoints) {
            uniforms.recordPixels = 9U;
            uniforms.hasInfluences = 1U;
        }
        // A displaced gaussian carries three entries more: where the surface
        // under it is and how high it stands, the surface's normal, and the
        // relief's -- what a bake starts from, and what moving the relief
        // later needs.
        const aofx::InputPlane* heights = request.input("Displacement");
        const bool withHeights = heights != nullptr && heights->buffer.isValid();
        const bool displaces = request.number("displace", 0.0) >= 0.5;
        if (displaces) {
            uniforms.recordPixels += 3U;
            uniforms.displaceRefine = static_cast<uint32_t>(
                std::clamp(request.number("displaceRefine", 8.0), 1.0, 64.0));
            uniforms.displaceScale = static_cast<float>(request.number("displaceScale", 1.0));
            uniforms.displaceBias = static_cast<float>(request.number("displaceBias", 0.0));
            if (withHeights) {
                uniforms.displaceChannel =
                    static_cast<uint32_t>(std::clamp(request.number("displaceChannel", 1.0), 1.0, 4.0));
                uniforms.displaceWidth = static_cast<uint32_t>(heights->buffer.width);
                uniforms.displaceHeight = static_cast<uint32_t>(heights->buffer.height);
                uniforms.displaceStride = static_cast<uint32_t>(heights->buffer.stride);
            }
        }
        // And what the surface gives off, in one entry after all of those.
        const aofx::InputPlane* emitted = request.input("Emission");
        const bool withEmissionMap = emitted != nullptr && emitted->buffer.isValid();
        if (request.number("writeEmission", 0.0) >= 0.5) {
            uniforms.emissionEntry = uniforms.recordPixels;
            uniforms.recordPixels += 1U;
            for (int k = 0; k < 3; ++k) {
                uniforms.emissionColour[k] = static_cast<float>(
                    std::max(request.number("emissionColour", 0.0, static_cast<size_t>(k)), 0.0));
            }
            if (withEmissionMap) {
                uniforms.hasEmission = 1U;
                uniforms.emissionWidth = static_cast<uint32_t>(emitted->buffer.width);
                uniforms.emissionHeight = static_cast<uint32_t>(emitted->buffer.height);
                uniforms.emissionStride = static_cast<uint32_t>(emitted->buffer.stride);
                uniforms.emissionChannel =
                    static_cast<uint32_t>(std::clamp(request.number("emissionChannel", 0.0), 0.0, 4.0));
            }
        }
        // And what the material layers over its base, in four entries after
        // all of those.
        if (request.number("writeLobes", 0.0) >= 0.5) {
            uniforms.lobesEntry = uniforms.recordPixels;
            uniforms.recordPixels += 4U;
            const auto unit = [](double v) { return static_cast<float>(std::clamp(v, 0.0, 1.0)); };
            const auto index = [](double v) { return static_cast<float>(std::clamp(v, 1.0, 3.0)); };
            for (size_t k = 0; k < 3; ++k) {
                uniforms.specular[k] = unit(request.number("specularColour", 1.0, k));
                uniforms.sheen[k] = unit(request.number("sheenColour", 0.0, k));
            }
            uniforms.specular[3] = unit(request.number("specularWeight", 1.0));
            uniforms.coat[0] = unit(request.number("coatWeight", 0.0));
            uniforms.coat[1] = unit(request.number("coatRoughness", 0.0));
            uniforms.coat[2] = index(request.number("coatIor", 1.5));
            uniforms.coat[3] = index(request.number("specularIor", 1.5));
            uniforms.sheen[3] = unit(request.number("sheenRoughness", 0.3));
            uniforms.coatDarkening = unit(request.number("coatDarkening", 0.0));
            uniforms.sheenWeight = unit(request.number("sheenWeight", 0.0));
            for (size_t k = 0; k < 3; ++k) {
                uniforms.sheenColourAlone[k] = unit(request.number("sheenColourAlone", 0.0, k));
            }
            for (uint32_t k = 0; k < 3; ++k) {
                const std::string n = std::to_string(k);
                const aofx::InputPlane* plane = request.input(("Layer" + n).c_str());
                if (plane == nullptr || !plane->buffer.isValid()) {
                    continue;
                }
                uniforms.layerTarget[k] =
                    static_cast<uint32_t>(std::clamp(request.number(("layer" + n + "Target").c_str(), 0.0), 0.0, 7.0));
                uniforms.layerChannel[k] = static_cast<uint32_t>(
                    std::clamp(request.number(("layer" + n + "Channel").c_str(), 0.0), 0.0, 4.0));
                uniforms.layerUv2[k] = request.number(("layer" + n + "Uv2").c_str(), 0.0) >= 0.5 ? 1U : 0U;
                uniforms.layerWidth[k] = static_cast<uint32_t>(plane->buffer.width);
                uniforms.layerHeight[k] = static_cast<uint32_t>(plane->buffer.height);
                uniforms.layerStride[k] = static_cast<uint32_t>(plane->buffer.stride);
            }
        }
        // And how the surface turns under each gaussian, last of all.
        if (request.number("writeCurvature", 0.0) >= 0.5) {
            uniforms.curvatureEntry = uniforms.recordPixels;
            uniforms.recordPixels += 1U;
        }
        // And where on the mesh it stands, the very last.
        if (request.number("writeSource", 0.0) >= 0.5) {
            uniforms.sourceEntry = uniforms.recordPixels;
            uniforms.recordPixels += 1U;
        }
        uniforms.dstWidth = static_cast<uint32_t>(target->buffer.width);
        uniforms.dstHeight = static_cast<uint32_t>(target->buffer.height);
        uniforms.dstStride = static_cast<uint32_t>(target->buffer.stride);

        // The budget is what was asked for, and never more than the picture it
        // is written into can hold.
        const auto room = static_cast<uint64_t>(uniforms.dstWidth) * uniforms.dstHeight /
                          uniforms.recordPixels;
        const auto asked = static_cast<uint64_t>(std::max(request.number("maxSplats", 1.0e6), 1.0));
        uniforms.maxSplats = static_cast<uint32_t>(std::min(room, asked));
        if (uniforms.maxSplats == 0) {
            request.complaint = "mesh2splat was given no room to write a single splat";
            return false;
        }

        // The model's box, from the numbers the host attached to the mesh
        // image: six floats, low corner then high.
        float low[3] = {0.0F, 0.0F, 0.0F};
        float high[3] = {1.0F, 1.0F, 1.0F};
        if (const std::vector<float>* box = meshPlane->value("bounds");
            box != nullptr && box->size() >= 6) {
            for (size_t k = 0; k < 3; ++k) {
                low[k] = (*box)[k];
                high[k] = (*box)[k + 3];
            }
        }
        float longest = 0.0F;
        for (int k = 0; k < 3; ++k) {
            uniforms.boundsMin[k] = low[k];
            uniforms.boundsExtent[k] = high[k] - low[k];
            longest = std::max(longest, uniforms.boundsExtent[k]);
        }
        uniforms.boundsExtent[3] = longest > 0.0F ? longest : 1.0F;

        uniforms.resolution =
            static_cast<uint32_t>(std::clamp(request.number("resolution", 512.0), 1.0, 65536.0));
        uniforms.maxCells =
            static_cast<uint32_t>(std::max(request.number("maxCells", 65536.0), 1.0));
        uniforms.cellMin = static_cast<float>(std::max(request.number("cellMin", 0.0), 0.0));
        uniforms.cellMax = static_cast<float>(std::max(request.number("cellMax", 0.0), 0.0));
        uniforms.cellByLongest = request.number("cellByLongest", 0.0) != 0.0 ? 1u : 0u;
        uniforms.sigmaX = static_cast<float>(request.number("sigma", 0.65, 0));
        uniforms.sigmaY = static_cast<float>(request.number("sigma", 0.65, 1));
        uniforms.flatness = static_cast<float>(std::max(request.number("flatness", 0.1), 0.0));
        uniforms.opacity =
            static_cast<float>(std::clamp(request.number("opacity", 1.0), 0.0, 1.0));
        uniforms.transmission =
            static_cast<float>(std::clamp(request.number("transmission", 0.0), 0.0, 1.0));
        uniforms.glassOpacity =
            static_cast<float>(std::clamp(request.number("glassOpacity", 1.0), 0.0, 1.0));
        uniforms.useNormalMap = request.number("useNormalMap", 0.0) >= 0.5 ? 1U : 0U;
        uniforms.normalSpread = static_cast<float>(std::clamp(request.number("normalSpread", 0.0), 0.0, 4.0));
        uniforms.metallic = static_cast<float>(std::clamp(request.number("metallic", 0.0), 0.0, 1.0));
        uniforms.roughness = static_cast<float>(std::clamp(request.number("roughness", 0.5), 0.0, 1.0));
        for (int k = 0; k < 3; ++k) {
            uniforms.materialColour[k] =
                static_cast<float>(request.number("materialColour", 1.0, static_cast<size_t>(k)));
            uniforms.transmissionColour[k] = static_cast<float>(
                request.number("transmissionColour", 1.0, static_cast<size_t>(k)));
        }
        // Its w: how much of the material's colour the transmission keeps.
        uniforms.transmissionColour[3] =
            static_cast<float>(std::clamp(request.number("transmissionTintsBase", 1.0), 0.0, 1.0));

        // Every map the kernel declares must be bound whether or not it is
        // there; `has...` is what stops it being read.
        const aofx::InputPlane* albedo = request.input("Albedo");
        const aofx::InputPlane* normal = request.input("Normal");
        const aofx::InputPlane* mr = request.input("MetallicRoughness");
        const aofx::InputPlane* cut = request.input("Opacity");
        const auto describe = [](const aofx::InputPlane* plane, uint32_t& has, uint32_t& width,
                                 uint32_t& height, uint32_t& stride) {
            const bool there = plane != nullptr && plane->buffer.isValid();
            has = there ? 1U : 0U;
            if (there) {
                width = static_cast<uint32_t>(plane->buffer.width);
                height = static_cast<uint32_t>(plane->buffer.height);
                stride = static_cast<uint32_t>(plane->buffer.stride);
            }
        };
        describe(albedo, uniforms.hasAlbedo, uniforms.albedoWidth, uniforms.albedoHeight,
                 uniforms.albedoStride);
        describe(normal, uniforms.hasNormal, uniforms.normalWidth, uniforms.normalHeight,
                 uniforms.normalStride);
        describe(mr, uniforms.hasMetallicRoughness, uniforms.mrWidth, uniforms.mrHeight,
                 uniforms.mrStride);
        uint32_t hasCut = 0;
        describe(cut, hasCut, uniforms.opacityWidth, uniforms.opacityHeight,
                 uniforms.opacityStride);
        uniforms.opacityChannel =
            hasCut != 0 ? static_cast<uint32_t>(request.number("opacityChannel", 4.0)) : 0U;
        uniforms.opacityCut = static_cast<float>(request.number("opacityCut", 0.5));
        uniforms.opacityBinary = request.number("opacityBinary", 0.0) >= 0.5 ? 1U : 0U;
        uniforms.coverage = request.number("coverage", 1.0) >= 0.5 ? 1U : 0U;
        uniforms.thinWall = request.number("thinWall", 0.0) >= 0.5 ? 1U : 0U;
        uniforms.ior = static_cast<float>(std::max(request.number("ior", 1.5), 1.0));
        uniforms.materialOpacity =
            static_cast<float>(std::clamp(request.number("materialOpacity", 1.0), 0.0, 1.0));
        const aofx::InputPlane* uv2 = request.input("Texcoord2");
        const bool withUv2 = uv2 != nullptr && uv2->buffer.isValid();
        uniforms.hasUv2 = withUv2 ? 1U : 0U;
        const auto byUv2 = [&](const char* name) {
            return withUv2 && request.number(name, 0.0) >= 0.5 ? 1U : 0U;
        };
        const aofx::InputPlane* hardEdges = request.input("Edges");
        const bool withEdges = hardEdges != nullptr && hardEdges->buffer.isValid();
        uniforms.hasEdges = withEdges ? 1U : 0U;
        uniforms.edgeReach = static_cast<float>(std::clamp(request.number("edgeReach", 1.5), 0.0, 8.0));
        uniforms.floorKeep = static_cast<float>(std::clamp(request.number("floorKeep", 1.0), 0.0, 1.0));
        uniforms.fibre = request.number("fibre", 0.0) >= 0.5 ? 1U : 0U;
        uniforms.fibrePerSegment =
            static_cast<uint32_t>(std::clamp(std::lround(request.number("fibrePerSegment", 2.0)), 1L, 8L));
        uniforms.fibreAxial = static_cast<float>(std::clamp(request.number("fibreAxial", 0.75), 0.05, 4.0));
        uniforms.fibreOpacity = static_cast<float>(std::clamp(request.number("fibreOpacity", 1.0), 0.01, 1.0));
        uniforms.fibreScale = static_cast<float>(std::max(request.number("fibreScale", 1.0), 0.0));
        uniforms.albedoUv2 = byUv2("albedoUv2");
        uniforms.normalUv2 = byUv2("normalUv2");
        uniforms.mrUv2 = byUv2("mrUv2");
        uniforms.opacityUv2 = byUv2("opacityUv2");
        uniforms.displaceUv2 = byUv2("displaceUv2");
        uniforms.emissionUv2 = byUv2("emissionUv2");
        uniforms.simplify = static_cast<float>(std::max(request.number("simplify", 0.0), 0.0));
        uniforms.simplifyLevels = static_cast<uint32_t>(std::clamp(request.number("simplifyLevels", 3.0), 1.0, 5.0));
        uniforms.firstTriangle = static_cast<uint32_t>(
            std::clamp(request.number("firstTriangle", 0.0), 0.0, static_cast<double>(triangles)));

        // Five numbers: splats wanted, splats written, triangles with no
        // frame, cells the per-triangle bound left out, and the first
        // triangle the budget cut into; and after the eighth the measures
        // (m2sMeasure). Four to a pixel.
        uniforms.measure = request.number("measure", 0.0) >= 0.5 ? 1U : 0U;
        uniforms.detailFloor = static_cast<float>(std::max(request.number("detailFloor", 0.02), 0.0));
        const aofx::Buffer counters = request.gpu->scratch(static_cast<int>(kCounterWords / 4), 1);
        if (!counters.isValid()) {
            request.complaint = "mesh2splat could not take the four numbers it counts with";
            return false;
        }
        // And one number a triangle: how many gaussians it stands, and then
        // where they start. Four to a pixel, in rows no wider than a picture
        // comfortably is.
        const uint32_t countPixels = (triangles + 3) / 4;
        const uint32_t countWidth = std::min<uint32_t>(countPixels, 4096);
        const uint32_t countHeight = (countPixels + countWidth - 1) / countWidth;
        const aofx::Buffer cellCounts = request.gpu->scratch(countWidth, countHeight);
        if (!cellCounts.isValid()) {
            request.complaint = "mesh2splat could not take a number for each of its triangles";
            return false;
        }
        uniforms.countWidth = static_cast<uint32_t>(cellCounts.width);
        uniforms.countStride = static_cast<uint32_t>(cellCounts.stride);

        const aofx::KernelId clear = request.gpu->load("m2sClear");
        const aofx::KernelId count = request.gpu->load("m2sCount");
        const aofx::KernelId scan = request.gpu->load("m2sScan");
        const aofx::KernelId emit = request.gpu->load("m2sEmit");
        const aofx::KernelId measure = uniforms.measure != 0 ? request.gpu->load("m2sMeasure") : aofx::kInvalidKernel;
        if (clear == aofx::kInvalidKernel || count == aofx::kInvalidKernel ||
            scan == aofx::kInvalidKernel || emit == aofx::kInvalidKernel ||
            (uniforms.measure != 0 && measure == aofx::kInvalidKernel)) {
            return false;
        }
        // A layer map's clip where its target is set, the mesh where not.
        const auto layerBuffer = [&](uint32_t k) {
            const aofx::InputPlane* plane = request.input(("Layer" + std::to_string(k)).c_str());
            return uniforms.layerTarget[k] != 0 && plane != nullptr && plane->buffer.isValid() ? plane->buffer
                                                                                               : meshPlane->buffer;
        };
        const std::vector<aofx::Buffer> buffers{
            meshPlane->buffer,
            albedo != nullptr && albedo->buffer.isValid() ? albedo->buffer : meshPlane->buffer,
            normal != nullptr && normal->buffer.isValid() ? normal->buffer : meshPlane->buffer,
            mr != nullptr && mr->buffer.isValid() ? mr->buffer : meshPlane->buffer,
            cut != nullptr && cut->buffer.isValid() ? cut->buffer : meshPlane->buffer,
            withJoints ? carried->buffer : meshPlane->buffer,
            counters,
            cellCounts,
            target->buffer,
            withUv2 ? uv2->buffer : meshPlane->buffer,
            withHeights ? heights->buffer : meshPlane->buffer,
            uniforms.hasEmission != 0 ? emitted->buffer : meshPlane->buffer,
            layerBuffer(0), layerBuffer(1), layerBuffer(2),
            withEdges ? hardEdges->buffer : meshPlane->buffer};
        // Count, then settle where each triangle's gaussians start, then
        // write. The order of the output is the mesh's own, which is what
        // lets a gaussian be followed from one frame to the next.
        if (!request.gpu->run(clear, aofx::Grid{1, 1, 1}, buffers, &uniforms, sizeof(uniforms))) {
            return false;
        }
        if (!request.gpu->run(count, aofx::Grid{triangles, 1, 1}, buffers, &uniforms,
                              sizeof(uniforms))) {
            return false;
        }
        if (uniforms.measure != 0 &&
            !request.gpu->run(measure, aofx::Grid{triangles, 1, 1}, buffers, &uniforms, sizeof(uniforms))) {
            return false;
        }
        if (!request.gpu->run(scan, aofx::Grid{256, 1, 1}, buffers, &uniforms, sizeof(uniforms))) {
            return false;
        }
        if (!request.gpu->run(emit, aofx::Grid{triangles, 1, 1}, buffers, &uniforms,
                              sizeof(uniforms))) {
            return false;
        }

        uint32_t counted[kCounterWords] = {};
        if (!request.gpu->read(counters, counted, uniforms.measure != 0 ? sizeof(counted) : 8 * sizeof(uint32_t))) {
            request.complaint = "mesh2splat could not read back how many splats it wrote";
            return false;
        }
        // What went out, in the order the host reads it: how many splats are
        // there, how many the mesh wanted, how many triangles had no frame to
        // stand a gaussian on, how many cells the per-triangle bound left
        // unwalked, and how long a record is.
        // And sixth, the first triangle the budget cut into (the triangle
        // count when nothing was): where a host's next slice starts.
        request.attach("splats", {static_cast<float>(counted[1]), static_cast<float>(counted[0]),
                                  static_cast<float>(counted[2]), static_cast<float>(counted[3]),
                                  static_cast<float>(uniforms.recordPixels), static_cast<float>(counted[4]),
                                  static_cast<float>(counted[5])});
        // The measures, where they were asked for: counts, as the host's
        // `mesh2splat_cells` reads them.
        if (uniforms.measure != 0) {
            std::vector<float> measures(kMeasureWords);
            for (uint32_t k = 0; k < kMeasureWords; ++k) {
                measures[k] = static_cast<float>(counted[kMeasuresAt + k]);
            }
            request.attach("measures", std::move(measures));
        }
        // A budget too small is not a failure: the splats that fit are real,
        // and the host is told what was wanted so it can say so or run again
        // with room. `complaint` is not the place for it -- the host ignores
        // that when `process` succeeds.
        return true;
    }
};

}   // namespace

AOFX_EXPORT_EFFECTS(Mesh2Splat)
