// Copyright (c) 2026 jesus luque.
#include "ParticleField.h"
#include "Instancer.h"

#include "athenea/core/Log.h"

#include <algorithm>
#include <array>
#include <limits>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/gf/quath.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/usdVol/tokens.h>

#include "RenderParam.h"
#include "athenea/usd/HydraCamera.h"
#include "athenea/usd/PrimData.h"
#include "athenea/usd/SplatMaterial.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// AtheneaSplatEditAPI's constant primvars (modules/usd/schemas). Constant primvars
// are inherited down the namespace, so an edit authored on an Xform stands
// over every cloud below it -- openFXplayer's Edit node over its subtree.
TF_DEFINE_PRIVATE_TOKENS(_editTokens,
    ((active, "athenea:edit:active"))
    ((shape, "athenea:edit:shape"))
    ((mode, "athenea:edit:mode"))
    ((centre, "athenea:edit:centre"))
    ((size, "athenea:edit:size"))
    ((tint, "athenea:edit:tint"))
    ((saturation, "athenea:edit:saturation"))
    ((brightness, "athenea:edit:brightness"))
    ((opacity, "athenea:edit:opacity"))
    ((minOpacity, "athenea:edit:minOpacity"))
    ((maxScale, "athenea:edit:maxScale"))
    ((invert, "athenea:edit:invert"))
    (sphere)(keep)(remove)
);

// AtheneaStreamedAssetAPI's.
TF_DEFINE_PRIVATE_TOKENS(_assetTokens,
    ((asset, "athenea:asset"))
    ((threshold, "athenea:lod:threshold"))
    ((dissolve, "athenea:lod:dissolve"))
    ((morph, "athenea:lod:morph"))
    ((thin, "athenea:lod:thin"))
    ((budget, "athenea:stream:budget"))
    ((live, "athenea:live:stream"))
    ((liveChunks, "athenea:live:chunks"))
    ((liveChunkSplats, "athenea:live:chunkSplats"))
    ((liveDegree, "athenea:live:degree"))
    ((liveSync, "athenea:live:sync"))
    ((liveLoaders, "athenea:live:loaders"))
);

float floatOf(VtValue const& value, float fallback) {
    if (value.IsHolding<float>()) return value.UncheckedGet<float>();
    if (value.IsHolding<double>()) return static_cast<float>(value.UncheckedGet<double>());
    if (value.IsHolding<VtFloatArray>() && !value.UncheckedGet<VtFloatArray>().empty())
        return value.UncheckedGet<VtFloatArray>()[0];
    return fallback;
}

bool boolOf(VtValue const& value, bool fallback) {
    if (value.IsHolding<bool>()) return value.UncheckedGet<bool>();
    if (value.IsHolding<VtBoolArray>() && !value.UncheckedGet<VtBoolArray>().empty())
        return value.UncheckedGet<VtBoolArray>()[0];
    return fallback;
}

std::array<float, 3> vec3Of(VtValue const& value, std::array<float, 3> fallback) {
    if (value.IsHolding<GfVec3f>()) {
        const GfVec3f v = value.UncheckedGet<GfVec3f>();
        return {v[0], v[1], v[2]};
    }
    if (value.IsHolding<GfVec3d>()) {
        const GfVec3d v = value.UncheckedGet<GfVec3d>();
        return {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
    }
    if (value.IsHolding<VtVec3fArray>() && !value.UncheckedGet<VtVec3fArray>().empty()) {
        const GfVec3f v = value.UncheckedGet<VtVec3fArray>()[0];
        return {v[0], v[1], v[2]};
    }
    return fallback;
}

TfToken tokenOf(VtValue const& value) {
    if (value.IsHolding<TfToken>()) return value.UncheckedGet<TfToken>();
    if (value.IsHolding<VtTokenArray>() && !value.UncheckedGet<VtTokenArray>().empty())
        return value.UncheckedGet<VtTokenArray>()[0];
    if (value.IsHolding<std::string>()) return TfToken(value.UncheckedGet<std::string>());
    return TfToken();
}

athenea::render::SplatEdit editOf(HdSceneDelegate* delegate, SdfPath const& id) {
    using Edit = athenea::render::SplatEdit;
    Edit edit;
    edit.active = boolOf(delegate->Get(id, _editTokens->active), false);
    if (!edit.active) {
        return edit;
    }
    edit.shape = tokenOf(delegate->Get(id, _editTokens->shape)) == _editTokens->sphere ? Edit::Shape::Sphere
                                                                                       : Edit::Shape::Box;
    const TfToken mode = tokenOf(delegate->Get(id, _editTokens->mode));
    edit.mode = mode == _editTokens->keep ? Edit::Mode::Keep
              : mode == _editTokens->remove ? Edit::Mode::Remove
                                            : Edit::Mode::Grade;
    edit.centre = vec3Of(delegate->Get(id, _editTokens->centre), edit.centre);
    edit.size = vec3Of(delegate->Get(id, _editTokens->size), edit.size);
    edit.tint = vec3Of(delegate->Get(id, _editTokens->tint), edit.tint);
    edit.saturation = floatOf(delegate->Get(id, _editTokens->saturation), edit.saturation);
    edit.brightness = floatOf(delegate->Get(id, _editTokens->brightness), edit.brightness);
    edit.opacity = floatOf(delegate->Get(id, _editTokens->opacity), edit.opacity);
    edit.minOpacity = floatOf(delegate->Get(id, _editTokens->minOpacity), edit.minOpacity);
    edit.maxScale = floatOf(delegate->Get(id, _editTokens->maxScale), edit.maxScale);
    edit.invert = boolOf(delegate->Get(id, _editTokens->invert), false);
    return edit;
}

/// AtheneaSplatLightingAPI: whether this cloud is relit rather than shown as it
/// was baked. Nothing where it is not authored: a bound material then says.
std::optional<bool> relightOf(HdSceneDelegate* delegate, SdfPath const& id) {
    static const TfToken kRelight("athenea:splat:relight");
    const VtValue said = delegate->Get(id, kRelight);
    if (said.IsEmpty()) {
        return std::nullopt;
    }
    return boolOf(said, false);
}

/// The colour space Hydra resolved for primvar `key` of `id`: a colour
/// primvar carries one (usdImaging's UsdColorSpaceAPI resolution). Empty
/// where it does not.
std::string primvarColourSpace(HdSceneDelegate* delegate, SdfPath const& id, TfToken const& key) {
    const HdSceneIndexBaseRefPtr index = delegate->GetRenderIndex().GetTerminalSceneIndex();
    if (!index) {
        return {};
    }
    const HdTokenDataSourceHandle space =
        HdPrimvarsSchema::GetFromParent(index->GetPrim(id).dataSource).GetPrimvar(key).GetColorSpace();
    return space ? space->GetTypedValue(0.0F).GetString() : std::string();
}

/// Whether its colours are light already: what a conversion bakes into them
/// (`athenea mesh2splat`), so that relighting adds the polish and nothing else.
bool litBodyOf(HdSceneDelegate* delegate, SdfPath const& id) {
    static const TfToken kLit("athenea:splat:litBody");
    return boolOf(delegate->Get(id, kLit), false);
}

/// Whether it is a shadow catcher (`athenea mesh2splat --shadow-catcher`).
bool catcherOf(HdSceneDelegate* delegate, SdfPath const& id) {
    static const TfToken kCatcher("athenea:splat:catcher");
    return boolOf(delegate->Get(id, kCatcher), false);
}

/// Whether it is a light catcher (`athenea mesh2splat --light-catcher`): the
/// lamps' light on a ground, added over whatever is drawn.
bool lightCatcherOf(HdSceneDelegate* delegate, SdfPath const& id) {
    static const TfToken kLightCatcher("athenea:splat:lightCatcher");
    return boolOf(delegate->Get(id, kLightCatcher), false);
}

/// WHAT EACH INSTANCE DRAWS, where the prim is under an instancer
/// (`athenea:instancing:*`; render::SplatInstancing has the defaults, the
/// Unreal plugin's). An int may be authored as an int or a float.
athenea::render::SplatInstancing instancingOf(HdSceneDelegate* delegate, SdfPath const& id) {
    athenea::render::SplatInstancing look;
    const auto uintOf = [&](const TfToken& key, uint32_t fallback) {
        const VtValue v = delegate->Get(id, key);
        if (v.IsHolding<int>()) return static_cast<uint32_t>(std::max(v.UncheckedGet<int>(), 0));
        if (v.IsHolding<unsigned int>()) return v.UncheckedGet<unsigned int>();
        if (v.IsHolding<int64_t>()) return static_cast<uint32_t>(std::clamp<int64_t>(v.UncheckedGet<int64_t>(), 0, 0xFFFFFFFF));
        const float f = floatOf(v, -1.0F);
        return f >= 0.0F ? static_cast<uint32_t>(f) : fallback;
    };
    static const TfToken kPerPixel("athenea:instancing:splatsPerPixel");
    static const TfToken kLeast("athenea:instancing:minSplats");
    static const TfToken kBudget("athenea:instancing:budget");
    static const TfToken kMaxWiden("athenea:instancing:maxWiden");
    static const TfToken kWidenPower("athenea:instancing:widenPower");
    static const TfToken kTime("athenea:instancing:time");
    static const TfToken kMask("athenea:instancing:mask");
    static const TfToken kMaskColor("athenea:instancing:maskColor");
    static const TfToken kMaskTolerance("athenea:instancing:maskTolerance");
    look.splatsPerPixel = std::max(floatOf(delegate->Get(id, kPerPixel), look.splatsPerPixel), 0.0F);
    look.least = uintOf(kLeast, look.least);
    look.budget = std::max(uintOf(kBudget, look.budget), 1u);
    look.maxWiden = floatOf(delegate->Get(id, kMaxWiden), look.maxWiden);
    look.widenPower = floatOf(delegate->Get(id, kWidenPower), look.widenPower);
    look.time = floatOf(delegate->Get(id, kTime), look.time);
    look.mask = std::min(uintOf(kMask, look.mask), 3u);
    look.maskColour = vec3Of(delegate->Get(id, kMaskColor), look.maskColour);
    look.maskTolerance = floatOf(delegate->Get(id, kMaskTolerance), look.maskTolerance);
    return look;
}

/// The index its transmitting gaussians bend by: 0, and nothing bends.
float iorOf(HdSceneDelegate* delegate, SdfPath const& id) {
    static const TfToken kIor("athenea:splat:ior");
    return floatOf(delegate->Get(id, kIor), 0.0F);
}

athenea::usd::StreamedAsset assetOf(HdSceneDelegate* delegate, SdfPath const& id) {
    athenea::usd::StreamedAsset asset;
    VtValue value = delegate->Get(id, _assetTokens->asset);
    SdfAssetPath path;
    if (value.IsHolding<SdfAssetPath>()) {
        path = value.UncheckedGet<SdfAssetPath>();
    } else if (value.IsHolding<VtArray<SdfAssetPath>>() && !value.UncheckedGet<VtArray<SdfAssetPath>>().empty()) {
        path = value.UncheckedGet<VtArray<SdfAssetPath>>()[0];
    }
    asset.path = !path.GetResolvedPath().empty() ? path.GetResolvedPath() : path.GetAssetPath();
    // AtheneaLiveSourceAPI: only the name and the stream's shape are read
    // here (Sync, any thread); the render thread opens it.
    const VtValue live = delegate->Get(id, _assetTokens->live);
    if (live.IsHolding<std::string>()) {
        asset.live = live.UncheckedGet<std::string>();
    } else if (live.IsHolding<TfToken>()) {
        asset.live = live.UncheckedGet<TfToken>().GetString();
    } else if (live.IsHolding<VtStringArray>() && !live.UncheckedGet<VtStringArray>().empty()) {
        asset.live = live.UncheckedGet<VtStringArray>()[0];
    }
    const auto count = [&](const TfToken& name, uint32_t fallback) {
        const VtValue v = delegate->Get(id, name);
        if (v.IsHolding<int>()) return static_cast<uint32_t>(std::max(v.UncheckedGet<int>(), 0));
        if (v.IsHolding<int64_t>()) return static_cast<uint32_t>(std::max<int64_t>(v.UncheckedGet<int64_t>(), 0));
        if (v.IsHolding<VtIntArray>() && !v.UncheckedGet<VtIntArray>().empty()) {
            return static_cast<uint32_t>(std::max(v.UncheckedGet<VtIntArray>()[0], 0));
        }
        return fallback;
    };
    if (!asset.live.empty()) {
        // The bounds until an epoch is shown: the prim's extent, where authored.
        const GfRange3d extent = delegate->GetExtent(id);
        if (!extent.IsEmpty()) {
            asset.hasExtent = true;
            for (size_t k = 0; k < 3; ++k) {
                asset.extent[k] = static_cast<float>(extent.GetMin()[k]);
                asset.extent[k + 3] = static_cast<float>(extent.GetMax()[k]);
            }
        }
        const VtValue sync = delegate->Get(id, _assetTokens->liveSync);
        if (sync.IsHolding<TfToken>()) {
            asset.liveSync = sync.UncheckedGet<TfToken>().GetString();
        } else if (sync.IsHolding<std::string>()) {
            asset.liveSync = sync.UncheckedGet<std::string>();
        }
        asset.liveChunks = count(_assetTokens->liveChunks, asset.liveChunks);
        asset.liveChunkSplats = count(_assetTokens->liveChunkSplats, asset.liveChunkSplats);
        asset.liveDegree = std::min(count(_assetTokens->liveDegree, asset.liveDegree), 3u);
        asset.liveLoaders = std::clamp(count(_assetTokens->liveLoaders, asset.liveLoaders), 1u, 64u);
    }
    if (asset.path.empty() && asset.live.empty()) {
        return asset;
    }
    asset.threshold = std::max(floatOf(delegate->Get(id, _assetTokens->threshold), asset.threshold), 0.0F);
    asset.dissolve = std::max(floatOf(delegate->Get(id, _assetTokens->dissolve), asset.dissolve), 1.0F);
    asset.morph = std::max(floatOf(delegate->Get(id, _assetTokens->morph), asset.morph), 0.0F);
    asset.thin = std::max(floatOf(delegate->Get(id, _assetTokens->thin), asset.thin), 0.0F);
    const VtValue budget = delegate->Get(id, _assetTokens->budget);
    if (budget.IsHolding<int64_t>()) {
        asset.budget = static_cast<uint64_t>(std::max<int64_t>(budget.UncheckedGet<int64_t>(), 0));
    } else if (budget.IsHolding<int>()) {
        asset.budget = static_cast<uint64_t>(std::max(budget.UncheckedGet<int>(), 0));
    } else if (budget.IsHolding<VtInt64Array>() && !budget.UncheckedGet<VtInt64Array>().empty()) {
        asset.budget = static_cast<uint64_t>(std::max<int64_t>(budget.UncheckedGet<VtInt64Array>()[0], 0));
    }
    return asset;
}


}   // namespace

HdDirtyBits HdAtheneaParticleField::GetInitialDirtyBitsMask() const {
    return HdChangeTracker::Clean | HdChangeTracker::InitRepr | HdChangeTracker::DirtyPoints |
           HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyTransform |
           HdChangeTracker::DirtyVisibility | HdChangeTracker::DirtyInstancer | HdChangeTracker::DirtyInstanceIndex |
           HdChangeTracker::DirtyMaterialId;
}

void HdAtheneaParticleField::Sync(HdSceneDelegate* delegate, HdRenderParam* renderParam,
                              HdDirtyBits* dirtyBits, TfToken const&) {
    SdfPath const& id = GetId();
    auto* param = static_cast<HdAtheneaRenderParam*>(renderParam);
    auto* engine = param->GetEngine();
    if (engine == nullptr) {
        *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
        return;
    }

    // UNDER AN INSTANCER, as a light or a mesh under one: the chain of
    // instancers above it, innermost first, with the elements each level
    // takes of the one above; and what each instance draws of the cloud.
    _UpdateInstancer(delegate, dirtyBits);
    HdInstancer::_SyncInstancerAndParents(delegate->GetRenderIndex(), GetInstancerId());
    {
        std::vector<athenea::usd::InstancerLink> instancing;
        SdfPath child = id;
        SdfPath instancer = GetInstancerId();
        while (!instancer.IsEmpty()) {
            instancing.push_back({instancer, delegate->GetInstanceIndices(instancer, child)});
            HdInstancer* level = delegate->GetRenderIndex().GetInstancer(instancer);
            child = instancer;
            instancer = level != nullptr ? level->GetParentId() : SdfPath();
        }
        const athenea::render::SplatInstancing look =
            instancing.empty() ? athenea::render::SplatInstancing{} : instancingOf(delegate, id);
        engine->setSplatInstancing(id, std::move(instancing), look);
    }

    std::optional<athenea::usd::ParticleFieldArrays> raw;
    // AN ARRAY THAT DOES NOT CHANGE OVER TIME IS READ ONCE (`_held`): asked
    // of its data source whether it has samples, which reads no values. What
    // has samples, or cannot say, is read every time, as everything was.
    const auto varies = [&](TfToken const& key) {
        const HdSceneIndexBaseRefPtr index = delegate->GetRenderIndex().GetTerminalSceneIndex();
        if (!index) {
            return true;
        }
        const HdSampledDataSourceHandle value =
            HdPrimvarsSchema::GetFromParent(index->GetPrim(id).dataSource).GetPrimvar(key).GetPrimvarValue();
        if (!value) {
            return true;
        }
        std::vector<HdSampledDataSource::Time> times;
        return value->GetContributingSampleTimesForInterval(std::numeric_limits<float>::lowest(),
                                                            std::numeric_limits<float>::max(), &times);
    };
    const auto held = [&](TfToken const& key) -> VtValue {
        if (const auto found = _held.find(key); found != _held.end() && !varies(key)) {
            return found->second;
        }
        VtValue value = delegate->Get(id, key);
        if (!varies(key)) {
            _held[key] = value;
        } else {
            _held.erase(key);
        }
        return value;
    };
    // WHAT THE BOUND MATERIAL SAYS, over AtheneaSplatLightingAPI's arrays
    // wherever it says something: the primvar a reader names, one value a
    // particle, or the input's own value, one for all of them (held, so the
    // same value is the same array and nothing is uploaded again). Which
    // array is which is all that is decided here; the values go to the
    // device as they are. True where it said anything.
    // What became of the bound material, said when it changes and not every
    // time the arrays are read.
    const auto say = [&](std::string line) {
        if (line != _materialSaid) {
            athenea::log::info("hdAthenea: {}: {}", id.GetString(), line);
            _materialSaid = std::move(line);
        }
    };
    const auto applyMaterial = [&](athenea::usd::ParticleFieldArrays& arrays) {
        const SdfPath material = GetMaterialId();
        if (material.IsEmpty()) {
            return false;
        }
        const VtValue resource = delegate->GetMaterialResource(material);
        if (!resource.IsHolding<HdMaterialNetworkMap>()) {
            say("its bound material " + material.GetString() + " has no network; not read");
            return false;
        }
        const athenea::usd::SplatMaterialChannels channels = athenea::usd::splatMaterialChannels(
            HdConvertToHdMaterialNetwork2(resource.UncheckedGet<HdMaterialNetworkMap>()));
        if (channels.surface.empty()) {
            say("the surface of its bound material " + material.GetString() +
                " is not one a gaussian is read from; not read");
            return false;
        }
        size_t particles = 0;
        (void)athenea::usd::streamOf(arrays.positions, &particles);
        bool said = false;
        // A constant, as the one-element array the streams read for all.
        const auto constant = [&](const char* name, VtValue made) {
            const TfToken key(std::string("__material:") + name);
            if (const auto found = _held.find(key); found != _held.end() && found->second == made) {
                return found->second;
            }
            _held[key] = made;
            return made;
        };
        const auto read = [&](const athenea::usd::SplatMaterialInput& input, const char* name, uint32_t width,
                              uint32_t uniformBit, VtValue& into) {
            if (input.unreadable) {
                athenea::log::info("hdAthenea: {}: the material's {} is not a primvar reader; a gaussian is not "
                                   "textured, and keeps its own",
                                   id.GetString(), name);
                return;
            }
            if (!input.primvar.empty()) {
                VtValue value = held(TfToken(input.primvar));
                if (athenea::usd::streamOf(value).values() < uint64_t{particles} * width) {
                    athenea::log::warn("hdAthenea: {}: the material's {} reads '{}', which is not {} float(s) a "
                                       "particle; not read",
                                       id.GetString(), name, input.primvar, width);
                    return;
                }
                into = std::move(value);
                arrays.uniform &= ~uniformBit;
                said = true;
                return;
            }
            if (input.constant.IsEmpty() || uniformBit == 0) {
                return;
            }
            VtValue one;
            if (width == 1 && input.constant.CanCast<float>()) {
                one = VtValue(VtFloatArray(1, VtValue::Cast<float>(input.constant).UncheckedGet<float>()));
            } else if (width == 3 && input.constant.CanCast<GfVec3f>()) {
                one = VtValue(VtVec3fArray(1, VtValue::Cast<GfVec3f>(input.constant).UncheckedGet<GfVec3f>()));
            }
            if (one.IsEmpty()) {
                return;
            }
            into = constant(name, std::move(one));
            arrays.uniform |= uniformBit;
            said = true;
        };
        using Arrays = athenea::usd::ParticleFieldArrays;
        read(channels.metallic, "metallic", 1, Arrays::kUniformMetallic, arrays.metallic);
        read(channels.roughness, "roughness", 1, Arrays::kUniformRoughness, arrays.roughness);
        read(channels.transmission, "transmission", 1, Arrays::kUniformTransmission, arrays.transmission);
        read(channels.normal, "normal", 3, 0, arrays.normals);
        read(channels.emission, "emission", 3, Arrays::kUniformEmission, arrays.emission);
        read(channels.baseColour, "base colour", 3, Arrays::kUniformBaseColour, arrays.baseColour);
        if (!arrays.baseColour.IsEmpty() && !channels.baseColour.primvar.empty()) {
            // A colour primvar carries the space USD resolved for it; none is
            // USD's linear Rec.709. A value is the material's, linear.
            const std::optional<bool> linear = athenea::usd::cloudColoursLinear(
                primvarColourSpace(delegate, id, TfToken(channels.baseColour.primvar)));
            arrays.baseColourSrgb = linear.has_value() && !*linear;
        }
        say("its bound material " + material.GetString() + " (" + channels.surface + ") " +
            (said ? "says what its gaussians are made of" : "says nothing a gaussian is made of"));
        return said;
    };
    // A BOUND MATERIAL: what the field says a gaussian is made of, in the
    // standard's place for it (usdVol: "a renderer may opt to use the
    // material description instead of the locally defined radiance").
    const bool materialDirty = (*dirtyBits & HdChangeTracker::DirtyMaterialId) != 0;
    if (materialDirty) {
        SetMaterialId(delegate->GetMaterialId(id));
    }
    bool materialSays = false;
    if ((*dirtyBits & (HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyPrimvar)) != 0 || materialDirty) {
        // The float attribute, or its half twin: kept as they come, halves
        // turned into floats on the device.
        const auto either = [&](TfToken const& full, TfToken const& half) {
            VtValue value = held(full);
            return athenea::usd::streamOf(value).empty() ? held(half) : value;
        };
        // A CLOUD WRITTEN BEFORE THE RENAME carries its rig, its relight and
        // its visibility field under `primvars:lrt:*`, which nothing here
        // reads: it drew still and unlit and said nothing. It says so, once.
        if (!_oldNamesChecked) {
            _oldNamesChecked = true;
            if (const HdSceneIndexBaseRefPtr index = delegate->GetRenderIndex().GetTerminalSceneIndex()) {
                for (TfToken const& name :
                     HdPrimvarsSchema::GetFromParent(index->GetPrim(id).dataSource).GetPrimvarNames()) {
                    if (TfStringStartsWith(name.GetString(), "lrt:")) {
                        athenea::log::warn("hdAthenea: {} carries lucabRTrender's names ({}), which athenea does not "
                                           "read: its rig, relight and visibility are ignored. `athenea migrate` "
                                           "writes a copy under athenea's",
                                           id.GetString(), name.GetString());
                        break;
                    }
                }
            }
        }
        athenea::usd::ParticleFieldArrays arrays;
        arrays.positions = either(UsdVolTokens->positions, UsdVolTokens->positionsh);
        arrays.orientations = either(UsdVolTokens->orientations, UsdVolTokens->orientationsh);
        arrays.scales = either(UsdVolTokens->scales, UsdVolTokens->scalesh);
        arrays.opacities = either(UsdVolTokens->opacities, UsdVolTokens->opacitiesh);
        VtValue degree = held(UsdVolTokens->radianceSphericalHarmonicsDegree);
        arrays.shDegree = degree.IsHolding<int>() ? degree.UncheckedGet<int>() : -1;   // unauthored: splatStreams
        arrays.shCoefficients = either(UsdVolTokens->radianceSphericalHarmonicsCoefficients,
                                       UsdVolTokens->radianceSphericalHarmonicsCoefficientsh);
        // AtheneaSplatLightingAPI's other two: what a relit gaussian reflects
        // with, which a cloud converted from a mesh knows and a capture does
        // not. Primvars, so they arrive without the namespace.
        static const TfToken kMetallic("athenea:splat:metallic");
        static const TfToken kRoughness("athenea:splat:roughness");
        static const TfToken kTransmission("athenea:splat:transmission");
        arrays.metallic = held(kMetallic);
        arrays.roughness = held(kRoughness);
        arrays.transmission = held(kTransmission);
        // AtheneaSplatCryptomatteAPI: the prim each gaussian came from, and the
        // names of those ids. A capture has neither.
        static const TfToken kCryptoObject("athenea:splat:cryptoObject");
        static const TfToken kCryptoManifest("athenea:splat:cryptoManifest");
        arrays.cryptoObject = held(kCryptoObject);
        static const TfToken kSubsurfaceIds("athenea:splat:subsurfaceIds");
        static const TfToken kSubsurfaceWeights("athenea:splat:subsurfaceWeights");
        arrays.subsurfaceIds = held(kSubsurfaceIds);
        arrays.subsurfaceWeights = held(kSubsurfaceWeights);
        // AtheneaSplatLightingAPI's transfer: what an environment puts on each
        // gaussian, so a cloud can be lit by a sky it was never baked under.
        static const TfToken kTransferDirect("athenea:splat:transferDirect");
        static const TfToken kTransferIndirect("athenea:splat:transferIndirect");
        arrays.transferDirect = held(kTransferDirect);
        arrays.transferIndirect = held(kTransferIndirect);
        static const TfToken kTransferReflected("athenea:splat:transferReflected");
        arrays.transferReflected = held(kTransferReflected);
        // The direct half as zonal lobes in each gaussian's frame, which turn
        // with it: what a cloud a skeleton carries keeps.
        static const TfToken kTransferZonal("athenea:splat:transferZonal");
        arrays.transferZonal = held(kTransferZonal);
        static const TfToken kLodGroup("athenea:lod:group");
        static const TfToken kLodCell("athenea:lod:cell");
        static const TfToken kLodThreshold("athenea:lod:threshold");
        arrays.lodGroup = tokenOf(delegate->Get(id, kLodGroup)).GetString();
        arrays.lodCell = floatOf(delegate->Get(id, kLodCell), 0.0F);
        arrays.lodThreshold = floatOf(delegate->Get(id, kLodThreshold), 1.0F);
        static const TfToken kThinWalled("athenea:splat:thinWalled");
        arrays.thinWalled = held(kThinWalled);
        static const TfToken kSchlickMetal("athenea:splat:schlickMetal");
        arrays.schlickMetal = held(kSchlickMetal);
        static const TfToken kMaterialRoughness("athenea:splat:materialRoughness");
        arrays.materialRoughness = held(kMaterialRoughness);
        static const TfToken kCurvature("athenea:splat:curvature");
        arrays.curvature = held(kCurvature);
        static const TfToken kShadowBits("athenea:splat:shadowBits");
        arrays.shadowBits = held(kShadowBits);
        // The shading normal a conversion keeps apart from the frame.
        static const TfToken kNormal("athenea:splat:normal");
        arrays.normals = held(kNormal);
        // The space its colours are in: light where it says so, a capture's
        // sRGB where it does not (common/color.slang, `cloudLight`).
        static const TfToken kLinear("athenea:splat:linear");
        arrays.linear = boolOf(held(kLinear), false);
        // And the light it gives off by itself, a lamp's shade or a screen.
        static const TfToken kEmission("athenea:splat:emission");
        arrays.emission = held(kEmission);
        // And how hard a merged disc's edge is (a hard surfel's p).
        static const TfToken kHardness("athenea:splat:hardness");
        arrays.hardness = held(kHardness);
        // A MEDIUM (proposal 105, what `athenea vdb2splat` writes): the
        // extinction's peak, the albedo and the temperature a gaussian, and
        // the medium's constants under the names a Volume gives them.
        static const TfToken kVolume("athenea:splat:volume");
        arrays.volume = boolOf(held(kVolume), false);
        if (arrays.volume) {
            static const TfToken kSigma("athenea:volume:sigma");
            static const TfToken kAlbedo("athenea:volume:albedo");
            static const TfToken kTemperature("athenea:volume:temperature");
            arrays.volumeSigma = held(kSigma);
            arrays.volumeAlbedo = held(kAlbedo);
            arrays.volumeTemperature = held(kTemperature);
            static const TfToken kDensityScale("athenea:densityScale");
            static const TfToken kMediumAlbedo("athenea:albedo");
            static const TfToken kAnisotropy("athenea:anisotropy");
            static const TfToken kMediumEmission("athenea:volume:emission");
            static const TfToken kEmissionScale("athenea:volume:emissionScale");
            static const TfToken kTemperatureScale("athenea:volume:temperatureScale");
            static const TfToken kTemperatureOffset("athenea:volume:temperatureOffset");
            athenea::render::SplatVolume& look = arrays.volumeLook;
            look.densityScale = floatOf(delegate->Get(id, kDensityScale), look.densityScale);
            look.albedo = vec3Of(delegate->Get(id, kMediumAlbedo), look.albedo);
            look.anisotropy = floatOf(delegate->Get(id, kAnisotropy), look.anisotropy);
            look.emission = vec3Of(delegate->Get(id, kMediumEmission), look.emission);
            look.emissionScale = floatOf(delegate->Get(id, kEmissionScale), look.emissionScale);
            look.temperatureScale = floatOf(delegate->Get(id, kTemperatureScale), look.temperatureScale);
            look.temperatureOffset = floatOf(delegate->Get(id, kTemperatureOffset), look.temperatureOffset);
            static const TfToken kOctaves("athenea:volume:octaves");
            const VtValue octaves = delegate->Get(id, kOctaves);
            if (octaves.IsHolding<int>()) {
                look.octaves = static_cast<uint32_t>(std::clamp(octaves.UncheckedGet<int>(), 1, 16));
            }
        }
        // And what its material layered over the base: specular, coat, sheen.
        static const TfToken kSpecularWeight("athenea:splat:specularWeight");
        static const TfToken kSpecularColour("athenea:splat:specularColor");
        static const TfToken kSpecularIor("athenea:splat:specularIor");
        static const TfToken kCoatWeight("athenea:splat:coatWeight");
        static const TfToken kCoatRoughness("athenea:splat:coatRoughness");
        static const TfToken kCoatIor("athenea:splat:coatIor");
        static const TfToken kSheenColour("athenea:splat:sheenColor");
        static const TfToken kSheenRoughness("athenea:splat:sheenRoughness");
        arrays.specularWeight = held(kSpecularWeight);
        arrays.specularColour = held(kSpecularColour);
        arrays.specularIor = held(kSpecularIor);
        arrays.coatWeight = held(kCoatWeight);
        arrays.coatRoughness = held(kCoatRoughness);
        arrays.coatIor = held(kCoatIor);
        arrays.sheenColour = held(kSheenColour);
        arrays.sheenRoughness = held(kSheenRoughness);
        static const TfToken kCoatDarkening("athenea:splat:coatDarkening");
        arrays.coatDarkening = held(kCoatDarkening);
        // THE LAMPS' LAYERS, one primvar a group, named after it: whatever
        // the field carries under the prefix, in the order Hydra lists them.
        static const std::string kLightLayer = "athenea:splat:lightLayer:";
        for (const HdInterpolation interpolation :
             {HdInterpolationVertex, HdInterpolationVarying, HdInterpolationUniform, HdInterpolationFaceVarying,
              HdInterpolationConstant}) {
            for (const HdPrimvarDescriptor& primvar : delegate->GetPrimvarDescriptors(id, interpolation)) {
                const std::string& name = primvar.name.GetString();
                if (name.size() > kLightLayer.size() && name.compare(0, kLightLayer.size(), kLightLayer) == 0) {
                    arrays.lightLayers.emplace_back(name.substr(kLightLayer.size()), held(primvar.name));
                }
            }
        }
        const VtValue manifest = held(kCryptoManifest);
        if (manifest.IsHolding<std::string>()) {
            arrays.cryptoManifest = manifest.UncheckedGet<std::string>();
        } else if (manifest.IsHolding<TfToken>()) {
            arrays.cryptoManifest = manifest.UncheckedGet<TfToken>().GetString();
        }
        // AtheneaSplatSkinningAPI: the rig, if a skeleton carries this cloud. The
        // first three do not change over time and the fourth is the only
        // thing that does, which is what makes an animated cloud cost four
        // kilobytes a frame instead of tens of megabytes.
        static const TfToken kJointIndices("athenea:splat:jointIndices");
        static const TfToken kJointWeights("athenea:splat:jointWeights");
        static const TfToken kGeomBind("athenea:splat:geomBindTransform");
        static const TfToken kXforms("athenea:splat:skinningXforms");
        arrays.jointIndices = held(kJointIndices);
        arrays.jointWeights = held(kJointWeights);
        static const TfToken kJointWeightGradients("athenea:splat:jointWeightGradients");
        arrays.jointWeightGradients = held(kJointWeightGradients);
        arrays.geomBindTransform = held(kGeomBind);
        arrays.skinningXforms = held(kXforms);
        // SkelBindingAPI, the specification's own binding, where the cloud
        // carries that instead: the same influences and bind transform under
        // UsdSkel's names, any number of joints a gaussian. The joints'
        // transforms arrive under `athenea:splat:skinningXforms` either way --
        // authored, as a cloud's cache of them, or put there by
        // HdAtheneaSkelSplatSceneIndex out of the bound Skeleton's animation.
        static const TfToken kSkelIndices("skel:jointIndices");
        static const TfToken kSkelWeights("skel:jointWeights");
        static const TfToken kSkelBind("skel:geomBindTransform");
        static const TfToken kSkelMethod("skel:skinningMethod");
        if (!arrays.jointIndices.IsHolding<VtIntArray>()) {
            arrays.jointIndices = held(kSkelIndices);
            arrays.jointWeights = held(kSkelWeights);
            if (!arrays.geomBindTransform.IsHolding<GfMatrix4d>()) {
                arrays.geomBindTransform = held(kSkelBind);
            }
            if (arrays.jointIndices.IsHolding<VtIntArray>() &&
                tokenOf(held(kSkelMethod)) == TfToken("dualQuaternion")) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    athenea::log::warn("hdAthenea: {} asks for dual quaternion skinning; a cloud is skinned by linear "
                                   "blend here",
                                   id.GetString());
                }
            }
        }
        // AND WHERE THE SHUTTER LEAVES THEM. Hydra hands back the authored
        // samples that bracket the shutter, at their own times, so the two
        // poses are usually a whole frame apart and the displacement between
        // them has to be scaled; `xformTime*` is what says by how much. Only
        // when a shutter is open: without one this is a `Get` and nothing
        // more, as it was.
        if (param->GetShutterClose() > param->GetShutterOpen()) {
            float times[2] = {0.0F, 0.0F};
            pxr::VtValue values[2];
            const size_t n = std::min(delegate->SamplePrimvar(id, kXforms, param->GetShutterOpen(),
                                                              param->GetShutterClose(), 2, times, values),
                                      size_t{2});
            if (n >= 2 && values[0] != values[1] && times[1] > times[0]) {
                arrays.skinningXforms = values[0];
                arrays.skinningXformsEnd = values[1];
                arrays.motionScale = static_cast<float>(
                    (param->GetShutterClose() - param->GetShutterOpen()) / (times[1] - times[0]));
            }
        }
        // AtheneaSplatVisibilityAPI: the baked fields, where `athenea visibility`
        // wrote them. Two arrays that never change over time.
        static const TfToken kVisibilityParts("athenea:splat:visibilityParts");
        static const TfToken kVisibilityTexels("athenea:splat:visibilityTexels");
        arrays.visibilityParts = held(kVisibilityParts);
        arrays.visibilityTexels = held(kVisibilityTexels);
        static const TfToken kVisibilityPartOf("athenea:splat:visibilityPartOf");
        arrays.visibilityPartOf = held(kVisibilityPartOf);
        static const TfToken kVisibilityAmbient("athenea:splat:visibilityAmbient");
        arrays.visibilityAmbient = held(kVisibilityAmbient);
        materialSays = applyMaterial(arrays);
        raw = std::move(arrays);
    }
    std::optional<athenea::render::SplatEdit> edit;
    std::optional<athenea::usd::StreamedAsset> asset;
    // Relit where the field says so; where it does not, where a bound
    // material says what its gaussians are made of. Only when the arrays were
    // read again, since that is when a material is looked at.
    std::optional<bool> relight;
    if (raw.has_value()) {
        relight = relightOf(delegate, id).value_or(materialSays);
    }
    if ((*dirtyBits & HdChangeTracker::DirtyPrimvar) != 0) {
        edit = editOf(delegate, id);
        asset = assetOf(delegate, id);
    }

    athenea::render::Mat4 transform;
    std::optional<athenea::render::Mat4> transformStep;
    const bool transformDirty = HdChangeTracker::IsTransformDirty(*dirtyBits, id);
    if (transformDirty) {
        transform = athenea::usd::fromUsd(delegate->GetTransform(id));
        // WHERE THE SHUTTER TAKES IT, as a mesh's transform is sampled: the
        // two bracketing samples, their difference scaled to the shutter, as
        // the skinning's is. Zero where nothing moves or no shutter is open.
        athenea::render::Mat4 step;
        step.m.fill(0.0);
        if (param->GetShutterClose() > param->GetShutterOpen()) {
            float times[2] = {0.0F, 0.0F};
            GfMatrix4d values[2];
            const size_t n = delegate->SampleTransform(id, static_cast<float>(param->GetShutterOpen()),
                                                       static_cast<float>(param->GetShutterClose()), 2, times,
                                                       values);
            if (n >= 2 && values[0] != values[n - 1] && times[n - 1] > times[0]) {
                const athenea::render::Mat4 start = athenea::usd::fromUsd(values[0]);
                const athenea::render::Mat4 end = athenea::usd::fromUsd(values[n - 1]);
                const double scale = (param->GetShutterClose() - param->GetShutterOpen()) /
                                     static_cast<double>(times[n - 1] - times[0]);
                for (size_t k = 0; k < 16; ++k) {
                    step.m[k] = (end.m[k] - start.m[k]) * scale;
                }
            }
        }
        transformStep = step;
    }
    std::optional<bool> visible;
    if (HdChangeTracker::IsVisibilityDirty(*dirtyBits, id)) {
        _UpdateVisibility(delegate, dirtyBits);
        visible = IsVisible() && HdAtheneaInstancersVisible(delegate, GetInstancerId());
    }
    engine->setSplats(id, std::move(raw), transformDirty ? &transform : nullptr, visible, edit, std::move(asset),
                      relight,
                      [&] {
                          const VtArray<TfToken> cats = delegate->GetCategories(id);
                          return std::vector<TfToken>(cats.begin(), cats.end());
                      }(),
                      litBodyOf(delegate, id), iorOf(delegate, id), transformStep, catcherOf(delegate, id),
                      lightCatcherOf(delegate, id));
    *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
}

void HdAtheneaParticleField::Finalize(HdRenderParam* renderParam) {
    if (auto* engine = static_cast<HdAtheneaRenderParam*>(renderParam)->GetEngine()) {
        engine->remove(GetId());
    }
}

PXR_NAMESPACE_CLOSE_SCOPE
