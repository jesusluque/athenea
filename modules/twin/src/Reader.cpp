// Copyright (c) 2026 jesus luque.
#include "athenea/twin/Twin.h"

#include <charconv>
#include <exception>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/relationship.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usdGeom/xformable.h>

PXR_NAMESPACE_USING_DIRECTIVE

namespace athenea::twin {

namespace {

/// An attribute's default (not a time sample: the baked demo's samples are
/// the package's own replay, not what the twin starts from).
template <typename T>
bool read(const UsdPrim& prim, const char* name, T& into) {
    const UsdAttribute attribute = prim.GetAttribute(TfToken(name));
    return attribute && attribute.Get(&into, UsdTimeCode::Default());
}

std::string text(const UsdPrim& prim, const char* name) {
    std::string value;
    if (read(prim, name, value)) {
        return value;
    }
    TfToken token;
    return read(prim, name, token) ? token.GetString() : std::string();
}

/// A float as the decimal it was written from: the file says 3.6, a float
/// holds 3.5999999046, and a range's end read that way refuses its own value.
double written(float value) {
    char digits[32];
    const std::to_chars_result end = std::to_chars(digits, digits + sizeof(digits), value);
    double exact = double(value);
    std::from_chars(digits, end.ptr, exact);
    return exact;
}

/// A number, whatever scalar type it was written as.
bool number(const UsdPrim& prim, const char* name, double& into) {
    const UsdAttribute attribute = prim.GetAttribute(TfToken(name));
    VtValue value;
    if (!attribute || !attribute.Get(&value, UsdTimeCode::Default())) {
        return false;
    }
    if (value.IsHolding<double>()) into = value.UncheckedGet<double>();
    else if (value.IsHolding<float>()) into = written(value.UncheckedGet<float>());
    else if (value.IsHolding<int>()) into = double(value.UncheckedGet<int>());
    else if (value.IsHolding<bool>()) into = value.UncheckedGet<bool>() ? 1.0 : 0.0;
    else return false;
    return true;
}

std::vector<std::string> targets(const UsdPrim& prim, const char* name) {
    std::vector<std::string> out;
    SdfPathVector paths;
    const UsdRelationship rel = prim.GetRelationship(TfToken(name));
    if (rel && rel.GetTargets(&paths)) {
        for (const SdfPath& path : paths) {
            out.push_back(path.GetString());
        }
    }
    return out;
}

std::string target(const UsdPrim& prim, const char* name) {
    const std::vector<std::string> all = targets(prim, name);
    return all.empty() ? std::string() : all.front();
}

std::string idOf(const UsdPrim& prim) {
    const std::string id = text(prim, "twin:id");
    return id.empty() ? prim.GetName().GetString() : id;
}

Result<Twin> readStage(const std::filesystem::path& file) {
    const UsdStageRefPtr stage = UsdStage::Open(file.string());
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "twin: cannot open {}", file.string());
    }
    UsdPrim root = stage->GetDefaultPrim();
    if (!root) {
        for (const UsdPrim& prim : stage->GetPseudoRoot().GetChildren()) {
            root = prim;
            break;
        }
    }
    if (!root) {
        return Error::make(ErrorCode::InvalidArgument, "twin: {} has no root prim", file.string());
    }
    const UsdPrim function = root.GetChild(TfToken("Function"));
    if (!function) {
        return Error::make(ErrorCode::InvalidArgument, "twin: {} has no {}/Function: not a twin", file.string(),
                           root.GetPath().GetString());
    }
    Twin twin;
    twin.file = file;
    twin.id = root.GetName().GetString();
    twin.root = root.GetPath().GetString();
    read(function, "twin:api", twin.api);
    number(function, "twin:fps", twin.fps);
    double substeps = 20.0;
    if (number(function, "twin:substeps", substeps)) {
        twin.substeps = int(substeps);
    }
    twin.scriptJs = text(function, "twin:script:js");
    twin.scriptPython = text(function, "twin:script:python");
    twin.scriptSha256 = text(function, "twin:script:sha256");
    twin.scriptMatches = !twin.scriptSha256.empty() &&
                         sha256(twin.scriptPython + "\n" + twin.scriptJs) == twin.scriptSha256;
    twin.manifest = text(function, "twin:mcp:manifest");
    twin.compat = text(function, "twin:compat");
    twin.physics = text(function, "twin:physics");
    twin.sound = text(function, "twin:sound");
    // The finishes: declared in the root's customData, held by a variant set
    // of the root. Which of the declared ones the set has is the host's to
    // match (`blockOf`), where the JSON is read.
    {
        const VtValue declared = root.GetCustomDataByKey(TfToken("twin:variants"));
        if (declared.IsHolding<std::string>()) {
            twin.variants = declared.UncheckedGet<std::string>();
            const size_t at = twin.variants.find("\"set\"");
            const size_t open = at == std::string::npos ? at : twin.variants.find('"', twin.variants.find(':', at));
            const size_t close = open == std::string::npos ? open : twin.variants.find('"', open + 1);
            twin.variantSet = close == std::string::npos ? "colorway" : twin.variants.substr(open + 1, close - open - 1);
            UsdVariantSet set = root.GetVariantSet(twin.variantSet);
            twin.variantNames = set.GetVariantNames();
            twin.variant = set.GetVariantSelection();
        }
    }
    for (const UsdAttribute& attribute : function.GetAttributes()) {
        const std::string name = attribute.GetName().GetString();
        std::string value;
        if (!attribute.Get(&value, UsdTimeCode::Default())) {
            continue;
        }
        if (name.rfind("twin:doc:", 0) == 0) {
            twin.doc[name.substr(9)] = value;
        } else if (name == "twin:examples") {
            twin.doc["examples"] = value;
        } else if (name.rfind("twin:port:", 0) == 0) {
            twin.ports[name.substr(10)] = value;
        }
    }
    for (const UsdPrim& prim : function.GetChild(TfToken("Controls")).GetChildren()) {
        Control c;
        c.id = idOf(prim);
        c.kind = text(prim, "fab:kind");
        if (c.kind.empty()) {
            c.kind = "slider";
        }
        c.label = text(prim, "fab:label");
        c.description = text(prim, "fab:desc");
        GfVec2f range;
        if (read(prim, "fab:range", range)) {
            c.range = {written(range[0]), written(range[1])};
        }
        if (!number(prim, "twin:default", c.rest)) {
            number(prim, "fab:value", c.rest);
        }
        c.part = target(prim, "fab:part");
        c.joint = target(prim, "fab:joint");
        twin.controls.push_back(std::move(c));
    }
    for (const UsdPrim& prim : function.GetChild(TfToken("State")).GetChildren()) {
        State s;
        s.id = idOf(prim);
        s.unit = text(prim, "fab:unit");
        s.description = text(prim, "fab:desc");
        if (!number(prim, "twin:init", s.init)) {
            number(prim, "fab:value", s.init);
        }
        s.hasMin = number(prim, "twin:min", s.min);
        s.hasMax = number(prim, "twin:max", s.max);
        twin.states.push_back(std::move(s));
    }
    for (const UsdPrim& prim : function.GetChild(TfToken("Effects")).GetChildren()) {
        Effect e;
        e.name = prim.GetName().GetString();
        e.kind = text(prim, "fab:kind");
        e.expression = text(prim, "fab:expr");
        e.parameter = text(prim, "fab:param");
        e.state = target(prim, "fab:state");
        e.targets = targets(prim, "fab:target");
        GfVec3f colour;
        if (read(prim, "twin:color", colour)) {
            e.hasColour = true;
            e.colour = {double(colour[0]), double(colour[1]), double(colour[2])};
        }
        e.hasNits = number(prim, "twin:nits", e.nits);
        e.follow = targets(prim, "fab:follow");
        if (!e.targets.empty()) {
            for (const UsdPrim& child : stage->GetPrimAtPath(SdfPath(e.targets[0])).GetChildren()) {
                const std::string id = text(child, "info:id");
                if (id.empty() || e.shaders.count(id) != 0) {
                    continue;
                }
                e.shaders[id] = child.GetPath().GetString();
                for (const UsdAttribute& input : child.GetAttributes()) {
                    SdfPathVector sources;
                    if (input.GetConnections(&sources) && !sources.empty()) {
                        e.connected.push_back(input.GetPath().GetString());
                    }
                }
            }
        }
        number(prim, "twin:scaleBase", e.scaleBase);
        if (e.kind == "cable" || e.kind == "polyline") {
            e.arrayKey = text(prim, ("twin:" + e.kind + ":key").c_str());
            e.arrayMesh = text(prim, ("twin:" + e.kind + ":mesh").c_str());
        }
        twin.effects.push_back(std::move(e));
    }
    for (const UsdPrim& prim : root.GetChild(TfToken("Joints")).GetChildren()) {
        Joint j;
        j.name = prim.GetName().GetString();
        j.type = text(prim, "fab:type");
        if (j.type.empty()) {
            const std::string schema = prim.GetTypeName().GetString();
            j.type = schema == "PhysicsRevoluteJoint"    ? "revolute"
                     : schema == "PhysicsPrismaticJoint" ? "prismatic"
                     : schema == "PhysicsSphericalJoint" ? "ball"
                                                         : "fixed";
        }
        j.body0 = target(prim, "physics:body0");
        j.body1 = target(prim, "physics:body1");
        GfVec3f position;
        if (read(prim, "physics:localPos0", position)) {
            j.position = {double(position[0]), double(position[1]), double(position[2])};
        }
        GfQuatf rotation;
        if (read(prim, "physics:localRot0", rotation)) {
            const GfVec3f im = rotation.GetImaginary();
            j.rotation = {double(rotation.GetReal()), double(im[0]), double(im[1]), double(im[2])};
        }
        const bool lower = number(prim, "physics:lowerLimit", j.lower);
        const bool upper = number(prim, "physics:upperLimit", j.upper);
        j.limited = lower && upper;
        number(prim, "fab:rest", j.rest);
        number(prim, "fab:pitch", j.pitch);
        twin.joints.push_back(std::move(j));
    }
    for (const UsdPrim& prim : root.GetChild(TfToken("Bodies")).GetChildren()) {
        const UsdGeomXformable xformable(prim);
        bool resets = false;
        if (xformable && !xformable.GetOrderedXformOps(&resets).empty()) {
            twin.bodies.push_back(prim.GetPath().GetString());
            GfMatrix4d local(1.0);
            xformable.GetLocalTransformation(&local, &resets, UsdTimeCode::Default());
            std::array<double, 16> rest{};
            for (size_t r = 0; r < 4; ++r) {
                for (size_t c = 0; c < 4; ++c) {
                    rest[r * 4 + c] = local[int(c)][int(r)];   // OpenUSD's vectors are rows
                }
            }
            twin.bodyRest.push_back(rest);
        }
    }
    return twin;
}

}   // namespace

Result<Twin> readTwin(const std::filesystem::path& file) {
    // OpenUSD throws; this module's boundary does not.
    try {
        return readStage(file);
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::IoFailure, "twin: {}: {}", file.string(), e.what());
    }
}

}   // namespace athenea::twin
