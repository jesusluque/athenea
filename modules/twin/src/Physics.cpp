// Copyright (c) 2026 jesus luque.
#include "athenea/twin/Physics.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <vector>

#include <nlohmann/json.hpp>

#if ATHENEA_HAVE_MUJOCO
#include <mujoco/mujoco.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xformable.h>

PXR_NAMESPACE_USING_DIRECTIVE
#endif

namespace athenea::twin {

std::string physicsDeclaration(const Twin& twin) {
    if (!twin.physics.empty()) {
        return twin.physics;
    }
    // <flexo>/package/<id>/<id>.usda -> <flexo>/fab/objects/<id>/twin_physics.json
    const std::filesystem::path beside =
        twin.file.parent_path().parent_path().parent_path() / "fab" / "objects" / twin.id / "twin_physics.json";
    std::ifstream in(beside, std::ios::binary);
    if (!in) {
        return {};
    }
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

#if !ATHENEA_HAVE_MUJOCO

struct Physics::State {};
Physics::~Physics() = default;
Result<std::unique_ptr<Physics>> Physics::create(const std::filesystem::path&, const Twin&, const std::string&) {
    return Error(ErrorCode::Unsupported, "this build has no MuJoCo (ATHENEA_MUJOCO_ROOT)");
}
std::string Physics::call(const std::string&, const std::string&) { return "{}"; }
std::string Physics::description() const { return {}; }

#else

namespace {

using json = nlohmann::json;
constexpr double kPi = 3.14159265358979323846;

/// How a joint of the model answers to its name.
struct JointInfo {
    std::string unit;     ///< "deg" or "mm"
    double      rest = 0.0;
    double      scale = 1.0;   ///< the spec's units a MuJoCo unit: 180 / pi, or 1000
    std::string body;
    std::array<double, 3> pos{};
    std::array<double, 3> axis{1.0, 0.0, 0.0};
    int         id = -1;
    int         qadr = 0;
    int         dof = 0;
};

struct Servo {
    int    actuator = -1;
    double fmax = 0.0;
    double kp = 0.0;
    double kv = 0.0;
    bool   engaged = true;
    bool   hasTarget = false;
    double target = 0.0;
};

template <typename T>
bool get(const UsdPrim& prim, const char* name, T& into) {
    const UsdAttribute a = prim.GetAttribute(TfToken(name));
    return a && a.HasAuthoredValue() && a.Get(&into, UsdTimeCode::Default());
}

double number(const UsdPrim& prim, const char* name, double fallback, bool* found = nullptr) {
    const UsdAttribute a = prim.GetAttribute(TfToken(name));
    VtValue v;
    if (found != nullptr) *found = false;
    if (!a || !a.HasAuthoredValue() || !a.Get(&v, UsdTimeCode::Default())) {
        return fallback;
    }
    if (found != nullptr) *found = true;
    if (v.IsHolding<double>()) return v.UncheckedGet<double>();
    if (v.IsHolding<float>()) return double(v.UncheckedGet<float>());
    if (v.IsHolding<int>()) return double(v.UncheckedGet<int>());
    if (found != nullptr) *found = false;
    return fallback;
}

std::string text(const UsdPrim& prim, const char* name) {
    std::string s;
    if (get(prim, name, s)) return s;
    TfToken t;
    return get(prim, name, t) ? t.GetString() : std::string();
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

/// A mesh's convex hull by MuJoCo itself: its vertices (in `points`' frame)
/// and its volume. Empty where the points are flat or degenerate.
struct Hull {
    std::vector<double> vertices;
    double              volume = 0.0;
};

Hull hullOf(const std::vector<double>& points) {
    Hull hull;
    if (points.size() < 12) {
        return hull;
    }
    mjSpec* spec = mj_makeSpec();
    mjsMesh* mesh = mjs_addMesh(spec, nullptr);
    mjs_setName(mesh->element, "m");
    std::vector<float> verts(points.begin(), points.end());
    mjs_setFloat(mesh->uservert, verts.data(), int(verts.size()));
    mesh->inertia = mjMESH_INERTIA_CONVEX;
    mjsBody* body = mjs_addBody(mjs_findBody(spec, "world"), nullptr);
    mjsGeom* geom = mjs_addGeom(body, nullptr);
    geom->type = mjGEOM_MESH;
    mjs_setString(geom->meshname, "m");
    mjModel* model = mj_compile(spec, nullptr);
    if (model != nullptr && model->nmesh == 1 && model->mesh_graphadr[0] >= 0) {
        const int* graph = model->mesh_graph + model->mesh_graphadr[0];
        const int numvert = graph[0];
        const int numface = graph[1];
        const int* globalid = graph + 2 + numvert;
        const int* faces = graph + 2 + 2 * numvert + (numvert + 3 * numface);   // after edge_localid
        const float* v = model->mesh_vert + 3 * model->mesh_vertadr[0];
        // The compiled vertices stand in the mesh's own frame: back to the points'.
        const double* p0 = model->mesh_pos;
        const double* q = model->mesh_quat;
        const auto back = [&](int id, double out[3]) {
            const double local[3] = {double(v[3 * id]), double(v[3 * id + 1]), double(v[3 * id + 2])};
            mju_rotVecQuat(out, local, q);
            out[0] += p0[0];
            out[1] += p0[1];
            out[2] += p0[2];
        };
        double centre[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < numvert; ++i) {
            double p[3];
            back(globalid[i], p);
            hull.vertices.insert(hull.vertices.end(), p, p + 3);
            for (int k = 0; k < 3; ++k) centre[k] += p[k] / numvert;
        }
        double six = 0.0;
        for (int f = 0; f < numface; ++f) {
            double a[3];
            double b[3];
            double c[3];
            back(faces[3 * f], a);
            back(faces[3 * f + 1], b);
            back(faces[3 * f + 2], c);
            for (int k = 0; k < 3; ++k) {
                a[k] -= centre[k];
                b[k] -= centre[k];
                c[k] -= centre[k];
            }
            six += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) +
                   a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
        hull.volume = std::abs(six) / 6.0;
    }
    if (model != nullptr) {
        mj_deleteModel(model);
    }
    mj_deleteSpec(spec);
    return hull;
}

}   // namespace

struct Physics::State {
    mjModel* m = nullptr;
    mjData*  d = nullptr;
    int      nsub = 1;
    std::map<std::string, JointInfo> joints;
    std::vector<std::string>         jointOrder;
    std::map<std::string, Servo>     servos;
    std::vector<std::string>         bodies;
    std::vector<std::string>         geomBody;   ///< a geom's body, by geom id

    ~State() {
        if (d != nullptr) mj_deleteData(d);
        if (m != nullptr) mj_deleteModel(m);
    }

    void gains(Servo& s, bool on) const {
        m->actuator_gainprm[mjNGAIN * s.actuator] = on ? s.kp : 0.0;
        m->actuator_biasprm[mjNBIAS * s.actuator + 1] = on ? -s.kp : 0.0;
        m->actuator_biasprm[mjNBIAS * s.actuator + 2] = on ? -s.kv : 0.0;
        s.engaged = on;
    }

    json feedback(bool withJoints, bool withContacts) const {
        json out = json::object();
        if (withJoints) {
            for (const auto& [name, j] : joints) {
                out["phys." + name + ".q"] = j.rest + d->qpos[j.qadr] * j.scale;
                out["phys." + name + ".qd"] = d->qvel[j.dof] * j.scale;
                const auto servo = servos.find(name);
                if (servo != servos.end()) {
                    out["phys." + name + ".f"] = d->actuator_force[servo->second.actuator];
                }
            }
        }
        if (withContacts) {
            std::map<std::string, double> force;
            for (int i = 0; i < d->ncon; ++i) {
                mjtNum f6[6];
                mj_contactForce(m, d, i, f6);
                for (const int g : {d->contact[i].geom1, d->contact[i].geom2}) {
                    if (g >= 0 && size_t(g) < geomBody.size()) {
                        force[geomBody[size_t(g)]] += std::abs(f6[0]);
                    }
                }
            }
            for (const std::string& b : bodies) {
                const auto found = force.find(b);
                out["phys." + b + ".contact_N"] = found == force.end() ? 0.0 : found->second;
            }
        }
        return out;
    }
};

Physics::~Physics() = default;

Result<std::unique_ptr<Physics>> Physics::create(const std::filesystem::path& file, const Twin& twin,
                                                 const std::string& declaration) {
    json decl = json::parse(declaration.empty() ? "{}" : declaration, nullptr, false);
    if (!decl.is_object()) {
        decl = json::object();
    }
    if (decl.value("mode", std::string()) == "kinematic") {
        return Error(ErrorCode::Unsupported, decl.value("why", std::string("declared kinematic (twin:physics mode)")));
    }
    UsdStageRefPtr stage;
    try {
        stage = UsdStage::Open(file.string());
    } catch (const std::exception& e) {
        return Error(ErrorCode::IoFailure, e.what());
    }
    if (!stage) {
        return Error::make(ErrorCode::IoFailure, "cannot open {}", file.string());
    }
    const UsdPrim root = stage->GetPrimAtPath(SdfPath(twin.root));
    const UsdPrim bodiesPrim = root ? root.GetChild(TfToken("Bodies")) : UsdPrim();
    const UsdPrim jointsPrim = root ? root.GetChild(TfToken("Joints")) : UsdPrim();
    if (!bodiesPrim || !jointsPrim) {
        return Error(ErrorCode::Unsupported, "no /Bodies or /Joints: this package has no physics rig");
    }
    double mpu = UsdGeomGetStageMetersPerUnit(stage);
    if (!(mpu > 0.0)) mpu = 1.0;
    std::vector<std::string> names;
    std::map<std::string, UsdPrim> bprims;
    for (const UsdPrim& p : bodiesPrim.GetChildren()) {
        names.push_back(p.GetName().GetString());
        bprims[names.back()] = p;
    }
    struct Parent {
        std::string body;
        UsdPrim     joint;
        std::string type;
    };
    std::map<std::string, Parent> parentOf;
    const auto leaf = [](const SdfPath& p) { return p.GetName(); };
    for (const UsdPrim& p : jointsPrim.GetChildren()) {
        std::string type = text(p, "fab:type");
        if (type.empty()) {
            type = p.GetTypeName().GetString();
            for (const char* cut : {"Physics", "Joint"}) {
                const size_t at = type.find(cut);
                if (at != std::string::npos) type.erase(at, std::string(cut).size());
            }
            type = lower(type);
        }
        SdfPathVector b0;
        SdfPathVector b1;
        p.GetRelationship(TfToken("physics:body0")).GetTargets(&b0);
        p.GetRelationship(TfToken("physics:body1")).GetTargets(&b1);
        if (b1.empty() || b0.empty()) {
            continue;   // no body0: the joint that welds the root to the world
        }
        parentOf[leaf(b1[0])] = {leaf(b0[0]), p, type};
    }

    auto self = std::unique_ptr<Physics>(new Physics());
    self->state_ = std::make_unique<State>();
    State& st = *self->state_;
    st.nsub = std::max(decl.value("physics_substeps", 1), 1);
    const double dt = 1.0 / (twin.fps * twin.substeps * st.nsub);
    const double friction = decl.value("friction", 0.5);
    std::vector<double> solref;
    if (decl.contains("solref") && decl["solref"].is_array()) {
        solref = decl["solref"].get<std::vector<double>>();
    }

    mjSpec* spec = mj_makeSpec();
    const auto fail = [&](const std::string& why) -> Error {
        mj_deleteSpec(spec);
        return Error(ErrorCode::Unsupported, why);
    };
    spec->compiler.degree = 0;
    spec->option.timestep = dt;
    spec->option.integrator = mjINT_IMPLICITFAST;
    spec->option.iterations = 50;
    spec->option.ls_iterations = 20;
    spec->option.disableflags |= mjDSBL_WARMSTART;      // no dependence on the solver's history
    spec->option.disableflags |= mjDSBL_FILTERPARENT;

    std::map<std::string, mjsBody*> made;
    std::string broken;
    size_t hulls = 0;
    const auto addHull = [&](mjsBody* body, const std::string& name, const std::vector<double>& points) {
        const Hull hull = hullOf(points);
        const size_t count = hull.vertices.size() / 3;
        if (count < 4 || hull.volume < 1.0e-10) {
            return;   // flat (decals, labels): no collider
        }
        double c[3] = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < count; ++i) {
            for (size_t k = 0; k < 3; ++k) c[k] += hull.vertices[3 * i + k] / double(count);
        }
        double mean = 0.0;
        std::vector<double> radius(count);
        for (size_t i = 0; i < count; ++i) {
            const double dx = hull.vertices[3 * i] - c[0];
            const double dy = hull.vertices[3 * i + 1] - c[1];
            const double dz = hull.vertices[3 * i + 2] - c[2];
            radius[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
            mean += radius[i] / double(count);
        }
        double variance = 0.0;
        for (const double r : radius) variance += (r - mean) * (r - mean) / double(count);
        const std::string geomName = "hull_" + name;
        mjsGeom* geom = mjs_addGeom(body, nullptr);
        mjs_setName(geom->element, geomName.c_str());
        geom->density = 0.0;
        geom->friction[0] = friction;
        geom->friction[1] = 0.005;
        geom->friction[2] = 0.0001;
        geom->contype = 1;
        geom->conaffinity = 1;
        for (size_t k = 0; k < solref.size() && k < size_t(mjNREF); ++k) {
            geom->solref[k] = solref[k];
        }
        ++hulls;
        // A ball: a true sphere collides, and rolls, cleanly.
        if (count >= 20 && std::sqrt(variance) < 0.01 * mean &&
            std::abs(hull.volume / (4.0 / 3.0 * kPi * mean * mean * mean) - 1.0) < 0.1) {
            geom->type = mjGEOM_SPHERE;
            geom->size[0] = mean;
            geom->pos[0] = c[0];
            geom->pos[1] = c[1];
            geom->pos[2] = c[2];
            return;
        }
        mjsMesh* mesh = mjs_addMesh(spec, nullptr);
        mjs_setName(mesh->element, geomName.c_str());
        const std::vector<float> verts(hull.vertices.begin(), hull.vertices.end());
        mjs_setFloat(mesh->uservert, verts.data(), int(verts.size()));
        geom->type = mjGEOM_MESH;
        mjs_setString(geom->meshname, geomName.c_str());
    };

    // Every body's frame is the object's frame at rest.
    std::function<mjsBody*(const std::string&, int)> make = [&](const std::string& name, int depth) -> mjsBody* {
        const auto done = made.find(name);
        if (done != made.end()) return done->second;
        const auto prim = bprims.find(name);
        if (depth > 64 || prim == bprims.end()) {
            broken = "body '" + name + "': broken joint tree";
            return nullptr;
        }
        const auto parent = parentOf.find(name);
        mjsBody* above = parent == parentOf.end() ? mjs_findBody(spec, "world") : make(parent->second.body, depth + 1);
        if (above == nullptr) return nullptr;
        mjsBody* body = mjs_addBody(above, nullptr);
        mjs_setName(body->element, name.c_str());
        const UsdPrim& bp = prim->second;
        const double mass = number(bp, "physics:mass", 0.0);
        body->mass = std::max(mass, 1.0e-5);
        GfVec3f com(0.0F);
        const bool hasCom = get(bp, "physics:centerOfMass", com);
        for (int k = 0; k < 3; ++k) body->ipos[k] = hasCom ? double(com[size_t(k)]) * mpu : 0.0;
        GfVec3f inertia(0.0F);
        const bool hasInertia = get(bp, "physics:diagonalInertia", inertia);
        for (int k = 0; k < 3; ++k) {
            body->inertia[k] = hasInertia ? std::max(double(inertia[size_t(k)]) * mpu * mpu, 1.0e-10) : 1.0e-8;
        }
        body->explicitinertial = 1;
        if (parent != parentOf.end()) {
            const UsdPrim& jp = parent->second.joint;
            const std::string& type = parent->second.type;
            GfVec3f anchor(0.0F);
            get(jp, "physics:localPos0", anchor);
            GfQuatf rotation(1.0F);
            get(jp, "physics:localRot0", rotation);
            const double w = double(rotation.GetReal());
            const double x = double(rotation.GetImaginary()[0]);
            const double y = double(rotation.GetImaginary()[1]);
            const double z = double(rotation.GetImaginary()[2]);
            std::array<double, 3> axis = {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)};
            const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if (length > 0.0) {
                for (double& a : axis) a /= length;
            }
            bool hasLo = false;
            bool hasHi = false;
            const double lo = number(jp, "physics:lowerLimit", 0.0, &hasLo);
            const double hi = number(jp, "physics:upperLimit", 0.0, &hasHi);
            const double rest = number(jp, "fab:rest", 0.0);
            const bool hinge = type == "revolute" || type == "screw";
            if (hinge || type == "prismatic") {
                mjsJoint* joint = mjs_addJoint(body, nullptr);
                const std::string jointName = jp.GetName().GetString();
                mjs_setName(joint->element, jointName.c_str());
                joint->type = hinge ? mjJNT_HINGE : mjJNT_SLIDE;
                for (int k = 0; k < 3; ++k) {
                    joint->pos[k] = double(anchor[size_t(k)]) * mpu;
                    joint->axis[k] = axis[size_t(k)];
                }
                if (hasLo && hasHi) {
                    // A prismatic's limits are metres in USD; fab:rest is millimetres.
                    joint->range[0] = hinge ? (lo - rest) * kPi / 180.0 : lo * mpu - rest / 1000.0;
                    joint->range[1] = hinge ? (hi - rest) * kPi / 180.0 : hi * mpu - rest / 1000.0;
                    joint->limited = mjLIMITED_TRUE;
                }
                const double spring = number(jp, "fab:spring:k", 0.0);
                if (spring != 0.0) {
                    joint->stiffness[0] = spring;
                    joint->springref = (number(jp, "fab:spring:rest", 0.0) - rest) * (hinge ? kPi / 180.0 : 0.001);
                }
                joint->damping[0] = number(jp, "fab:damping", 0.0) + 1.0e-4;
                joint->frictionloss = number(jp, "fab:friction", 0.0);
                joint->armature = 1.0e-6;
                JointInfo info;
                info.unit = hinge ? "deg" : "mm";
                info.rest = rest;
                info.scale = hinge ? 180.0 / kPi : 1000.0;
                info.body = name;
                info.pos = {joint->pos[0], joint->pos[1], joint->pos[2]};
                info.axis = axis;
                st.joints[jointName] = info;
                st.jointOrder.push_back(jointName);
            }
        }
        // Collision: the convex hull of each of the body's meshes, in the object's frame.
        if (mass > 1.0e-4) {
            const GfMatrix4d bodyToWorld = UsdGeomXformable(bp).ComputeLocalToWorldTransform(UsdTimeCode::Default());
            const GfMatrix4d worldToBody = bodyToWorld.GetInverse();
            size_t k = 0;
            for (const UsdPrim& mp : UsdPrimRange(bp)) {
                if (mp.GetTypeName() != TfToken("Mesh")) continue;
                TfToken purpose;
                if (get(mp, "purpose", purpose) && purpose != TfToken("default") && !purpose.IsEmpty()) continue;
                VtArray<GfVec3f> points;
                if (!get(mp, "points", points) || points.size() < 4) continue;
                const GfMatrix4d rel =
                    UsdGeomXformable(mp).ComputeLocalToWorldTransform(UsdTimeCode::Default()) * worldToBody;
                const size_t all = points.size();
                const size_t take = std::min<size_t>(all, 4000);
                std::vector<double> at;
                at.reserve(take * 3);
                for (size_t i = 0; i < take; ++i) {
                    const size_t from = all > 4000 ? size_t(std::floor(double(i) * double(all - 1) / 3999.0)) : i;
                    const GfVec3d p = rel.Transform(GfVec3d(points[from]));
                    at.push_back(p[0] * mpu);
                    at.push_back(p[1] * mpu);
                    at.push_back(p[2] * mpu);
                }
                addHull(body, name + "#" + std::to_string(k), at);
                ++k;
            }
        }
        made[name] = body;
        st.bodies.push_back(name);
        return body;
    };
    for (const std::string& name : names) {
        if (make(name, 0) == nullptr) {
            return fail(broken);
        }
    }

    // Servos: a position actuator for every joint the twin drives (a control's, a joint effect's).
    std::set<std::string> passive;
    if (decl.contains("passive") && decl["passive"].is_array()) {
        for (const auto& j : decl["passive"]) passive.insert(j.get<std::string>());
    }
    struct Driven {
        bool control = false;
        bool button = false;
    };
    std::vector<std::pair<std::string, Driven>> driven;
    std::set<std::string> seen;
    for (const Control& c : twin.controls) {
        if (c.joint.empty()) continue;
        const std::string joint = c.joint.substr(c.joint.rfind('/') + 1);
        // A later control of the same joint takes it, as a dict's key does.
        const auto old = std::find_if(driven.begin(), driven.end(), [&](const auto& d) { return d.first == joint; });
        const Driven how{true, c.kind == "button"};
        if (old != driven.end()) old->second = how;
        else driven.emplace_back(joint, how);
        seen.insert(joint);
    }
    for (const Effect& e : twin.effects) {
        if (e.kind != "joint" || e.targets.empty()) continue;
        const std::string joint = e.targets[0].substr(e.targets[0].rfind('/') + 1);
        if (seen.insert(joint).second) driven.emplace_back(joint, Driven{false, false});
    }
    const double handN = decl.value("hand_N", 20.0);
    const double handNm = decl.value("hand_Nm", 1.0);
    const double fingerN = decl.value("finger_N", 4.0);
    for (const auto& [name, how] : driven) {
        const auto found = st.joints.find(name);
        if (found == st.joints.end() || passive.count(name) != 0) continue;
        const JointInfo& ji = found->second;
        double fmax = 0.0;
        if (ji.unit == "mm") {
            fmax = how.button ? fingerN : handN;
        } else if (decl.contains("hand_Nm")) {
            fmax = handNm * (how.button ? 0.2 : 1.0);
        } else {
            // A hand, or a finger, at the far side of the part.
            GfVec3f com(0.0F);
            get(bprims[ji.body], "physics:centerOfMass", com);
            double r[3];
            double along = 0.0;
            for (size_t k = 0; k < 3; ++k) {
                r[k] = double(com[k]) * mpu - ji.pos[k];
                along += r[k] * ji.axis[k];
            }
            double across = 0.0;
            for (size_t k = 0; k < 3; ++k) {
                const double v = r[k] - along * ji.axis[k];
                across += v * v;
            }
            fmax = (how.button ? fingerN : handN) * std::max(2.0 * std::sqrt(across), 0.02);
        }
        mjsActuator* actuator = mjs_addActuator(spec, nullptr);
        mjs_setName(actuator->element, ("servo_" + name).c_str());
        mjs_setString(actuator->target, name.c_str());
        actuator->trntype = mjTRN_JOINT;
        double kv = 0.0;
        mjs_setToPosition(actuator, 1.0, &kv, nullptr, nullptr, 0.0);   // the gains come below, from the inertia
        actuator->forcerange[0] = -fmax;
        actuator->forcerange[1] = fmax;
        actuator->forcelimited = mjLIMITED_TRUE;
        Servo servo;
        servo.fmax = fmax;
        st.servos[name] = servo;
    }

    // Contacts: the hulls are coarse, so pairs of bodies that touch or overlap at rest (a housing and the wheel
    // inside it) are excluded, and a body welded to its parent never meets it; contacts that motion makes stay.
    mjModel* first = mj_compile(spec, nullptr);
    if (first == nullptr) {
        return fail(std::string("MuJoCo model: ") + mjs_getError(spec));
    }
    {
        mjData* d0 = mj_makeData(first);
        mj_forward(first, d0);
        std::set<std::pair<std::string, std::string>> pairs;
        const auto bodyName = [&](int body) { return std::string(mj_id2name(first, mjOBJ_BODY, body)); };
        const double overlap = -decl.value("rest_overlap_mm", 0.05) / 1000.0;
        for (int i = 0; i < d0->ncon; ++i) {
            const mjContact& c = d0->contact[i];
            if (c.dist < overlap) {
                pairs.insert(std::minmax(bodyName(first->geom_bodyid[c.geom1]), bodyName(first->geom_bodyid[c.geom2])));
            }
        }
        for (int b = 1; b < first->nbody; ++b) {
            const int parent = first->body_parentid[b];
            if (first->body_jntnum[b] == 0 && parent > 0) {
                pairs.insert(std::minmax(bodyName(b), bodyName(parent)));
            }
        }
        for (const auto& [a, b] : pairs) {
            mjsExclude* exclude = mjs_addExclude(spec);
            mjs_setString(exclude->bodyname1, a.c_str());
            mjs_setString(exclude->bodyname2, b.c_str());
        }
        mj_deleteData(d0);
        mj_deleteModel(first);
    }
    st.m = mj_compile(spec, nullptr);
    if (st.m == nullptr) {
        return fail(std::string("MuJoCo model: ") + mjs_getError(spec));
    }
    mj_deleteSpec(spec);
    st.d = mj_makeData(st.m);
    mj_forward(st.m, st.d);
    for (auto& [name, ji] : st.joints) {
        ji.id = mj_name2id(st.m, mjOBJ_JOINT, name.c_str());
        ji.qadr = st.m->jnt_qposadr[ji.id];
        ji.dof = st.m->jnt_dofadr[ji.id];
    }
    st.geomBody.resize(size_t(st.m->ngeom));
    for (int g = 0; g < st.m->ngeom; ++g) {
        st.geomBody[size_t(g)] = mj_id2name(st.m, mjOBJ_BODY, st.m->geom_bodyid[g]);
    }

    // The servos' gains: critically damped at `servo_hz` on the joint's own inertia (the mass matrix's diagonal).
    const double step = st.m->opt.timestep;
    const double hz = std::min(decl.value("servo_hz", 15.0), 0.1 / step);
    std::vector<mjtNum> full(size_t(st.m->nv) * size_t(st.m->nv), 0.0);
    if (st.m->nv > 0) {
        mj_fullM(st.m, st.d, full.data());
    }
    const double omega2 = (2.0 * kPi * hz) * (2.0 * kPi * hz);
    const double cap = (0.5 / step) * (0.5 / step);
    for (auto& [name, servo] : st.servos) {
        const JointInfo& ji = st.joints[name];
        const int dof = ji.dof;
        double inertia = full[size_t(dof) * size_t(st.m->nv) + size_t(dof)];
        const double spring = st.m->jnt_stiffness[ji.id];
        // A servo beats the joint's dry friction within 0.5 mm or 0.5 degrees; where that is stiffer than the step
        // allows for this inertia, the joint takes armature (the hand's own, reflected).
        const double tolerance = ji.unit == "mm" ? 0.0005 : 0.5 * kPi / 180.0;
        const double kpMin = 2.0 * st.m->dof_frictionloss[dof] / tolerance;
        if (kpMin > inertia * cap) {
            st.m->dof_armature[dof] += kpMin / cap - inertia;
            inertia = kpMin / cap;
        }
        double kp = kpMin > inertia * omega2 ? std::max(kpMin, 0.0) : 0.0;
        kp = std::max(kp, 50.0 * st.m->dof_damping[dof]);   // damping over kp under 20 ms
        if (kp > inertia * cap) {
            st.m->dof_armature[dof] += kp / cap - inertia;
            inertia = kp / cap;
        }
        kp = std::min(std::max({kp, inertia * omega2, 20.0 * spring}), inertia * cap);
        servo.kp = kp;
        servo.kv = 2.0 * std::sqrt(kp * inertia);
        servo.actuator = mj_name2id(st.m, mjOBJ_ACTUATOR, ("servo_" + name).c_str());
        st.gains(servo, true);
    }
    (void)hulls;
    return self;
}

std::string Physics::description() const {
    const State& st = *state_;
    int spheres = 0;
    for (int g = 0; g < st.m->ngeom; ++g) spheres += st.m->geom_type[g] == mjGEOM_SPHERE ? 1 : 0;
    return std::to_string(st.bodies.size()) + " bodies, " + std::to_string(st.m->ngeom) + " geoms (" +
           std::to_string(spheres) + " spheres), " + std::to_string(st.m->nexclude) + " excluded pairs, " +
           std::to_string(st.joints.size()) + " joints, " + std::to_string(st.servos.size()) + " servos";
}

std::string Physics::call(const std::string& method, const std::string& argumentsJson) {
    State& st = *state_;
    if (method == "step") {
        for (int i = 0; i < st.nsub; ++i) {
            mj_step(st.m, st.d);
        }
        return "{}";
    }
    const json a = json::parse(argumentsJson.empty() ? "{}" : argumentsJson, nullptr, false);
    if (method == "set_targets") {
        std::set<std::string> off;
        if (a.is_object() && a.contains("off")) {
            for (const auto& j : a["off"]) off.insert(j.get<std::string>());
        }
        if (a.is_object() && a.contains("jv")) {
            for (const auto& [name, value] : a["jv"].items()) {
                const auto found = st.servos.find(name);
                if (found == st.servos.end() || !value.is_number()) continue;
                Servo& servo = found->second;
                const bool on = off.count(name) == 0;
                if (on != servo.engaged) st.gains(servo, on);
                if (!on) continue;
                const JointInfo& ji = st.joints[name];
                const double q = (value.get<double>() - ji.rest) / ji.scale;
                const bool limited = st.m->jnt_limited[ji.id] != 0;
                const double lo = limited ? st.m->jnt_range[2 * ji.id] : -1.0e9;
                const double hi = limited ? st.m->jnt_range[2 * ji.id + 1] : 1.0e9;
                st.d->ctrl[servo.actuator] = std::min(std::max(q, lo), hi);
                servo.target = value.get<double>();
                servo.hasTarget = true;
            }
        }
        return "{}";
    }
    if (method == "joint_values") {
        json out = json::object();
        for (const auto& [name, ji] : st.joints) {
            out[name] = ji.rest + st.d->qpos[ji.qadr] * ji.scale;
        }
        return out.dump();
    }
    if (method == "feedback") {
        return st.feedback(a.is_object() && a.value("joints", false), a.is_object() && a.value("contacts", false))
            .dump();
    }
    if (method == "reset") {
        mj_resetData(st.m, st.d);
        mj_forward(st.m, st.d);
        for (auto& [name, servo] : st.servos) {
            servo.hasTarget = false;
            if (!servo.engaged) st.gains(servo, true);
        }
        return "{}";
    }
    if (method == "summary") {
        const json fb = st.feedback(true, true);
        json joints = json::object();
        for (const auto& [name, ji] : st.joints) {
            const auto servo = st.servos.find(name);
            json e = {{"q", fb["phys." + name + ".q"]}, {"qd", fb["phys." + name + ".qd"]}, {"unit", ji.unit},
                      {"mode", servo == st.servos.end() ? "passive" : servo->second.engaged ? "servo" : "free"}};
            if (servo != st.servos.end()) {
                const double force = fb["phys." + name + ".f"].get<double>();
                e["target"] = servo->second.hasTarget ? json(servo->second.target) : json(nullptr);
                e["force"] = force;
                e["force_max"] = servo->second.fmax;
                e["saturated"] = std::abs(force) >= 0.999 * servo->second.fmax;
            }
            joints[name] = std::move(e);
        }
        json contacts = json::object();
        for (const std::string& b : st.bodies) {
            const double n = fb["phys." + b + ".contact_N"].get<double>();
            if (n > 1.0e-6) contacts[b] = n;
        }
        return json{{"engine", std::string("mujoco ") + mj_versionString() + " (native)"},
                    {"dt", st.m->opt.timestep}, {"joints", joints}, {"contacts", contacts},
                    {"bodies", st.bodies.size()}, {"geoms", st.m->ngeom}}
            .dump();
    }
    return "{}";
}

#endif   // ATHENEA_HAVE_MUJOCO

}   // namespace athenea::twin
