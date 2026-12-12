// Copyright (c) 2026 jesus luque.
//
// "Athenea 3DGS": a gaussian splat cloud drawn by athenea's rasteriser, as an
// OpenFX generator a compositor (Nuke) puts in its graph.
//
// The node draws one cloud through one camera at the project's format and the
// frame's time, as linear premultiplied RGBA floats -- what a comp merges --
// with nothing of the engine in the host's process (RenderServer.h says why).
//
// THE CAMERA. A comp's camera is a node with a translate, a rotate in some
// order, a focal length and an aperture; the knobs here are those, so a
// Camera node's are linked to them by expression and the cloud moves with the
// plate. The matrix is built as Nuke builds its own: scale, then rotation in
// the order chosen (ZXY by default, Nuke's), then translation; looking down
// -z with +y up.
//
// THE LAYERS. Beside the colour a frame carries its depth (view z), P (where
// each pixel lies in the world) and the Cryptomatte's three layers. A host
// that takes planes (Natron, through OpenFX's multi-plane extension) gets
// them all as layers of the one output; one that does not (Nuke takes only
// its own planes from an OpenFX node) shows the layer the `output` knob picks
// in RGBA. Only the layers the host asks for are drawn and read back.
//
// THE SKY. A relightable cloud (a transfer) is lit by the stage's domes: the
// `sky` knob puts another image on all of them, turned by `sky_rotation`, and
// `sky_visible` off keeps the background transparent for a comp while the sky
// still lights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "RenderServer.h"
#include "nuke/fnOfxExtensions.h"
#include "ofxNatron.h"
#include "ofxsImageEffect.h"

namespace {

constexpr const char* kPluginId = "uk.co.lucab.athenea.splats";
constexpr const char* kCloud = "cloud";
constexpr const char* kTranslate = "translate";
constexpr const char* kRotate = "rotate";
constexpr const char* kRotOrder = "rot_order";
constexpr const char* kFocal = "focal";
constexpr const char* kHaperture = "haperture";
constexpr const char* kVaperture = "vaperture";
constexpr const char* kNear = "near";
constexpr const char* kFar = "far";
constexpr const char* kTimeOffset = "time_offset";
constexpr const char* kSky = "sky";
constexpr const char* kSkyRotation = "sky_rotation";
constexpr const char* kSkyVisible = "sky_visible";
constexpr const char* kOutput = "output";
constexpr const char* kTechnique = "technique";
constexpr const char* kViewerPaths = "viewer_paths";
constexpr const char* kRenderPaths = "render_paths";
constexpr const char* kBounces = "bounces";
constexpr const char* kDenoise = "denoise";
constexpr const char* kStageCamera = "stage_camera";
constexpr const char* kMotionBlur = "motion_blur";
constexpr const char* kGroups = "groups";
constexpr const char* kGlass = "glass";
constexpr const char* kLod = "lod";
constexpr const char* kShootTo = "shoot_to";
constexpr const char* kShoot = "shoot";
constexpr const char* kReload = "reload";
constexpr const char* kEyeSeparation = "eye_separation";
constexpr const char* kFromStage = "from_stage";
constexpr const char* kStageSky = "stage_sky";

/// "a=1; b=0.5 ,c=1,2,3" into its entries, each trimmed: a neural scene's
/// groups of lights as one knob holds them. A comma inside an entry belongs
/// to its colour, so entries are split on ';' alone, or on ',' where what
/// follows names the next group.
std::vector<std::string> groupsOf(const std::string& text) {
    std::vector<std::string> entries;
    std::string current;
    const auto flush = [&] {
        const size_t a = current.find_first_not_of(" \t");
        const size_t b = current.find_last_not_of(" \t");
        if (a != std::string::npos) entries.push_back(current.substr(a, b - a + 1));
        current.clear();
    };
    for (size_t k = 0; k < text.size(); ++k) {
        const char c = text[k];
        if (c == ';' || c == '\n') {
            flush();
            continue;
        }
        if (c == ',') {
            // Another group if a '=' comes before the next ',' or ';'.
            const size_t next = text.find_first_of(",;\n", k + 1);
            const size_t eq = text.find('=', k + 1);
            if (eq != std::string::npos && (next == std::string::npos || eq < next)) {
                flush();
                continue;
            }
        }
        current += c;
    }
    flush();
    return entries;
}
constexpr const char* kOrders[] = {"XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"};

/// A LAYER OF THE FRAME: its name as the server knows it ("" for the two the
/// frame always carries), as a host shows it, and its channels.
struct Layer {
    const char* server;
    const char* name;
    const char* channels[4];
    int         count;
};
constexpr Layer kLayers[] = {
    {"", "rgba", {"R", "G", "B", "A"}, 4},
    {"", "depth", {"Z", nullptr, nullptr, nullptr}, 1},
    {"P", "P", {"X", "Y", "Z", "A"}, 4},
    {"CryptoObject00", "CryptoObject00", {"R", "G", "B", "A"}, 4},
    {"CryptoObject01", "CryptoObject01", {"R", "G", "B", "A"}, 4},
    {"CryptoObject02", "CryptoObject02", {"R", "G", "B", "A"}, 4},
};
constexpr int kLayerCount = static_cast<int>(sizeof(kLayers) / sizeof(kLayers[0]));
constexpr int kDepthLayer = 1;

/// A layer as the multi-plane extension names one: the colour is Foundry's
/// plane, the others Natron's custom planes -- the plane, its label, each
/// channel (ofxNatron.h).
std::string planeOf(const Layer& layer) {
    if (std::strcmp(layer.name, "rgba") == 0) return kFnOfxImagePlaneColour;
    std::string plane =
        std::string(kNatronOfxImageComponentsPlaneName) + layer.name + kNatronOfxImageComponentsPlaneLabel + layer.name;
    for (int c = 0; c < layer.count; ++c) {
        plane += std::string(kNatronOfxImageComponentsPlaneChannel) + layer.channels[c];
    }
    return plane;
}

/// Which of kLayers a plane the host asks for is, or -1. By the plane's name:
/// a host spells the rest its own way (Natron adds a channels label).
int layerOfPlane(const std::string& plane) {
    if (plane == kFnOfxImagePlaneColour) return 0;
    std::string name;
    std::string label;
    std::string channelsLabel;
    std::vector<std::string> channels;
    if (!OFX::extractCustomPlane(plane, &name, &label, &channelsLabel, &channels)) return -1;
    for (int k = 1; k < kLayerCount; ++k) {
        if (name == kLayers[k].name) return k;
    }
    return -1;
}

using Mat = std::array<double, 16>;

Mat multiply(const Mat& a, const Mat& b) {
    Mat out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) sum += a[r * 4 + k] * b[k * 4 + c];
            out[r * 4 + c] = sum;
        }
    }
    return out;
}

Mat rotationAbout(char axis, double degrees) {
    const double t = degrees * std::numbers::pi / 180.0;
    const double c = std::cos(t);
    const double s = std::sin(t);
    switch (axis) {
        case 'X': return {1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1};
        case 'Y': return {c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0, 0, 0, 0, 1};
        default: return {c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    }
}

/// Camera to world, as Nuke's Camera builds it: the rotations applied in the
/// order named (the first letter first), then the translation.
Mat cameraMatrix(const double translate[3], const double rotate[3], int order) {
    const char* letters = kOrders[order];
    Mat rotation{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (int k = 0; k < 3; ++k) {
        const char axis = letters[k];
        const double angle = rotate[axis - 'X'];
        rotation = multiply(rotationAbout(axis, angle), rotation);   // later rotations act after
    }
    rotation[3] = translate[0];
    rotation[7] = translate[1];
    rotation[11] = translate[2];
    return rotation;
}

/// Angles about X, Y and Z (degrees) of a camera to world whose rotation is
/// Rz Ry Rx -- order XYZ, X first -- with any scale divided out; `near` is
/// the previous frame's, so an angle never jumps by a turn between keys.
std::array<double, 3> anglesXyz(const Mat& m, const std::array<double, 3>& near) {
    double r[3][3];
    for (int c = 0; c < 3; ++c) {
        const double length =
            std::sqrt(m[c] * m[c] + m[4 + c] * m[4 + c] + m[8 + c] * m[8 + c]);
        for (int row = 0; row < 3; ++row) r[row][c] = length > 0.0 ? m[row * 4 + c] / length : 0.0;
    }
    const double toDegrees = 180.0 / std::numbers::pi;
    std::array<double, 3> out{};
    const double sy = std::clamp(-r[2][0], -1.0, 1.0);
    out[1] = std::asin(sy) * toDegrees;
    if (std::abs(sy) < 0.999999) {
        out[0] = std::atan2(r[2][1], r[2][2]) * toDegrees;
        out[2] = std::atan2(r[1][0], r[0][0]) * toDegrees;
    } else {   // looking straight up or down: the roll is all in X
        out[0] = std::atan2(-r[1][2], r[1][1]) * toDegrees;
        out[2] = 0.0;
    }
    for (int k = 0; k < 3; ++k) {
        while (out[k] - near[k] > 180.0) out[k] -= 360.0;
        while (out[k] - near[k] < -180.0) out[k] += 360.0;
    }
    return out;
}

class SplatEffect : public OFX::ImageEffect {
public:
    explicit SplatEffect(OfxImageEffectHandle handle) : ImageEffect(handle) {
        output_ = fetchClip(kOfxImageEffectOutputClipName);
        cloud_ = fetchStringParam(kCloud);
        translate_ = fetchDouble3DParam(kTranslate);
        rotate_ = fetchDouble3DParam(kRotate);
        order_ = fetchChoiceParam(kRotOrder);
        focal_ = fetchDoubleParam(kFocal);
        haperture_ = fetchDoubleParam(kHaperture);
        vaperture_ = fetchDoubleParam(kVaperture);
        near_ = fetchDoubleParam(kNear);
        far_ = fetchDoubleParam(kFar);
        timeOffset_ = fetchDoubleParam(kTimeOffset);
        sky_ = fetchStringParam(kSky);
        skyRotation_ = fetchDoubleParam(kSkyRotation);
        skyVisible_ = fetchBooleanParam(kSkyVisible);
        outputLayer_ = fetchChoiceParam(kOutput);
        technique_ = fetchChoiceParam(kTechnique);
        viewerPaths_ = fetchIntParam(kViewerPaths);
        renderPaths_ = fetchIntParam(kRenderPaths);
        bounces_ = fetchIntParam(kBounces);
        denoise_ = fetchBooleanParam(kDenoise);
        stageCamera_ = fetchStringParam(kStageCamera);
        motionBlur_ = fetchDoubleParam(kMotionBlur);
        groups_ = fetchStringParam(kGroups);
        glass_ = fetchBooleanParam(kGlass);
        lod_ = fetchDoubleParam(kLod);
        shootTo_ = fetchStringParam(kShootTo);
        eyeSeparation_ = fetchDoubleParam(kEyeSeparation);
        stageSky_ = fetchStringParam(kStageSky);
        if (getContext() == OFX::eContextGeneral || getContext() == OFX::eContextGenerator) {
            background_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        }
    }

    /// The buttons: a neural scene shot from the node's view, and the server
    /// started again (every file read anew).
    void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override {
        if (name == kReload) {
            {
                std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
                athenea::ofx::sharedServer().restart();
            }
            showStageSky(args.time);
            return;
        }
        if (name == kCloud) {
            showStageSky(args.time);
            return;
        }
        if (name == kFromStage) {
            cameraFromStage();
            return;
        }
        if (name != kShoot) return;
        std::string stage;
        cloud_->getValueAtTime(args.time, stage);
        std::string scene;
        shootTo_->getValue(scene);
        if (stage.empty() || scene.empty()) {
            sendMessage(OFX::Message::eMessageError, "", "Athenea 3DGS: Shoot wants a stage in Cloud and a .aths "
                                                        "directory in Shoot to.");
            return;
        }
        const OfxPointD size = getProjectSize();
        const athenea::ofx::FrameRequest view = requestAt(args.time, static_cast<uint32_t>(size.x),
                                                          static_cast<uint32_t>(size.y), 1.0, false);
        const auto number = [](double value) {
            char text[48];
            std::snprintf(text, sizeof text, "%.9g", value);
            return std::string(text);
        };
        const auto& m = view.camera.cameraToWorld;
        const double eye[3] = {m[3], m[7], m[11]};
        const double ahead[3] = {-m[2], -m[6], -m[10]};
        std::vector<std::string> command{
            "neural-scene", "shoot", stage, scene, "--camera", "ofx_" + std::to_string(static_cast<int>(args.time)),
            "--eye", number(eye[0]), number(eye[1]), number(eye[2]),
            "--target", number(eye[0] + ahead[0]), number(eye[1] + ahead[1]), number(eye[2] + ahead[2]),
            "--up", number(m[1]), number(m[5]), number(m[9]),
            // The scene's views are over a 24.576 mm aperture.
            "--focal", number(view.camera.focal * 24.576 / view.camera.haperture),
            "--size", std::to_string(view.width) + "x" + std::to_string(view.height),
            "--time", number(view.time),
            "--samples", std::to_string(view.pathTotal), "--bounces", std::to_string(view.pathBounces)};
        // Said either way: `shoot` denoises unless told not to.
        command.push_back(view.denoise ? "--denoise" : "--no-denoise");
        std::string lines;
        std::string error;
        bool done = false;
        {
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            done = athenea::ofx::sharedServer().command(command, lines, error);
        }
        if (!done) {
            sendMessage(OFX::Message::eMessageError, "", "Athenea 3DGS: the shoot failed: " + error);
            return;
        }
        sendMessage(OFX::Message::eMessageMessage, "",
                    "Athenea 3DGS: " + scene + " shot from this view. Put it in Cloud to draw the scene.\n" + lines);
    }

    /// THE STAGE'S OWN SKY IN THE SKY FIELD. An empty field draws the stage's
    /// dome as it is, which a panel showing nothing hid; so the field shows
    /// that image and its turn, and `stage_sky` remembers it was the stage's,
    /// so the next stage's replaces it. One the artist chose is left alone.
    void showStageSky(double time) {
        std::string cloud;
        cloud_->getValueAtTime(time, cloud);
        std::string shown;
        sky_->getValue(shown);
        std::string fromStage;
        stageSky_->getValue(fromStage);
        if (cloud.empty() || (!shown.empty() && shown != fromStage)) return;
        athenea::ofx::StageInfo info;
        std::string error;
        bool done = false;
        {
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            done = athenea::ofx::sharedServer().stageInfo(cloud, info, error);
        }
        if (!done) return;   // a neural scene, a file not there yet: nothing to show
        for (const athenea::ofx::StageInfo::Dome& dome : info.domes) {
            if (dome.texture.empty()) continue;
            sky_->setValue(dome.texture);
            skyRotation_->setValue(dome.rotation);
            stageSky_->setValue(dome.texture);
            return;
        }
        if (!shown.empty()) {   // the last stage's sky, and this one has none
            sky_->setValue(std::string{});
            stageSky_->setValue(std::string{});
        }
    }

    /// THE STAGE'S CAMERA TAKEN OUT INTO THE NODE'S: `stage_camera` (or the
    /// stage's first) keyed a frame over the timeline -- translate, rotate
    /// (order XYZ), focal length, aperture, clipping -- and `stage_camera`
    /// emptied, so the node draws through its own knobs, which a host's 3D
    /// camera can now be made from or linked to.
    void cameraFromStage() {
        std::string cloud;
        cloud_->getValue(cloud);
        std::string camera;
        stageCamera_->getValue(camera);
        double first = 0.0;
        double last = 0.0;
        timeLineGetBounds(first, last);
        std::vector<athenea::ofx::CameraKey> keys;
        std::string error;
        bool done = false;
        {
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            done = athenea::ofx::sharedServer().stageCamera(cloud, camera, first, last, keys, error);
        }
        if (!done || keys.empty()) {
            sendMessage(OFX::Message::eMessageError, "",
                        "Athenea 3DGS: no camera taken from the stage: " + (done ? std::string("no frames") : error));
            return;
        }
        beginEditBlock("Camera from stage");
        for (OFX::ValueParam* param : std::initializer_list<OFX::ValueParam*>{translate_, rotate_, focal_, haperture_,
                                                                              near_, far_}) {
            param->deleteAllKeys();
        }
        order_->setValue(0);   // XYZ: what anglesXyz takes apart
        std::array<double, 3> angles{};
        // A camera that does not move is set, not keyed a frame at a time.
        bool still = true;
        for (const athenea::ofx::CameraKey& key : keys) {
            const athenea::ofx::ViewCamera& a = key.camera;
            const athenea::ofx::ViewCamera& b = keys.front().camera;
            still = still && a.cameraToWorld == b.cameraToWorld && a.focal == b.focal && a.haperture == b.haperture &&
                    a.nearZ == b.nearZ && a.farZ == b.farZ;
        }
        if (still) keys.resize(1);
        for (const athenea::ofx::CameraKey& key : keys) {
            const Mat& m = key.camera.cameraToWorld;
            angles = anglesXyz(m, angles);
            if (still) {
                translate_->setValue(m[3], m[7], m[11]);
                rotate_->setValue(angles[0], angles[1], angles[2]);
                focal_->setValue(key.camera.focal);
                haperture_->setValue(key.camera.haperture);
                near_->setValue(key.camera.nearZ);
                far_->setValue(key.camera.farZ);
                continue;
            }
            translate_->setValueAtTime(key.time, m[3], m[7], m[11]);
            rotate_->setValueAtTime(key.time, angles[0], angles[1], angles[2]);
            focal_->setValueAtTime(key.time, key.camera.focal);
            haperture_->setValueAtTime(key.time, key.camera.haperture);
            near_->setValueAtTime(key.time, key.camera.nearZ);
            far_->setValueAtTime(key.time, key.camera.farZ);
        }
        stageCamera_->setValue(std::string{});
        endEditBlock();
        sendMessage(OFX::Message::eMessageLog, "",
                    "Athenea 3DGS: " + camera + " keyed over " + std::to_string(keys.size()) +
                        " frames into the Camera page.");
    }

    /// The planes this node makes, for a host that takes planes: all of them.
    OfxStatus getClipComponents(const OFX::ClipComponentsArguments&, OFX::ClipComponentsSetter& components) override {
        for (const Layer& layer : kLayers) {
            components.addClipPlane(*output_, planeOf(layer));
        }
        components.setPassThroughClip(nullptr, 0.0, 0);
        return kOfxStatOK;
    }

    void getClipPreferences(OFX::ClipPreferencesSetter& preferences) override {
        preferences.setOutputFrameVarying(true);
        preferences.setOutputPremultiplication(OFX::eImagePreMultiplied);
    }

    /// The project's format: a generator has no input to take one from.
    bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
        const OfxPointD size = getProjectSize();
        const OfxPointD offset = getProjectOffset();
        rod.x1 = offset.x;
        rod.y1 = offset.y;
        rod.x2 = offset.x + size.x;
        rod.y2 = offset.y + size.y;
        (void)args;
        return true;
    }

    void render(const OFX::RenderArguments& args) override {
        // The layers to fill and the images to fill them in: every plane the
        // host asked for, or, from a host without planes, the one image whose
        // RGBA shows the layer the `output` knob picks.
        struct Target {
            std::unique_ptr<OFX::Image> image;
            int                         layer = 0;
        };
        std::vector<Target> targets;
        if (OFX::getImageEffectHostDescription()->isMultiPlanar && !args.planes.empty()) {
            for (const std::string& plane : args.planes) {
                const int layer = layerOfPlane(plane);
                if (layer < 0) continue;
                Target target;
                target.image.reset(output_->fetchImagePlane(args.time, args.renderView, plane.c_str()));
                target.layer = layer;
                if (target.image) targets.push_back(std::move(target));
            }
        } else {
            Target target;
            target.image.reset(output_->fetchImage(args.time));
            outputLayer_->getValueAtTime(args.time, target.layer);
            if (target.image) targets.push_back(std::move(target));
        }
        if (targets.empty()) OFX::throwSuiteStatusException(kOfxStatFailed);
        const OfxRectI bounds = targets.front().image->getRegionOfDefinition();
        const int width = bounds.x2 - bounds.x1;
        const int height = bounds.y2 - bounds.y1;
        for (Target& target : targets) {
            if (target.image->getPixelDepth() != OFX::eBitDepthFloat) {
                OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
            }
            clear(*target.image, args.renderWindow);
        }

        std::string cloud;
        cloud_->getValueAtTime(args.time, cloud);
        if (cloud.empty() || width <= 0 || height <= 0) {
            return;   // nothing chosen yet: transparent frames
        }
        double aspect = targets.front().image->getPixelAspectRatio();
        if (!(aspect > 0.0) || !std::isfinite(aspect)) aspect = 1.0;
        // The viewer's frames take the fewer paths, a render's (a Write
        // node, a sequence) all of them.
        const bool interactive = args.interactiveRenderStatus || args.renderQualityDraft;
        athenea::ofx::FrameRequest request =
            requestAt(args.time, static_cast<uint32_t>(width), static_cast<uint32_t>(height), aspect, interactive);
        // STEREO. A host's views 0 and 1 (Nuke's left and right) are the
        // camera moved half the eye separation along its own x, either way;
        // a stage camera is the stage's and is not moved.
        const double separation = eyeSeparation_->getValueAtTime(args.time);
        if (separation > 0.0 && request.stageCamera.empty() && (args.renderView == 0 || args.renderView == 1)) {
            const double shift = (args.renderView == 0 ? -0.5 : 0.5) * separation;
            auto& m = request.camera.cameraToWorld;
            m[3] += shift * m[0];
            m[7] += shift * m[4];
            m[11] += shift * m[8];
        }
        for (const Target& target : targets) {
            const std::string server = kLayers[target.layer].server;
            // P is made from the node's own camera; a stage camera's
            // projection is the delegate's, and P is left empty.
            if (server == std::string("P") && !request.stageCamera.empty()) continue;
            if (!server.empty() && std::find(request.layers.begin(), request.layers.end(), server) == request.layers.end()) {
                request.layers.push_back(server);
            }
        }

        athenea::ofx::Frame frame;
        std::string error;
        {
            // One frame at a time to one server for the whole host: a host
            // renders frames on several threads and may make an instance for
            // each (Natron does), and a server per instance is one more copy
            // of the cloud loaded and on the device. The server answers one
            // call at once, and keeps the stage open between them.
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            if (!athenea::ofx::sharedServer().render(request, frame, error)) {
                sendMessage(OFX::Message::eMessageError, "", "Athenea 3DGS: " + error);
                OFX::throwSuiteStatusException(kOfxStatFailed);
            }
        }
        const OfxRectI& window = args.renderWindow;
        for (Target& target : targets) {
            const Layer& layer = kLayers[target.layer];
            if (layer.server[0] != '\0' && frame.layers.find(layer.server) == frame.layers.end()) continue;
            const float* source = layer.server[0] != '\0'     ? frame.layers[layer.server].data()
                                  : target.layer == kDepthLayer ? frame.depth.data()
                                                                : frame.rgba.data();
            const size_t from_channels = target.layer == kDepthLayer ? 1 : 4;
            const size_t channels = size_t(target.image->getPixelComponentCount());
            const size_t count = size_t(window.x2 - window.x1);
            for (int y = window.y1; y < window.y2; ++y) {
                if (abort()) return;
                auto* row = static_cast<float*>(target.image->getPixelAddress(window.x1, y));
                if (row == nullptr) continue;
                // Both bottom row first, so rows copy as they are.
                const size_t from = size_t(y - bounds.y1) * size_t(width) + size_t(window.x1 - bounds.x1);
                if (channels == from_channels) {
                    std::memcpy(row, source + from * channels, count * channels * sizeof(float));
                    continue;
                }
                // The depth shown in RGBA, by a host without planes: its one
                // value copied into every channel.
                for (size_t x = 0; x < count; ++x) {
                    for (size_t c = 0; c < channels; ++c) {
                        row[x * channels + c] = source[(from + x) * from_channels + std::min(c, from_channels - 1)];
                    }
                }
            }
        }
        // A PLATE UNDER THE RENDER, where one is wired: the frame over it,
        // premultiplied (out = frame + (1 - alpha) * plate), in the colour
        // only -- the other layers are the render's own.
        if (background_ != nullptr && background_->isConnected()) {
            std::unique_ptr<const OFX::Image> plate(background_->fetchImage(args.time));
            if (plate && plate->getPixelDepth() == OFX::eBitDepthFloat && plate->getPixelComponentCount() == 4) {
                for (Target& target : targets) {
                    if (target.layer != 0 || target.image->getPixelComponentCount() != 4) continue;
                    for (int y = window.y1; y < window.y2; ++y) {
                        auto* row = static_cast<float*>(target.image->getPixelAddress(window.x1, y));
                        if (row == nullptr) continue;
                        for (int x = window.x1; x < window.x2; ++x) {
                            const auto* under = static_cast<const float*>(plate->getPixelAddress(x, y));
                            if (under == nullptr) continue;
                            float* over = row + size_t(x - window.x1) * 4;
                            const float keep = 1.0F - over[3];
                            for (int c = 0; c < 4; ++c) over[c] += keep * under[c];
                        }
                    }
                }
            }
        }
    }

private:
    /// The frame asked for at `time` from the knobs: the camera, the lens
    /// (the vertical aperture from the image's own aspect unless one is set,
    /// as Nuke fits a camera to its format), the sky, how it is drawn.
    athenea::ofx::FrameRequest requestAt(double time, uint32_t width, uint32_t height, double aspect,
                                         bool interactive) {
        athenea::ofx::FrameRequest request;
        std::string cloud;
        cloud_->getValueAtTime(time, cloud);
        request.cloud = cloud;
        request.width = width;
        request.height = height;
        request.time = time + timeOffset_->getValueAtTime(time);
        double t[3];
        double r[3];
        translate_->getValueAtTime(time, t[0], t[1], t[2]);
        rotate_->getValueAtTime(time, r[0], r[1], r[2]);
        int order = 4;
        order_->getValueAtTime(time, order);
        request.camera.cameraToWorld = cameraMatrix(t, r, order);
        request.camera.focal = focal_->getValueAtTime(time);
        request.camera.haperture = haperture_->getValueAtTime(time);
        const double asked = vaperture_->getValueAtTime(time);
        request.camera.vaperture =
            asked > 0.0 ? asked : request.camera.haperture * height / (std::max(width, 1u) * aspect);
        request.camera.nearZ = near_->getValueAtTime(time);
        request.camera.farZ = far_->getValueAtTime(time);
        sky_->getValueAtTime(time, request.sky);
        request.skyRotation = skyRotation_->getValueAtTime(time);
        request.skyVisible = skyVisible_->getValueAtTime(time);
        int technique = 0;
        technique_->getValueAtTime(time, technique);
        request.technique = technique == 1 ? "rt" : "raster";
        const int paths = interactive ? viewerPaths_->getValueAtTime(time) : renderPaths_->getValueAtTime(time);
        request.pathTotal = static_cast<uint32_t>(std::max(paths, 1));
        request.pathBounces = static_cast<uint32_t>(std::max(bounces_->getValueAtTime(time), 0));
        request.denoise = denoise_->getValueAtTime(time) && !interactive;
        stageCamera_->getValueAtTime(time, request.stageCamera);
        const double shutter = motionBlur_->getValueAtTime(time);
        if (shutter > 0.0) {
            request.shutterOpen = -0.5 * shutter;
            request.shutterClose = 0.5 * shutter;
        }
        std::string groups;
        groups_->getValueAtTime(time, groups);
        request.groups = groupsOf(groups);
        request.glass = glass_->getValueAtTime(time);
        request.lod = lod_->getValueAtTime(time);
        return request;
    }

    static void clear(OFX::Image& image, const OfxRectI& window) {
        const size_t channels = size_t(image.getPixelComponentCount());
        for (int y = window.y1; y < window.y2; ++y) {
            if (void* row = image.getPixelAddress(window.x1, y)) {
                std::memset(row, 0, size_t(window.x2 - window.x1) * channels * sizeof(float));
            }
        }
    }

    OFX::Clip*         output_ = nullptr;
    OFX::StringParam*  cloud_ = nullptr;
    OFX::Double3DParam* translate_ = nullptr;
    OFX::Double3DParam* rotate_ = nullptr;
    OFX::ChoiceParam*  order_ = nullptr;
    OFX::DoubleParam*  focal_ = nullptr;
    OFX::DoubleParam*  haperture_ = nullptr;
    OFX::DoubleParam*  vaperture_ = nullptr;
    OFX::DoubleParam*  near_ = nullptr;
    OFX::DoubleParam*  far_ = nullptr;
    OFX::DoubleParam*  timeOffset_ = nullptr;
    OFX::StringParam*  sky_ = nullptr;
    OFX::DoubleParam*  skyRotation_ = nullptr;
    OFX::BooleanParam* skyVisible_ = nullptr;
    OFX::ChoiceParam*  outputLayer_ = nullptr;
    OFX::ChoiceParam*  technique_ = nullptr;
    OFX::IntParam*     viewerPaths_ = nullptr;
    OFX::IntParam*     renderPaths_ = nullptr;
    OFX::IntParam*     bounces_ = nullptr;
    OFX::BooleanParam* denoise_ = nullptr;
    OFX::StringParam*  stageCamera_ = nullptr;
    OFX::StringParam*  stageSky_ = nullptr;
    OFX::DoubleParam*  motionBlur_ = nullptr;
    OFX::StringParam*  groups_ = nullptr;
    OFX::BooleanParam* glass_ = nullptr;
    OFX::DoubleParam*  lod_ = nullptr;
    OFX::StringParam*  shootTo_ = nullptr;
    OFX::DoubleParam*  eyeSeparation_ = nullptr;
    OFX::Clip*         background_ = nullptr;
};

OFX::DoubleParamDescriptor* number(OFX::ImageEffectDescriptor& desc, OFX::PageParamDescriptor& page,
                                   const char* name, const char* label, const char* hint, double value,
                                   double low, double high) {
    OFX::DoubleParamDescriptor* param = desc.defineDoubleParam(name);
    param->setLabels(label, label, label);
    param->setScriptName(name);
    param->setHint(hint);
    param->setDefault(value);
    param->setDisplayRange(low, high);
    param->setAnimates(true);
    page.addChild(*param);
    return param;
}

}   // namespace

mDeclarePluginFactory(SplatEffectFactory, {}, {});

void SplatEffectFactory::describe(OFX::ImageEffectDescriptor& desc) {
    desc.setLabels("Athenea 3DGS", "Athenea 3DGS", "Athenea 3DGS");
    desc.setPluginGrouping("Athenea");
    desc.setPluginDescription(
        "A gaussian splat cloud drawn by athenea's rasteriser through the node's camera, at the project's "
        "format and the frame's time: linear premultiplied RGBA. The engine runs in a process of its own "
        "(athenea-mcp), so nothing of it is loaded into the host.");
    desc.addSupportedContext(OFX::eContextGenerator);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(false);
    desc.setSupportsTiles(false);   // a whole frame a render: the server draws whole frames
    desc.setTemporalClipAccess(false);
    desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
    // A view a render (stereo): the eye separation knob moves the camera.
    desc.setIsViewAware(true);
    // Every layer at once where the host takes planes: one draw makes them all.
    if (OFX::getImageEffectHostDescription()->isMultiPlanar) {
        desc.setIsMultiPlanar(true);
        desc.setPassThroughForNotProcessedPlanes(OFX::ePassThroughLevelBlockAllNonRenderedPlanes);
        desc.setRenderAllPlanes(true);
    }
}

void SplatEffectFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum context) {
    // A plate the render is laid over, where one is wired: optional, and
    // the format still the project's.
    {
        OFX::ClipDescriptor* source = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        source->addSupportedComponent(OFX::ePixelComponentRGBA);
        source->setOptional(true);
        source->setSupportsTiles(false);
        (void)context;
    }
    OFX::ClipDescriptor* output = desc.defineClip(kOfxImageEffectOutputClipName);
    output->addSupportedComponent(OFX::ePixelComponentRGBA);
    output->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Athenea");

    OFX::StringParamDescriptor* cloud = desc.defineStringParam(kCloud);
    cloud->setLabels("Cloud", "Cloud", "Cloud");
    cloud->setScriptName(kCloud);
    cloud->setHint("What is drawn: a USD stage (.usd/.usda/.usdc: meshes, lights, gaussians), a capture (.ply, "
                   ".splat, .spz, .sog), a .athc or .athz, a .athv video (its frame the cloud's time), a .vdb, or a "
                   "neural scene (a .aths directory).");
    cloud->setStringType(OFX::eStringTypeFilePath);
    cloud->setFilePathExists(false);   // a .aths is a directory
    cloud->setAnimates(false);
    page->addChild(*cloud);

    // THE CAMERA, a page of its own: the knobs a Camera node's are linked to.
    OFX::PageParamDescriptor* cameraPage = desc.definePageParam("Camera");

    OFX::Double3DParamDescriptor* translate = desc.defineDouble3DParam(kTranslate);
    translate->setLabels("Translate", "Translate", "Translate");
    translate->setScriptName(kTranslate);
    translate->setHint("Where the camera stands, in the cloud's units (link a Camera node's translate).");
    translate->setDefault(0.0, 0.0, 5.0);
    translate->setDoubleType(OFX::eDoubleTypePlain);
    cameraPage->addChild(*translate);

    OFX::Double3DParamDescriptor* rotate = desc.defineDouble3DParam(kRotate);
    rotate->setLabels("Rotate", "Rotate", "Rotate");
    rotate->setScriptName(kRotate);
    rotate->setHint("The camera's rotation in degrees about x, y and z (link a Camera node's rotate).");
    rotate->setDefault(0.0, 0.0, 0.0);
    rotate->setDoubleType(OFX::eDoubleTypeAngle);
    cameraPage->addChild(*rotate);

    OFX::ChoiceParamDescriptor* order = desc.defineChoiceParam(kRotOrder);
    order->setLabels("Rotation order", "Rotation order", "Rotation order");
    order->setScriptName(kRotOrder);
    order->setHint("The order the rotations apply in, first letter first: ZXY is Nuke's default.");
    for (const char* name : kOrders) order->appendOption(name);
    order->setDefault(4);
    order->setAnimates(false);
    cameraPage->addChild(*order);

    number(desc, *cameraPage, kFocal, "Focal length", "mm (link a Camera node's focal)", 50.0, 5.0, 300.0);
    number(desc, *cameraPage, kHaperture, "Horizontal aperture", "mm (link a Camera node's haperture)", 24.576, 1.0, 100.0);
    number(desc, *cameraPage, kVaperture, "Vertical aperture",
           "mm; 0 takes the format's aspect, as Nuke fits a camera to its format", 0.0, 0.0, 100.0);
    number(desc, *cameraPage, kNear, "Near", "near clipping plane, scene units", 0.1, 0.001, 10.0);
    number(desc, *cameraPage, kFar, "Far", "far clipping plane, scene units", 10000.0, 1.0, 100000.0);
    number(desc, *page, kTimeOffset, "Time offset",
           "added to the frame number to give the cloud's USD time (an animated, skinned cloud)", 0.0, -1000.0,
           1000.0);

    // THE HDR, a page of its own: the image every dome of the stage takes.
    OFX::PageParamDescriptor* hdrPage = desc.definePageParam("HDR");
    OFX::StringParamDescriptor* sky = desc.defineStringParam(kSky);
    sky->setLabels("Sky", "Sky", "Sky");
    sky->setScriptName(kSky);
    sky->setHint("An HDR image (lat-long .hdr or .exr) on every dome of the stage: a relightable (transfer) cloud is "
                 "lit by it. Opening a stage shows its own dome's image here (Reload shows it again); a stage with "
                 "no dome gets one, and an emptied field draws the stage's dome as it is.");
    sky->setStringType(OFX::eStringTypeFilePath);
    sky->setFilePathExists(true);
    sky->setAnimates(false);
    hdrPage->addChild(*sky);
    // Which sky the field was filled with from the stage, so the next stage's
    // replaces it and one chosen by hand is kept.
    OFX::StringParamDescriptor* stageSky = desc.defineStringParam(kStageSky);
    stageSky->setScriptName(kStageSky);
    stageSky->setIsSecret(true);
    stageSky->setAnimates(false);
    hdrPage->addChild(*stageSky);
    number(desc, *hdrPage, kSkyRotation, "Sky rotation", "degrees the sky turns about the stage's up axis", 0.0, -180.0,
           180.0);
    OFX::BooleanParamDescriptor* visible = desc.defineBooleanParam(kSkyVisible);
    visible->setLabels("Sky visible", "Sky visible", "Sky visible");
    visible->setScriptName(kSkyVisible);
    visible->setHint("Off: the background is transparent, to merge over a plate; the sky still lights the cloud.");
    visible->setDefault(true);
    visible->setAnimates(false);
    hdrPage->addChild(*visible);

    // HOW THE FRAME IS DRAWN.
    OFX::PageParamDescriptor* renderPage = desc.definePageParam("Render");
    OFX::ChoiceParamDescriptor* technique = desc.defineChoiceParam(kTechnique);
    technique->setLabels("Technique", "Technique", "Technique");
    technique->setScriptName(kTechnique);
    technique->setHint("Raster: athenea's rasteriser, a frame in milliseconds. Path traced: the stage's meshes, "
                       "lights and gaussians path traced, the viewer's frames with Viewer paths and a render's "
                       "with Render paths.");
    technique->appendOption("Raster");
    technique->appendOption("Path traced");
    technique->setDefault(0);
    technique->setAnimates(false);
    renderPage->addChild(*technique);
    const auto integer = [&](const char* name, const char* label, const char* hint, int value, int low, int high) {
        OFX::IntParamDescriptor* param = desc.defineIntParam(name);
        param->setLabels(label, label, label);
        param->setScriptName(name);
        param->setHint(hint);
        param->setDefault(value);
        param->setRange(low, high);
        param->setDisplayRange(low, std::min(high, 4096));
        param->setAnimates(false);
        renderPage->addChild(*param);
    };
    integer(kViewerPaths, "Viewer paths", "paths a pixel in the viewer's frames (path traced)", 16, 1, 65536);
    integer(kRenderPaths, "Render paths", "paths a pixel in a render's frames (path traced); also what Shoot takes",
            256, 1, 65536);
    integer(kBounces, "Bounces", "bounces after the first hit (path traced)", 4, 0, 64);
    OFX::BooleanParamDescriptor* denoise = desc.defineBooleanParam(kDenoise);
    denoise->setLabels("Denoise", "Denoise", "Denoise");
    denoise->setScriptName(kDenoise);
    denoise->setHint("A render's frames denoised (OIDN) once they hold their paths; the viewer's are not.");
    denoise->setDefault(false);
    denoise->setAnimates(false);
    renderPage->addChild(*denoise);
    OFX::StringParamDescriptor* stageCamera = desc.defineStringParam(kStageCamera);
    stageCamera->setLabels("Stage camera", "Stage camera", "Stage camera");
    stageCamera->setScriptName(kStageCamera);
    stageCamera->setHint("A camera prim of the stage's (/World/Cam) to look through in place of the node's camera; "
                         "empty: the node's. P is not made through a stage camera.");
    stageCamera->setAnimates(false);
    cameraPage->addChild(*stageCamera);
    OFX::PushButtonParamDescriptor* fromStage = desc.definePushButtonParam(kFromStage);
    fromStage->setLabels("Camera from stage", "Camera from stage", "Camera from stage");
    fromStage->setScriptName(kFromStage);
    fromStage->setHint("Key the stage camera (Stage camera, or the stage's first) into this page over the timeline -- "
                       "translate, rotate in order XYZ, focal, aperture, clipping -- and draw through these knobs. "
                       "A 3D Camera of the host's can then be made from them (Nuke, Natron menus).");
    cameraPage->addChild(*fromStage);
    OFX::DoubleParamDescriptor* blur = desc.defineDoubleParam(kMotionBlur);
    blur->setLabels("Motion blur", "Motion blur", "Motion blur");
    blur->setScriptName(kMotionBlur);
    blur->setHint("The shutter, in frames, centred on the frame: an animated cloud's motion integrated over it. "
                  "0: none.");
    blur->setDefault(0.0);
    blur->setRange(0.0, 4.0);
    blur->setDisplayRange(0.0, 1.0);
    blur->setAnimates(true);
    renderPage->addChild(*blur);
    OFX::DoubleParamDescriptor* eyes = desc.defineDoubleParam(kEyeSeparation);
    eyes->setLabels("Eye separation", "Eye separation", "Eye separation");
    eyes->setScriptName(kEyeSeparation);
    eyes->setHint("Stereo: in a project with views, view 0 (left) is the node's camera moved half this along its own x "
                  "to the left and view 1 (right) to the right, in scene units. 0: every view the same camera.");
    eyes->setDefault(0.0);
    eyes->setRange(0.0, 1000.0);
    eyes->setDisplayRange(0.0, 1.0);
    eyes->setAnimates(true);
    cameraPage->addChild(*eyes);
    OFX::PushButtonParamDescriptor* reload = desc.definePushButtonParam(kReload);
    reload->setLabels("Reload", "Reload", "Reload");
    reload->setScriptName(kReload);
    reload->setHint("Start the render server again: every file is read anew.");
    renderPage->addChild(*reload);

    // A NEURAL SCENE (.aths): how it is drawn, and one made from here.
    OFX::PageParamDescriptor* scenePage = desc.definePageParam("Neural scene");
    OFX::StringParamDescriptor* groups = desc.defineStringParam(kGroups);
    groups->setLabels("Light groups", "Light groups", "Light groups");
    groups->setScriptName(kGroups);
    groups->setHint("A .aths's groups of lights at their levels: NAME=LEVEL or NAME=R,G,B, separated by ';'. "
                    "'*' names every group not named (*=0: the scene's own light alone). Light is linear: nothing "
                    "is traced again.");
    groups->setAnimates(true);
    scenePage->addChild(*groups);
    OFX::BooleanParamDescriptor* glass = desc.defineBooleanParam(kGlass);
    glass->setLabels("Glass", "Glass", "Glass");
    glass->setScriptName(kGlass);
    glass->setHint("A .aths's solid glass shows what it bends and mirrors of the scene from this view.");
    glass->setDefault(false);
    glass->setAnimates(false);
    scenePage->addChild(*glass);
    OFX::DoubleParamDescriptor* lod = desc.defineDoubleParam(kLod);
    lod->setLabels("Level of detail", "Level of detail", "Level of detail");
    lod->setScriptName(kLod);
    lod->setHint("A .aths cut for the view: a gaussian narrower than this many pixels is drawn in place of the finer "
                 "ones; 0 the finest.");
    lod->setDefault(0.0);
    lod->setRange(0.0, 64.0);
    lod->setDisplayRange(0.0, 8.0);
    lod->setAnimates(false);
    scenePage->addChild(*lod);
    OFX::StringParamDescriptor* shootTo = desc.defineStringParam(kShootTo);
    shootTo->setLabels("Shoot to", "Shoot to", "Shoot to");
    shootTo->setScriptName(kShootTo);
    shootTo->setHint("The .aths directory Shoot makes or adds to.");
    shootTo->setStringType(OFX::eStringTypeDirectoryPath);
    shootTo->setFilePathExists(false);
    shootTo->setAnimates(false);
    scenePage->addChild(*shootTo);
    OFX::PushButtonParamDescriptor* shoot = desc.definePushButtonParam(kShoot);
    shoot->setLabels("Shoot to .aths", "Shoot to .aths", "Shoot to .aths");
    shoot->setScriptName(kShoot);
    shoot->setHint("The stage in Cloud path traced from this frame's camera (Render paths, Bounces, Denoise) into "
                   "the neural scene in Shoot to: the render's result is gaussians. The host waits until it is "
                   "written.");
    scenePage->addChild(*shoot);

    OFX::ChoiceParamDescriptor* layerChoice = desc.defineChoiceParam(kOutput);
    layerChoice->setLabels("Output", "Output", "Output");
    layerChoice->setScriptName(kOutput);
    layerChoice->setHint("The layer shown in RGBA by a host that takes no planes (Nuke): rgba, depth (view z in every "
                         "channel), P (world position, alpha 1 where drawn) or a Cryptomatte layer. A host that takes "
                         "planes (Natron) gets every layer as a plane of its own, whatever this says.");
    for (const Layer& layer : kLayers) layerChoice->appendOption(layer.name);
    layerChoice->setDefault(0);
    layerChoice->setAnimates(false);
    page->addChild(*layerChoice);
}

OFX::ImageEffect* SplatEffectFactory::createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) {
    return new SplatEffect(handle);
}

static SplatEffectFactory gFactory(kPluginId, 0, 3);
mRegisterPluginFactoryInstance(gFactory)
