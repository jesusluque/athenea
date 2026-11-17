// Copyright (c) 2026 jesus luque.
//
// "Athenea Effect": an AOFX effect (athenea's own effects ABI: Measure,
// SplatBakeFilter, an invert...) as an OpenFX filter a compositor puts in its
// graph.
//
// The effect runs where every athenea effect runs, in the render server's
// process (`athenea aofx run`, through its `athenea` tool), never in the
// host's: the node writes its inputs as EXRs, the server runs the effect on
// the device and writes the result, and the node reads it back. Which effect
// and its parameters are knobs, as `aofx run` takes them (`List effects`
// shows what the server found); its inputs are the node's Source and, where
// the effect has a second (Measure's Reference), the optional Reference.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define TINYEXR_IMPLEMENTATION
#define TINYEXR_USE_MINIZ 1
#define TINYEXR_USE_THREAD 0
#include "tinyexr.h"

#include "RenderServer.h"
#include "ofxsImageEffect.h"

#ifdef _WIN32
#include <process.h>
#define athenea_getpid _getpid
#else
#include <unistd.h>
#define athenea_getpid getpid
#endif

namespace {

constexpr const char* kPluginId = "uk.co.lucab.athenea.aofx";
constexpr const char* kEffect = "effect";
constexpr const char* kParams = "params";
constexpr const char* kList = "list";
constexpr const char* kReferenceClip = "Reference";

/// Where this process's frames for the server lie.
std::filesystem::path scratch(const std::string& name) {
    std::error_code ignored;
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "athenea-ofx-aofx";
    std::filesystem::create_directories(directory, ignored);
    return directory / (std::to_string(athenea_getpid()) + "-" + name);
}

/// An OpenFX image (rows bottom first) into an EXR (rows top first), RGBA
/// floats, over the image's bounds.
bool writeImage(const OFX::Image& image, const std::filesystem::path& path, int& width, int& height) {
    const OfxRectI bounds = image.getBounds();
    width = bounds.x2 - bounds.x1;
    height = bounds.y2 - bounds.y1;
    if (width <= 0 || height <= 0 || image.getPixelComponentCount() != 4) return false;
    std::vector<float> rgba(size_t(width) * size_t(height) * 4, 0.0F);
    for (int y = 0; y < height; ++y) {
        const auto* row = static_cast<const float*>(image.getPixelAddress(bounds.x1, bounds.y1 + y));
        if (row == nullptr) continue;
        std::memcpy(&rgba[size_t(height - 1 - y) * size_t(width) * 4], row, size_t(width) * 4 * sizeof(float));
    }
    const char* error = nullptr;
    if (SaveEXR(rgba.data(), width, height, 4, 0, path.string().c_str(), &error) != TINYEXR_SUCCESS) {
        if (error != nullptr) FreeEXRErrorMessage(error);
        return false;
    }
    return true;
}

class AofxEffect : public OFX::ImageEffect {
public:
    explicit AofxEffect(OfxImageEffectHandle handle) : ImageEffect(handle) {
        output_ = fetchClip(kOfxImageEffectOutputClipName);
        source_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        reference_ = fetchClip(kReferenceClip);
        effect_ = fetchStringParam(kEffect);
        params_ = fetchStringParam(kParams);
    }

    void changedParam(const OFX::InstanceChangedArgs&, const std::string& name) override {
        if (name != kList) return;
        std::string lines;
        std::string error;
        bool done = false;
        {
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            done = athenea::ofx::sharedServer().command({"aofx", "list"}, lines, error);
        }
        sendMessage(done ? OFX::Message::eMessageMessage : OFX::Message::eMessageError, "",
                    "Athenea Effect: " + (done ? lines : error));
    }

    void render(const OFX::RenderArguments& args) override {
        std::unique_ptr<OFX::Image> out(output_->fetchImage(args.time));
        std::unique_ptr<const OFX::Image> source(source_->fetchImage(args.time));
        if (!out || !source) OFX::throwSuiteStatusException(kOfxStatFailed);
        if (out->getPixelDepth() != OFX::eBitDepthFloat || source->getPixelDepth() != OFX::eBitDepthFloat) {
            OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
        }
        std::string effect;
        effect_->getValueAtTime(args.time, effect);
        std::string params;
        params_->getValueAtTime(args.time, params);
        const std::filesystem::path sourceFile = scratch(std::to_string(reinterpret_cast<uintptr_t>(this)) + "-s.exr");
        const std::filesystem::path referenceFile =
            scratch(std::to_string(reinterpret_cast<uintptr_t>(this)) + "-r.exr");
        const std::filesystem::path outputFile = scratch(std::to_string(reinterpret_cast<uintptr_t>(this)) + "-o.exr");
        int width = 0;
        int height = 0;
        if (!writeImage(*source, sourceFile, width, height)) {
            sendMessage(OFX::Message::eMessageError, "", "Athenea Effect: Source is not RGBA floats");
            OFX::throwSuiteStatusException(kOfxStatFailed);
        }
        std::vector<std::string> command{"aofx", "run", effect, "Source=" + sourceFile.string()};
        if (reference_ != nullptr && reference_->isConnected()) {
            std::unique_ptr<const OFX::Image> reference(reference_->fetchImage(args.time));
            int w = 0;
            int h = 0;
            if (reference && writeImage(*reference, referenceFile, w, h)) {
                command.push_back("Reference=" + referenceFile.string());
            }
        }
        char time[32];
        std::snprintf(time, sizeof time, "%.9g", args.time);
        command.insert(command.end(), {"-o", outputFile.string(), "--time", time});
        size_t from = 0;
        while (from <= params.size()) {
            const size_t to = params.find(';', from);
            std::string entry = params.substr(from, to == std::string::npos ? std::string::npos : to - from);
            const size_t a = entry.find_first_not_of(" \t");
            const size_t b = entry.find_last_not_of(" \t");
            if (a != std::string::npos) command.insert(command.end(), {"--param", entry.substr(a, b - a + 1)});
            if (to == std::string::npos) break;
            from = to + 1;
        }
        std::string lines;
        std::string error;
        bool done = false;
        {
            std::lock_guard<std::mutex> hold(athenea::ofx::serverLock());
            done = athenea::ofx::sharedServer().command(command, lines, error);
        }
        if (!done) {
            sendMessage(OFX::Message::eMessageError, "", "Athenea Effect: " + error);
            OFX::throwSuiteStatusException(kOfxStatFailed);
        }
        float* rgba = nullptr;
        int ow = 0;
        int oh = 0;
        const char* exrError = nullptr;
        if (LoadEXR(&rgba, &ow, &oh, outputFile.string().c_str(), &exrError) != TINYEXR_SUCCESS) {
            if (exrError != nullptr) FreeEXRErrorMessage(exrError);
            sendMessage(OFX::Message::eMessageError, "", "Athenea Effect: the effect wrote no picture");
            OFX::throwSuiteStatusException(kOfxStatFailed);
        }
        const OfxRectI bounds = source->getBounds();
        const OfxRectI& window = args.renderWindow;
        for (int y = window.y1; y < window.y2; ++y) {
            auto* row = static_cast<float*>(out->getPixelAddress(window.x1, y));
            if (row == nullptr) continue;
            const int sy = y - bounds.y1;
            for (int x = window.x1; x < window.x2; ++x) {
                const int sx = x - bounds.x1;
                float* to = row + size_t(x - window.x1) * 4;
                if (sx < 0 || sy < 0 || sx >= ow || sy >= oh) {
                    to[0] = to[1] = to[2] = to[3] = 0.0F;
                    continue;
                }
                std::memcpy(to, &rgba[(size_t(oh - 1 - sy) * size_t(ow) + size_t(sx)) * 4], 4 * sizeof(float));
            }
        }
        std::free(rgba);
    }

private:
    OFX::Clip*        output_ = nullptr;
    OFX::Clip*        source_ = nullptr;
    OFX::Clip*        reference_ = nullptr;
    OFX::StringParam* effect_ = nullptr;
    OFX::StringParam* params_ = nullptr;
};

}   // namespace

mDeclarePluginFactory(AofxEffectFactory, {}, {});

void AofxEffectFactory::describe(OFX::ImageEffectDescriptor& desc) {
    desc.setLabels("Athenea Effect", "Athenea Effect", "Athenea Effect");
    desc.setPluginGrouping("Athenea");
    desc.setPluginDescription(
        "An AOFX effect of athenea's (Measure, SplatBakeFilter, ...) run by athenea's render server on the GPU, "
        "over Source (and Reference, where the effect takes a second input).");
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(false);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(false);
    desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
}

void AofxEffectFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum context) {
    OFX::ClipDescriptor* source = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    source->addSupportedComponent(OFX::ePixelComponentRGBA);
    source->setSupportsTiles(false);
    OFX::ClipDescriptor* reference = desc.defineClip(kReferenceClip);
    reference->addSupportedComponent(OFX::ePixelComponentRGBA);
    reference->setSupportsTiles(false);
    reference->setOptional(true);
    (void)context;
    OFX::ClipDescriptor* output = desc.defineClip(kOfxImageEffectOutputClipName);
    output->addSupportedComponent(OFX::ePixelComponentRGBA);
    output->setSupportsTiles(false);

    OFX::PageParamDescriptor* page = desc.definePageParam("Athenea Effect");
    OFX::StringParamDescriptor* effect = desc.defineStringParam(kEffect);
    effect->setLabels("Effect", "Effect", "Effect");
    effect->setScriptName(kEffect);
    effect->setHint("The AOFX effect's identifier (List effects shows those found), e.g. rt.sparrow.aofx.measure.");
    effect->setDefault("rt.sparrow.aofx.measure");
    effect->setAnimates(false);
    page->addChild(*effect);
    OFX::StringParamDescriptor* params = desc.defineStringParam(kParams);
    params->setLabels("Parameters", "Parameters", "Parameters");
    params->setScriptName(kParams);
    params->setHint("The effect's parameters as `aofx run --param` takes them: name=value or name=v1,v2, separated "
                    "by ';'.");
    params->setAnimates(true);
    page->addChild(*params);
    OFX::PushButtonParamDescriptor* list = desc.definePushButtonParam(kList);
    list->setLabels("List effects", "List effects", "List effects");
    list->setScriptName(kList);
    list->setHint("The AOFX effects the render server found, and what each declares.");
    page->addChild(*list);
}

OFX::ImageEffect* AofxEffectFactory::createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) {
    return new AofxEffect(handle);
}

static AofxEffectFactory gAofxFactory(kPluginId, 0, 1);
mRegisterPluginFactoryInstance(gAofxFactory)
