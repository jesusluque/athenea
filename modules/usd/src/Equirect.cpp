// Copyright (c) 2026 jesus luque.
//
// A panorama from a stage: six square faces of 90 degrees drawn from one
// point, each gathered into an equirectangular image on the device as soon
// as it is drawn (shaders/athenea/usd/equirect_gather.slang). The rasteriser
// projects gaussians in perspective only, so this is how it draws a sphere;
// the faces are what a cube map of the same point would hold, and the
// panorama is their resampling, colour bilinear and depth and ids nearest.
#include "athenea/usd/StageRenderer.h"

#include <array>

#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/Device.h"

namespace athenea::usd {

namespace {

struct Face {
    std::array<float, 3> forward;
    std::array<float, 3> right;
    std::array<float, 3> up;
};

// In the camera's frame (x right, y up, looking down -z); each is a camera of
// its own, right x up = -forward. Front, right, back, left, up, down.
constexpr std::array<Face, 6> kFaces{{
    {{0, 0, -1}, {1, 0, 0}, {0, 1, 0}},
    {{1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
    {{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}},
    {{-1, 0, 0}, {0, 0, -1}, {0, 1, 0}},
    {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}},
    {{0, -1, 0}, {1, 0, 0}, {0, 0, -1}},
}};

Result<gpu::Buffer> deviceBuffer(gpu::Device& device, uint64_t count, uint32_t elementBytes, const char* label) {
    gpu::BufferDesc desc;
    desc.bytes = count * elementBytes;
    desc.elementBytes = elementBytes;
    desc.label = label;
    const std::vector<uint8_t> zero(desc.bytes, 0);
    return gpu::Buffer::create(device, desc, zero.data());
}

}   // namespace

Result<EquirectImage> StageRenderer::renderEquirect(const render::Camera& camera, double time, uint32_t width,
                                                    const std::string& technique, uint32_t face) {
    if (width < 4 || width % 2 != 0) {
        return Error::make(ErrorCode::InvalidArgument, "equirect: the width ({}) is even and at least 4", width);
    }
    const uint32_t height = width / 2;
    if (face == 0) {
        face = (width + 3) / 4;
    }
    // Which placed object each pixel sees: the matte, with a capture named by
    // its prim where it carries no ids of its own.
    setCryptoWholeClouds(true);
    requestOutputs({"CryptoObject00"});
    gpu::Device& gpuDevice = device();
    auto gather = gpu::ComputeKernel::create(library(), "athenea/usd/equirect_gather", "gatherFace");
    if (!gather) return std::move(gather).error();
    const uint64_t pixels = uint64_t{width} * height;
    auto colour = deviceBuffer(gpuDevice, pixels, 16, "equirect.colour");
    if (!colour) return std::move(colour).error();
    auto distance = deviceBuffer(gpuDevice, pixels, 4, "equirect.distance");
    if (!distance) return std::move(distance).error();
    auto ids = deviceBuffer(gpuDevice, pixels, 4, "equirect.ids");
    if (!ids) return std::move(ids).error();
    auto noMatte = deviceBuffer(gpuDevice, 1, 16, "equirect.noMatte");
    if (!noMatte) return std::move(noMatte).error();

    for (const Face& side : kFaces) {
        // The face as a camera: the panorama's orientation turned onto the
        // face's axis, a 90 degree square lens, no depth of field (a
        // panorama has no plane of focus) and no window or distortion.
        render::Camera at = camera;
        render::Mat4 turn = render::Mat4::identity();
        for (int r = 0; r < 3; ++r) {
            turn.at(r, 0) = side.right[r];
            turn.at(r, 1) = side.up[r];
            turn.at(r, 2) = -side.forward[r];
        }
        at.cameraToWorld = camera.cameraToWorld * turn;
        at.lens = render::Lens{};
        at.lens.haperture = 24.576;
        at.lens.vaperture = 24.576;
        at.lens.focal = 12.288;   // tan 45 = 1: the half aperture over the focal length
        at.lens.nearZ = camera.lens.nearZ;
        at.lens.farZ = camera.lens.farZ;
        at.lens.exposure = camera.lens.exposure;
        at.lens.metersPerUnit = camera.lens.metersPerUnit;
        ATHENEA_TRY(drawImage(at, time, face, face, technique));

        auto shown = displaySource("color");
        if (!shown) return std::move(shown).error();
        auto depth = displaySource("depth");
        if (!depth) return std::move(depth).error();
        auto matte = displaySource("CryptoObject00");
        if (shown->buffer == nullptr || depth->buffer == nullptr || shown->stride != 1 || shown->offset != 0 ||
            depth->stride != 1 || depth->offset != 0) {
            return Error(ErrorCode::InternalError, "equirect: a face's colour or depth is not a plane of its own");
        }
        const bool hasMatte = matte && matte->buffer != nullptr && matte->offset == 0;
        gpu::CommandBatch batch(gpuDevice);
        gather->dispatch(batch, {width, height, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["colour"].setBinding(shown->buffer->rhi());
            cursor["depth"].setBinding(depth->buffer->rhi());
            cursor["crypto"].setBinding(hasMatte ? matte->buffer->rhi() : noMatte->rhi());
            cursor["outColour"].setBinding(colour->rhi());
            cursor["outDepth"].setBinding(distance->rhi());
            cursor["outCrypto"].setBinding(ids->rhi());
            rhi::ShaderCursor params = cursor["gather"];
            params["forward"].setData(side.forward);
            params["right"].setData(side.right);
            params["up"].setData(side.up);
            params["width"].setData(width);
            params["height"].setData(height);
            params["face"].setData(face);
            params["hasCrypto"].setData(hasMatte ? 1u : 0u);
        });
        ATHENEA_TRY(batch.submit(true));
    }

    EquirectImage image;
    image.width = width;
    image.height = height;
    image.face = face;
    auto rgba = colour->readAll<float>(gpuDevice);
    if (!rgba) return std::move(rgba).error();
    auto along = distance->readAll<float>(gpuDevice);
    if (!along) return std::move(along).error();
    auto named = ids->readAll<uint32_t>(gpuDevice);
    if (!named) return std::move(named).error();
    image.rgba = std::move(*rgba);
    image.distance = std::move(*along);
    image.ids = std::move(*named);
    image.manifest = cryptoManifest();
    return image;
}

}   // namespace athenea::usd
