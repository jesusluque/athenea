// Copyright (c) 2026 jesus luque.
#pragma once

#include <pxr/imaging/hd/material.h>

PXR_NAMESPACE_OPEN_SCOPE

/// A Hydra material: its network as a MaterialX document (hdMtlx), handed to
/// the engine, which compiles it (material::MaterialCompiler) at its next
/// commit. UsdPreviewSurface networks arrive under their USD node names and
/// are renamed to the MaterialX nodedefs MaterialX ships for them.
class HdAtheneaMaterial final : public HdMaterial {
public:
    explicit HdAtheneaMaterial(SdfPath const& id) : HdMaterial(id) {}

    void Sync(HdSceneDelegate* sceneDelegate, HdRenderParam* renderParam, HdDirtyBits* dirtyBits) override;
    HdDirtyBits GetInitialDirtyBitsMask() const override { return AllDirty; }
    void Finalize(HdRenderParam* renderParam) override;

private:
    bool _deferred = false;   ///< its document is being made on a worker (Engine::deferMaterial)
};

PXR_NAMESPACE_CLOSE_SCOPE
