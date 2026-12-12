// Copyright (c) 2026 jesus luque.
#pragma once

#include <map>
#include <memory>
#include <string>

#include <pxr/base/vt/value.h>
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
    /// WHAT THE LAST SYNC MADE, kept for a sync that changes values alone: the
    /// network's shape (nodes, their types, their parameters' names and types,
    /// their connections), each parameter's value, and the document itself
    /// (the worker that makes it leaves it here). A twin lights an LED or
    /// turns a display's colour every frame, and a document made again each
    /// time was 0.16 s a frame of HdMtlx copying MaterialX's library.
    struct Kept {
        std::shared_ptr<void> document;   ///< MaterialX::DocumentPtr
    };
    std::shared_ptr<Kept>          _kept = std::make_shared<Kept>();
    std::string                    _shape;
    std::map<std::string, VtValue> _values;   ///< "<node path>|<parameter>" -> its value
};

PXR_NAMESPACE_CLOSE_SCOPE
