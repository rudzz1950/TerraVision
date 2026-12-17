# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np


def export(out, mesh, units):
    from pxr import Usd, UsdGeom, Vt

    def stage(name):
        s = Usd.Stage.CreateNew(str((out / name).resolve()))
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        if units == "metres":
            UsdGeom.SetStageMetersPerUnit(s, 1)
        s.GetRootLayer().customLayerData = {"scaleStatus": units}
        return s

    s = stage("surface.usdc")
    m = UsdGeom.Mesh.Define(s, "/Surface")
    s.SetDefaultPrim(m.GetPrim())
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(mesh.vertices, dtype="f")))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.array(mesh.faces, dtype=np.int32).ravel())
    )
    colors = (np.array(mesh.visual.vertex_colors[:, :3], dtype="f") / 255) ** 2.2
    m.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(colors))
    s.GetRootLayer().Save()
    scene = stage("scene.usda")
    scene.SetDefaultPrim(UsdGeom.Xform.Define(scene, "/World").GetPrim())
    scene.OverridePrim("/World/Surface").GetReferences().AddReference("./surface.usdc")
    scene.GetRootLayer().Save()
    check = Usd.Stage.Open(str((out / "scene.usda").resolve()))
    surface = UsdGeom.Mesh.Get(check, "/World/Surface")
    if not surface or len(surface.GetFaceVertexCountsAttr().Get()) != len(mesh.faces):
        raise RuntimeError("USD mesh reference failed validation")
    print("USD validated:", units)
