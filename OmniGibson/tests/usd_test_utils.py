"""Shared CPU fixtures for USD import and editing tests."""

from contextlib import nullcontext
from types import SimpleNamespace

from pxr import Gf, Usd, UsdGeom, UsdPhysics

import omnigibson as og
from omnigibson.entities import rigid as rigid_prim
from omnigibson.object_states.tensorized_state import TensorizedState
from omnigibson.usd import NATIVE_ASSETS


def define_rigid_link(stage, parent):
    """Author a tetrahedral collider and its visual mesh in the given stage."""
    prim = UsdGeom.Xform.Define(stage, parent)
    assert prim
    prim.AddTranslateOp().Set(Gf.Vec3d(3, 2, 5))
    for name in ("Visual", "Shape"):
        usd_mesh = UsdGeom.Mesh.Define(stage, parent + "/" + name)
        assert usd_mesh
        usd_mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        usd_mesh.CreateFaceVertexCountsAttr([3] * 4)
        usd_mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2])
        usd_mesh.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
        usd_mesh.AddOrientOp().Set(Gf.Quatf(1))
        usd_mesh.AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
        if name == "Shape":
            UsdPhysics.CollisionAPI.Apply(usd_mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(usd_mesh.GetPrim())
    return prim


def make_usd_simulator(monkeypatch):
    """Install an isolated, stopped simulator for an in-memory USD stage."""
    stage = Usd.Stage.CreateInMemory()
    assert stage
    sim = SimpleNamespace(
        stage=stage,
        device="cpu",
        floor_plane=None,
        fabric_hierarchy=None,
        render_backend=SimpleNamespace(
            supports_materials=False,
            is_prim_ancestral=lambda p: False,
            delete_prim=lambda path, destructive: stage.RemovePrim(path),
        ),
        is_stopped=lambda: True,
        editing_usd=nullcontext,
        physics_backend=SimpleNamespace(
            get_collision_api=lambda p: None,
            get_world_transform_with_scale=lambda path: UsdGeom.Xformable(
                stage.GetPrimAtPath(path)
            ).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
            get_local_transform_with_scale=lambda path: UsdGeom.Xformable(
                stage.GetPrimAtPath(path)
            ).GetLocalTransformation(),
        ),
    )
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr(rigid_prim, "gm", SimpleNamespace(PHYSICS_BACKEND="newton", RENDER_BACKEND="none"))
    monkeypatch.setattr(TensorizedState, "caches_dirty", False)
    monkeypatch.setattr("omnigibson.usd.authoring._PARENT_POSES", {})
    return sim


def make_rigid_link(monkeypatch, sim=None):
    """Bind a link with one visual and one collider. Standalone probes can omit the simulator."""
    if sim is None:
        sim = make_usd_simulator(monkeypatch)
    scene = SimpleNamespace(prim_path="/World/scene_0")
    define_rigid_link(sim.stage, scene.prim_path + "/Object/Link")
    if NATIVE_ASSETS:
        from omnigibson.objects.newton_entity import _RigidLink as Link
    else:
        from omnigibson.usd.legacy import RigidPrim as Link

    link = Link(relative_prim_path="/Object/Link", name="box", load_config={"xform_props_pre_loaded": False})
    # Tests select either behavior on the same stage in both interpreter modes.
    link._defer_meshes = True
    # Exercise the real binding. Each test controls when geometry is imported,
    # without starting a physics backend or creating a body view.
    with monkeypatch.context() as setup:
        setup.setattr(link, "_post_load", lambda: None)
        link.load(scene)
    return link


def refresh_link_prim(link, stage):
    """Only the compatibility link stores a USD prim across layer reloads."""
    current = stage.GetPrimAtPath(link.prim_path)
    if not NATIVE_ASSETS:
        link._prim = current
    assert current and link.prim == current


def tensor_signature(tensor):
    return (tensor.dtype, tuple(tensor.shape), tensor.detach().contiguous().numpy().tobytes())
