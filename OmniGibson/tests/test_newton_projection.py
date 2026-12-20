"""Projection mesh authoring and point tests on a real, in-memory USD stage."""

from types import SimpleNamespace

import pytest
import torch as th
from pxr import Gf, Sdf, UsdGeom
from usd_test_utils import refresh_link_prim, tensor_signature

from omnigibson.entities import rigid
from omnigibson.object_states import particle_modifier as pm
from omnigibson.usd import geometry
from omnigibson.usd.legacy_base import BasePrim


@pytest.fixture
def projection(usd_link, usd_sim, monkeypatch):
    link = usd_link
    stage = usd_sim.stage
    stage.RemovePrim(link.prim_path + "/Visual")
    stage.RemovePrim(link.prim_path + "/Shape")
    scale = UsdGeom.Xformable(link.prim).AddScaleOp()
    assert scale and scale.Set(Gf.Vec3f(1))
    link.prim.CreateAttribute("ig:isMetaLink", Sdf.ValueTypeNames.Bool).Set(True)
    link.prim.CreateAttribute("ig:metaLinkType", Sdf.ValueTypeNames.String).Set("particleremover")
    usd_sim.is_stopped = lambda: False
    monkeypatch.setattr(geometry, "gm", rigid.gm)
    limits = SimpleNamespace(set_visual_particle_limit=lambda n: None, set_physical_particle_limit=lambda n: None)
    obj = SimpleNamespace(
        name="tool",
        scene=link.scene,
        links={"Link": link},
        scale=th.ones(3),
        link_prim_paths=[link.prim_path],
        states={pm.Saturated: limits},
    )

    def initialize(native, params):
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        link._defer_meshes = native
        refresh_link_prim(link, usd_sim.stage)
        state = object.__new__(pm.ParticleRemover)
        state.obj = obj
        state._initialized = False
        state._links = {}
        state.method = pm.ParticleModifyMethod.PROJECTION
        state._projection_mesh_params = params
        state._initialize()
        return state

    return link, initialize


@pytest.mark.parametrize(
    "kind,location", [("Cone", None), ("Cube", None), ("Sphere", "mesh_0"), ("Cylinder", "visuals/mesh_0")]
)
@pytest.mark.parametrize("indicator", [False, True])
def test_projection_geometry(projection, usd_sim, monkeypatch, kind, location, indicator):
    link, initialize = projection
    monkeypatch.setitem(pm.m, "USE_PARTICLE_APPLIER_DIRECTION_INDICATOR", indicator)
    stage = usd_sim.stage
    extents = th.tensor([0.2, 0.4, 0.6])
    if location:
        shape = getattr(UsdGeom, kind).Define(stage, f"{link.prim_path}/{location}")
        shape.CreateRadiusAttr(0.5)
        if kind == "Cylinder":
            shape.CreateHeightAttr(1.0)
        shape.AddScaleOp().Set(Gf.Vec3f(*extents.tolist()))
    layer = stage.GetRootLayer()
    initial = layer.ExportToString()
    created = []
    original = BasePrim.__init__

    def record(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self.name)

    monkeypatch.setattr(BasePrim, "__init__", record)

    def capture(native):
        created.clear()
        state = initialize(native, None if location else {"type": kind, "extents": extents.clone()})
        points = th.tensor([[3, 2, 5 if kind == "Sphere" else 4.7], [4, 4, 6]], dtype=th.float32)
        inside = state._check_in_mesh(points)
        assert inside.tolist() == [True, False]
        before = layer.ExportToString()
        if native:
            assert not created
        mesh = state.projection_mesh
        assert mesh is state.projection_mesh and mesh.initialized and not mesh.visible
        if native:
            assert created == [mesh.name]
        assert mesh.state_size == 7 and layer.ExportToString() == before
        values = [
            mesh.original_scale,
            mesh.scale,
            *mesh.get_position_orientation(frame="parent"),
            mesh.dump_state(serialized=True),
        ]
        return before, mesh.get_init_info(), tuple(map(tensor_signature, values))

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


@pytest.mark.parametrize("native", [False, True])
def test_projection_validation(projection, usd_sim, native):
    link, initialize = projection
    shape = UsdGeom.Sphere.Define(usd_sim.stage, f"{link.prim_path}/visuals/mesh_0")
    assert shape
    shape.CreateRadiusAttr(1.5)
    with pytest.raises(AssertionError, match="mismatch in requested projection mesh type"):
        initialize(native, {"type": "Cylinder", "extents": th.ones(3)})
    with pytest.raises(AssertionError, match="shape-based attribute radius"):
        initialize(native, {"type": "Sphere", "extents": th.ones(3)})
