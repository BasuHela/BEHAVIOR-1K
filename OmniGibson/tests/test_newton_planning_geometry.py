"""Exercise cuRobo's geometry inputs with real USD meshes and no planner or GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th
from pxr import Gf, UsdGeom

from omnigibson.action_primitives import curobo
from omnigibson.objects.newton_entity import NewtonDynamicLink


@pytest.fixture
def planner(usd_link, usd_sim, monkeypatch):
    link = usd_link
    stage = usd_sim.stage
    parent = UsdGeom.Xform.Define(stage, link.scene.prim_path + "/Object")
    assert parent
    parent.AddScaleOp().Set(Gf.Vec3f(1, 2, 3))
    link.update_meshes()
    monkeypatch.setattr(usd_sim, "floor_plane_path", None, raising=False)

    # Keep cuRobo optional. Observe the actual arguments at its input boundary.
    api = Mock()
    monkeypatch.setattr(curobo, "lazy", SimpleNamespace(curobo=api))
    motion = object.__new__(curobo.CuRoboMotionGenerator)
    motion._tensor_args = object()
    root = SimpleNamespace(get_position_orientation=lambda: (th.zeros(3), th.tensor([0.0, 0.0, 0.0, 1.0])))
    motion.robot = SimpleNamespace(
        root_link=root, scene=link.scene, links={"eef": root}, curobo_attached_object_link_names={"eef": "tool"}
    )
    link.scene.objects = [motion.robot, SimpleNamespace(visual_only=False, links={"Link": link})]
    backend = Mock()
    motion.mg = {curobo.CuRoboEmbodimentSelection.DEFAULT: backend}
    return motion, link, api, backend


@pytest.mark.parametrize("published", [False, True])
def test_planner_obstacles_preserve_collision_geometry(planner, usd_sim, published):
    motion, link, api, backend = planner
    shape = next(iter(link.geometry(visual=False)))
    if published:
        assert link.collision_meshes
    layer = usd_sim.stage.GetRootLayer()
    before = layer.ExportToString()
    motion.update_obstacles()
    api.geom.types.Mesh.assert_called_once()
    args = api.geom.types.Mesh.call_args.kwargs
    assert args["name"] == shape.prim_path
    assert args["pose"] == [4.0, 8.0, 24.0, 1.0, 0.0, 0.0, 0.0]
    assert args["scale"].tolist() == [2.0, 4.0, 6.0]
    for key, data in (("vertices", shape.points), ("faces", shape.faces)):
        array = data.numpy()
        assert args[key].dtype == array.dtype
        assert args[key].shape == array.shape
        assert args[key].tobytes() == array.tobytes()
    backend.update_world.assert_called_once()
    assert link._geometry.has_handles == published
    assert layer.ExportToString() == before


def test_planner_attachment_only_uses_paths(planner):
    motion, link, _, backend = planner
    body = NewtonDynamicLink(relative_prim_path="/Object/Link", name="held")
    body._geometry = link._geometry
    body._scene = link.scene
    info = motion._attach_objects_to_robot({"eef": body}, None, None, curobo.CuRoboEmbodimentSelection.DEFAULT)
    expected = [link.prim_path + "/Shape"]
    assert info == [dict(obj_paths=expected, link_name="tool")]
    assert backend.attach_objects_to_robot.call_args.kwargs["object_names"] == expected
    assert not link._geometry.has_handles


def test_planner_floor_and_ignored_objects(planner, usd_sim):
    motion, link, api, _ = planner
    usd_sim.floor_plane_path = "/World/floor"
    floor = UsdGeom.Mesh.Define(usd_sim.stage, "/World/floor/plane")
    assert floor
    motion.usd_help = SimpleNamespace(_xform_cache=UsdGeom.XformCache())
    motion.update_obstacles(ignore_objects=link.scene.objects[1:])
    call = api.util.usd_helper.get_mesh_attrs.call_args
    assert call.args == (floor.GetPrim(),)
    assert call.kwargs["cache"] is motion.usd_help._xform_cache
    assert call.kwargs["transform"].tolist() == th.eye(4).tolist()
    api.geom.types.Mesh.assert_not_called()
    assert not link._geometry.has_handles
