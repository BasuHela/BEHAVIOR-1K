"""Sensor identity, editing and serialization with camera capture disabled."""

from types import SimpleNamespace

import pytest
import torch as th
from pxr import Gf, Usd, UsdGeom
from usd_test_utils import make_rigid_link, make_usd_simulator, tensor_signature

import omnigibson as og
from omnigibson.sensors.vision_sensor import VisionSensor
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.utils.python_utils import create_object_from_init_info
from omnigibson.utils.vision_utils import Remapper


@pytest.mark.parametrize("floor_path", [None, "/World/ground_plane"])
def test_camera_floor_labels_need_only_the_path(monkeypatch, floor_path):
    from omnigibson.render_backends.warp_renderer import camera_geometry as camera

    stage = Usd.Stage.CreateInMemory()
    assert stage
    path = "/World/ground_plane/geom"
    UsdGeom.Mesh.Define(stage, path)
    # A label query must not request the simulator's editable floor_plane handle.
    sim = SimpleNamespace(stage=stage, scenes=[], floor_plane_path=floor_path)
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr(camera, "semantic_class_name_to_id", lambda: {"floors": 1})
    scene = SimpleNamespace(s_pos=[0], d_pos=[], mesh_paths=[(path, -1, 1)])
    renderer = SimpleNamespace(scene=scene, device="cpu")
    labels = camera.CameraLabels(sim, renderer, water_paths=[])
    semantic, instance, mesh = labels.faces.mesh_labels.numpy()[1]
    assert labels.info[camera.SEMANTIC][str(semantic)]["class"] == ("floors" if floor_path else "unlabelled")
    assert labels.info[camera.MESH][str(mesh)] == path
    assert labels.info[camera.INSTANCE][str(instance)] == (floor_path or "UNLABELLED")

    monkeypatch.setattr(VisionSensor, "INSTANCE_REGISTRY", {0: "background", 1: "unlabelled"})
    monkeypatch.setattr(VisionSensor, "INSTANCE_REMAPPER", Remapper())
    # The viewer camera is global and can see the floor in every scene.
    monkeypatch.setattr(VisionSensor, "scene", property(lambda self: None))
    sensor = VisionSensor(relative_prim_path="/camera", name="eye")
    image = th.tensor([[int(instance)]], dtype=th.int32)
    result, names = sensor._remap_instance_segmentation(image, labels.info[camera.INSTANCE])
    assert names[result.item()] == ("groundPlane" if floor_path else "unlabelled")


def make_camera_scene(monkeypatch):
    sim = make_usd_simulator(monkeypatch)
    link = make_rigid_link(monkeypatch, sim)
    sim.render_backend.get_stage = lambda: sim.stage
    sim.render_backend.supports_camera_capture = False
    sim.render_backend.supports_viewport = False
    sim.render = lambda: None
    return sim.stage, link


@pytest.mark.parametrize("existing", [False, True])
def test_headless_camera(monkeypatch, existing):
    stage, link = make_camera_scene(monkeypatch)
    monkeypatch.setattr(VisionSensor, "SENSORS", {})
    relative = link.relative_prim_path + "/camera"
    path = link.prim_path + "/camera"
    if existing:
        camera = UsdGeom.Camera.Define(stage, path)
        assert camera
        camera.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    sensor = VisionSensor(relative_prim_path=relative, name="eye", modalities=["rgb"], focal_length=23.0)
    saved = sensor.get_init_info()
    prim = sensor.load(link.scene)
    sensor.initialize()
    assert sensor.loaded and sensor.initialized and sensor.prim == prim
    assert VisionSensor.SENSORS[path] is sensor and prim.IsA(UsdGeom.Camera)
    assert sensor.focal_length == 23.0
    assert sensor.render_product is None
    assert sensor.state_size == 7
    state = sensor.dump_state(serialized=True)
    assert tuple(state[:3].tolist()) == ((4, 4, 8) if existing else (3, 2, 5))
    sensor.set_position_orientation(position=[7, 8, 9])
    assert tuple(sensor.get_position_orientation()[0].tolist()) == (7, 8, 9)
    sensor.load_state(state, serialized=True)
    assert tensor_signature(sensor.dump_state(serialized=True)) == tensor_signature(state)
    sensor.focal_length = 17.0
    focal_length = UsdGeom.Camera(prim).GetFocalLengthAttr()
    assert focal_length and focal_length.Get() == 17.0
    with pytest.raises(NotImplementedError, match="camera-capture"):
        sensor.get_obs()
    sensor.enabled = False
    assert sensor.get_obs() == {}
    if NATIVE_ASSETS:
        assert not isinstance(sensor, BasePrim)
        assert not any(isinstance(v, Usd.Prim) for v in vars(sensor).values())
    else:
        assert isinstance(sensor, BasePrim)
    sensor.remove()
    assert path not in VisionSensor.SENSORS and not stage.GetPrimAtPath(path)
    restored = create_object_from_init_info(saved)
    restored.load(link.scene)
    restored.initialize()
    restored.load_state(state, serialized=True)
    assert tensor_signature(restored.dump_state(serialized=True)) == tensor_signature(state)
    restored.remove()


@pytest.mark.skipif(not NATIVE_ASSETS, reason="Native scene isolation")
@pytest.mark.parametrize("replace_stage", [True, False])
def test_stale_sensor_cannot_follow_reused_path(monkeypatch, replace_stage):
    monkeypatch.setattr(VisionSensor, "SENSORS", {})

    def load(scene):
        sensor = VisionSensor(relative_prim_path="/camera", name="eye")
        sensor.load(scene)
        sensor.initialize()
        return sensor

    previous, link = make_camera_scene(monkeypatch)
    old = load(link.scene)
    path = old.prim_path
    if replace_stage:
        current, link = make_camera_scene(monkeypatch)
    else:
        current = previous
        old.remove()
    new = load(link.scene)
    new.set_position_orientation(position=[8, 9, 10])
    layers = [stage.GetRootLayer() for stage in (previous, current)]
    before = [layer.ExportToString() for layer in layers]
    assert not old.is_valid() and new.is_valid()
    with pytest.raises(ValueError):
        old.get_position_orientation()
    with pytest.raises(ValueError):
        old.set_position_orientation(position=[1, 1, 1], orientation=[0, 0, 0, 1])
    with pytest.raises(ValueError):
        old.remove()
    assert VisionSensor.SENSORS[path] is new
    assert [layer.ExportToString() for layer in layers] == before
    new.remove()


@pytest.mark.skipif(not NATIVE_ASSETS, reason="Native import lifetime")
def test_failed_sensor_import_releases_authoring_prim(usd_link, usd_sim, monkeypatch):
    scene = usd_link.scene
    path = scene.prim_path + "/camera"
    camera = UsdGeom.Camera.Define(usd_sim.stage, path)
    assert camera
    prim = camera.GetPrim()
    sensor = VisionSensor(relative_prim_path="/camera", name="eye")

    def fail():
        assert sensor.loaded and sensor.prim == prim and sensor.scene is scene
        raise RuntimeError("post-load callback failed")

    monkeypatch.setattr(sensor, "_post_load", fail)
    with pytest.raises(RuntimeError, match="post-load callback failed"):
        sensor.load(scene)
    assert "_authoring" not in vars(sensor)
    assert not any(isinstance(v, Usd.Prim) for v in vars(sensor).values())
    assert sensor.prim == prim
    sensor.remove()
    assert not usd_sim.stage.GetPrimAtPath(path)
