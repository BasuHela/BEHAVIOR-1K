"""Compare scene roots, lights and floor filters before and after explicit USD access."""

from types import SimpleNamespace

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from usd_test_utils import tensor_signature

from omnigibson.entities import rigid as rigid_prim
from omnigibson.usd.handles import GeomPrim, XFormPrim


@pytest.mark.parametrize("exists", [True, False])
def test_scene_frame_matches_authored_root(usd_sim, monkeypatch, exists):
    from omnigibson.usd import transform

    stage = usd_sim.stage
    layer = stage.GetRootLayer()
    if exists:
        root = UsdGeom.Xform.Define(stage, "/World/extra")
        assert root
        root.AddTranslateOp().Set(Gf.Vec3d(1, 0, -2))
        root.AddRotateZOp().Set(30)
        root.AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 0.5))
    initial = layer.ExportToString()

    def capture(native):
        monkeypatch.setattr(transform, "NATIVE_ASSETS", native)
        root = transform.import_frame(None, "/extra", "extra")
        assert isinstance(root, transform.AuthoredFrame if native else XFormPrim)
        poses = [tensor_signature(root.original_scale)]
        poses.extend(map(tensor_signature, root.get_position_orientation()))
        root.set_position_orientation(position=[2.25, 0.0, 4.5])
        poses.extend(map(tensor_signature, root.get_position_orientation()))
        root.set_position_orientation(orientation=[0.0, 0.0, 1.0, 0.0])
        poses.extend(map(tensor_signature, root.get_position_orientation()))
        return root, (poses, layer.ExportToString())

    _, expected = capture(False)
    assert layer.ImportFromString(initial)
    frame, actual = capture(True)
    assert actual == expected
    usd_sim.stage = Usd.Stage.CreateInMemory()
    assert usd_sim.stage
    usd_sim.stage.DefinePrim("/World/extra", "Xform")
    with pytest.raises(ValueError, match="Detached frame"):
        frame.get_position_orientation()
    with pytest.raises(ValueError, match="Detached frame"):
        transform.remove_frame(frame)
    assert usd_sim.stage.GetPrimAtPath("/World/extra")
    usd_sim.stage = stage
    transform.remove_frame(frame)
    assert not stage.GetPrimAtPath("/World/extra")
    replacement = transform.import_frame(None, "/extra", "replacement")
    current = layer.ExportToString()
    with pytest.raises(ValueError, match="Detached frame"):
        frame.set_position_orientation(position=[2, 0, 1])
    with pytest.raises(ValueError, match="Detached frame"):
        transform.remove_frame(frame)
    assert replacement.prim and layer.ExportToString() == current


@pytest.mark.parametrize("kind", ["frame", "mesh"])
@pytest.mark.parametrize("removal", ["stage", "delete", "deactivate"])
def test_editable_handle_cannot_follow_a_reused_path(usd_link, usd_sim, kind, removal):
    from omnigibson.usd import NATIVE_ASSETS, transform

    if not NATIVE_ASSETS:
        pytest.skip("Ownership checks for native edits")
    stage = usd_sim.stage
    if kind == "frame":
        frame = transform.import_frame(None, "/extra", "extra")
        handle = transform.editable_frame(frame, None, "extra", initialized=False)
    else:
        usd_link.update_meshes()
        handle = usd_link.visual_meshes["Visual"]
    path = handle.prim_path
    assert handle.is_valid()
    backend = usd_sim.render_backend
    if removal == "stage":
        usd_sim.stage = Usd.Stage.CreateInMemory()
        assert usd_sim.stage
        usd_sim.stage.GetRootLayer().TransferContent(stage.GetRootLayer())
    else:
        if removal == "deactivate":
            backend.is_prim_ancestral = lambda prim: True
        backend.delete_prim = lambda path, destructive: (
            stage.RemovePrim(path) if destructive else stage.GetPrimAtPath(path).SetActive(False)
        )
        handle.remove()
        if removal == "deactivate":
            stage.GetPrimAtPath(path).SetActive(True)
        else:
            stage.DefinePrim(path, "Mesh" if kind == "mesh" else "Xform")
    stages = (stage, usd_sim.stage)
    before = [s.GetRootLayer().ExportToString() for s in stages]
    assert usd_sim.stage.GetPrimAtPath(path).IsActive()
    if removal == "stage":
        with pytest.raises(ValueError):
            handle.remove()
    else:
        handle.remove()  # Also called during cleanup of the owning link.
    assert not handle.is_valid()
    with pytest.raises(ValueError):
        handle.get_position_orientation()
    with pytest.raises(ValueError):
        handle.visible = False
    assert [s.GetRootLayer().ExportToString() for s in stages] == before
    if removal == "stage":
        usd_sim.stage = stage
        assert handle.is_valid()


@pytest.mark.parametrize("initialized", [True, False])
def test_light_link_published_without_new_usd_edits(usd_link, usd_sim, monkeypatch, initialized):
    from omnigibson.objects.light_object import LightObject
    from omnigibson.usd import transform

    monkeypatch.setattr(transform, "NATIVE_ASSETS", True)
    scene = usd_link.scene
    frame = transform.import_frame(scene, "/lamp/base_link/light", "lamp:light_link")
    light = object.__new__(LightObject)
    light._name = "lamp"
    light._scene = scene
    light._light_link = frame
    light._initialized = initialized
    light.intensity = 12.25
    assert light.intensity == 12.25
    before = usd_sim.stage.GetRootLayer().ExportToString()
    public = light.light_link
    assert public is light.light_link
    assert isinstance(public, XFormPrim) and public.loaded and public.initialized == initialized
    assert public.prim == frame.prim and public.scene is scene
    if not initialized:
        public.initialize()
    assert public.state_size == len(public.dump_state(serialized=True)) == 7
    assert before == usd_sim.stage.GetRootLayer().ExportToString()
    public.set_attribute("inputs:intensity", 24.5)
    assert light.intensity == 24.5


@pytest.mark.parametrize("publish", [False, True])
def test_removed_light_cannot_change_a_replacement(usd_link, usd_sim, monkeypatch, publish):
    from pxr import UsdLux

    from omnigibson.objects.light_object import LightObject, USDObject
    from omnigibson.objects.newton_entity import SpatialEntity
    from omnigibson.usd import NATIVE_ASSETS

    if not NATIVE_ASSETS:
        pytest.skip("Native light ownership")
    scene = usd_link.scene
    stage = usd_sim.stage
    path = scene.prim_path + "/lamp/base_link/light"
    UsdLux.SphereLight.Define(stage, path)
    # Bypass asset file creation and articulation import, retaining the real light and entity lifetimes.
    light = object.__new__(LightObject)
    SpatialEntity.__init__(light, relative_prim_path="/lamp", name="lamp")
    light._links = light._joints = None
    light._states = {}
    light._emitters = {}
    monkeypatch.setattr(USDObject, "_post_load", lambda self: None)
    SpatialEntity.load(light, scene)
    if publish:
        handle = light.light_link
        assert handle is not None and handle.is_valid()
    light.intensity = 7.0
    light.remove()
    assert not stage.GetPrimAtPath(path)
    replacement = UsdLux.SphereLight.Define(stage, path)
    assert replacement
    replacement.CreateIntensityAttr(3.0)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError):
        light.intensity = 12.5
    assert replacement.GetIntensityAttr().Get() == 3.0
    assert stage.GetRootLayer().ExportToString() == before


def test_floor_contacts_and_paths_before_publication(usd_link, usd_sim, monkeypatch):
    from omnigibson.physics_backends.newton_backend import NewtonBackend
    from omnigibson.usd import transform
    from omnigibson.utils.usd_utils import (
        RigidContactAPIImpl,
        absolute_prim_path_to_scene_relative,
        scene_relative_prim_path_to_absolute,
    )

    monkeypatch.setattr(transform, "NATIVE_ASSETS", True)
    sim = usd_sim
    sim.scenes = [SimpleNamespace(objects=[]), SimpleNamespace(objects=[])]
    sim.floor_plane_path = None
    backend = NewtonBackend(sim)
    backend._body_path_map = {0: "/World/scene_0/body"}
    assert backend._resolve_body_path(-1) is None
    assert RigidContactAPIImpl.get_body_filters() == {0: [], 1: []}
    floor = transform.import_frame(None, "/ground_plane", "ground_plane")
    sim.floor_plane_path = floor.prim_path
    assert not sim.floor_plane
    before = sim.stage.GetRootLayer().ExportToString()
    contact = "/World/ground_plane/collisionPlane"
    assert backend._resolve_body_path(-1) == contact
    assert backend._resolve_body_path(0) == "/World/scene_0/body"
    assert RigidContactAPIImpl.get_body_filters() == {0: [contact], 1: [contact]}
    collision = "/ground_plane/collisionPlane"
    assert absolute_prim_path_to_scene_relative(usd_link.scene, collision) == collision
    assert scene_relative_prim_path_to_absolute(usd_link.scene, collision) == collision
    assert (
        scene_relative_prim_path_to_absolute(usd_link.scene, "/a/collisionPlane") == "/World/scene_0/a/collisionPlane"
    )
    assert not any(hasattr(floor, attr) for attr in ("load", "initialize", "materialize", "remove"))
    editor = transform.editable_frame(floor, None, "ground_plane", initialized=False)
    assert editor.loaded and not editor.initialized and editor.prim == floor.prim
    assert editor.prim_path == floor.prim_path
    assert before == sim.stage.GetRootLayer().ExportToString()


def test_static_scene_mesh_and_floor_filters(usd_sim, monkeypatch, tmp_path):
    from omnigibson.scenes import static_traversable_scene as static
    from omnigibson.usd import geometry, transform

    sim = usd_sim
    layer = sim.stage.GetRootLayer()
    initial = layer.ExportToString()
    (tmp_path / "floors.txt").write_text("2.5\n1.25\n")
    (tmp_path / "mesh_z_up.obj").touch()
    monkeypatch.setattr(static, "get_scene_path", lambda model: str(tmp_path))
    monkeypatch.setattr(geometry, "gm", rigid_prim.gm)
    sim.physics_backend.apply_collision_schemas = lambda prim: None
    sim.physics_backend.configure_collision_approximation = lambda prim, approximation: None

    def add_reference(asset_path, prim_path):
        root = UsdGeom.Xform.Define(sim.stage, prim_path)
        mesh = UsdGeom.Mesh.Define(sim.stage, f"{prim_path}/mesh_z_up/house_mesh_texture")
        assert root and mesh
        mesh.AddTranslateOp().Set(Gf.Vec3d(3, 1, 5))
        mesh.AddRotateXOp().Set(90.0)
        return root.GetPrim()

    sim.render_backend.add_reference_to_stage = add_reference

    def capture(native):
        monkeypatch.setattr(transform, "NATIVE_ASSETS", native)
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        floor = transform.import_frame(None, "/ground_plane", "ground_plane")
        sim.floor_plane_path = floor.prim_path
        sim.floor_plane = None if native else floor
        scene = object.__new__(static.StaticTraversableScene)
        scene.scene_model = "house"
        scene._scene_prim = transform.import_frame(None, "/scene_1", "scene_1")
        monkeypatch.setattr(scene, "_trav_map", SimpleNamespace(load_map=lambda path: None), raising=False)
        scene._scene_mesh = None
        scene._load()
        assert scene.floor_heights == [1.25, 2.5]
        mesh = sim.stage.GetPrimAtPath("/World/scene_1/scene/mesh_z_up/house_mesh_texture")
        assert mesh and floor.prim
        approximation = UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr()
        assert approximation and approximation.Get() == "convexHull"
        for first, second in ((mesh, floor.prim), (floor.prim, mesh)):
            pairs = UsdPhysics.FilteredPairsAPI(first).GetFilteredPairsRel()
            assert pairs and pairs.GetTargets() == [second.GetPath()]
        if native:
            assert scene._scene_mesh is None
        else:
            assert isinstance(scene._scene_mesh, GeomPrim)
        return layer.ExportToString()

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected
