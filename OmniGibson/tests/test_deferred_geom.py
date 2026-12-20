"""Exercise deferred mesh handles against the original USD path on an in-memory stage."""

from types import SimpleNamespace

import pytest
import torch as th
from pxr import Gf, Sdf, Usd, UsdGeom
from usd_test_utils import refresh_link_prim, tensor_signature

from omnigibson.entities import rigid as rigid_prim
from omnigibson.usd.geometry import ImportedMesh
from omnigibson.usd.handles import GeomPrim
from omnigibson.usd import authoring
from omnigibson.usd.authoring import TransformEditor


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("playing", [False, True], ids=["stopped", "playing"])
def test_lazy_geometry(usd_link, usd_sim, monkeypatch, prepared, early, playing):
    link = usd_link
    if playing:
        usd_sim.is_stopped = lambda: False

        def reject_cache(*args):
            pytest.fail("A live import must read the current transforms and geometry")

        monkeypatch.setattr(TransformEditor, "normalize_mesh", reject_cache)
        usd_sim.physics_backend.collision_geometry = SimpleNamespace(read=reject_cache)

    link._load_config["xform_props_pre_loaded"] = prepared
    layer = usd_sim.stage.GetRootLayer()
    if not prepared:
        rotation = UsdGeom.Xformable(usd_sim.stage.GetPrimAtPath(link.prim_path + "/Visual")).AddRotateZOp()
        assert rotation and rotation.Set(40.0)
    initial = layer.ExportToString()

    def load(enabled):
        link._defer_meshes = enabled
        link.update_meshes()
        shape = link._geometry.collision["Shape"]
        assert type(shape) is (ImportedMesh if enabled else GeomPrim)
        assert link.has_collision_meshes
        values = [
            tensor_signature(link.center_of_mass),
            tensor_signature(shape.points_in_parent_frame),
            tensor_signature(shape.points_in_world_frame),
            tensor_signature(shape.extent),
        ]
        if early:
            g = link.collision_meshes["Shape"]
            assert not g.initialized
        link._initialize()
        before = layer.ExportToString()
        for key in ("collision_meshes", "visual_meshes"):
            group = getattr(link, key)
            assert type(group) is dict and getattr(link, key) is group
            for name, mesh in group.items():
                assert type(mesh) is GeomPrim and getattr(link, key)[name] is mesh
                assert mesh.loaded and mesh.initialized and mesh.scene is link.scene
                assert mesh.state_size == len(mesh.dump_state(serialized=True)) == 7
                with pytest.raises(AssertionError):
                    mesh.initialize()
                values.append(
                    (
                        mesh.name,
                        mesh.prim_path,
                        mesh.get_init_info(),
                        mesh.purpose,
                        tensor_signature(mesh.original_scale),
                        tensor_signature(mesh.dump_state(serialized=True)),
                        tensor_signature(mesh.points),
                        tensor_signature(mesh.faces),
                    )
                )
        assert link.collision_meshes["Shape"].extent is shape.extent
        assert layer.ExportToString() == before
        assert not link._geometry.collision_pending and not link._geometry.visual_pending
        return (before, values)

    reference = load(False)
    assert layer.ImportFromString(initial)
    refresh_link_prim(link, usd_sim.stage)
    assert load(True) == reference


@pytest.mark.parametrize("case", ["disabled", "physx", "render", "materials", "playing", "meta"])
def test_eager_fallback(usd_link, usd_sim, case):
    link = usd_link
    # Legacy live and meta links retain editable meshes.
    link._defer_meshes = case not in ("playing", "meta")
    if case == "disabled":
        link._defer_meshes = False
    elif case == "physx":
        rigid_prim.gm.PHYSICS_BACKEND = "physx"
    elif case == "render":
        rigid_prim.gm.RENDER_BACKEND = "kit"
    elif case == "materials":
        usd_sim.render_backend.supports_materials = True
    elif case == "playing":
        usd_sim.is_stopped = lambda: False
    else:
        link.prim.CreateAttribute("ig:isMetaLink", Sdf.ValueTypeNames.Bool).Set(True)
    link.update_meshes()
    assert all(
        type(g) is GeomPrim for group in (link._geometry.visual, link._geometry.collision) for g in group.values()
    )


def test_publication_copies_only_populated_geometry(usd_link):
    link = usd_link
    link.update_meshes()
    record = link._geometry.visual["Visual"]
    record.user_data = object()
    points = record.points_and_faces
    assert "delaunay_triangulation" not in vars(record)
    handle = link.visual_meshes["Visual"]
    assert handle.points_and_faces is points
    assert "delaunay_triangulation" not in vars(handle)
    assert "user_data" not in vars(handle)
    assert "_collision_data" not in vars(handle)
    assert handle is link.visual_meshes["Visual"]


def test_retry_after_failed_publication(usd_link, usd_sim, monkeypatch):
    from omnigibson.usd import rigid

    link = usd_link
    layer = usd_sim.stage.GetRootLayer()
    source = Sdf.Path(link.prim_path + "/Visual")
    assert Sdf.CopySpec(layer, source, layer, Sdf.Path(link.prim_path + "/Second"))
    link.update_meshes()
    link._initialize()
    shapes = link._geometry.visual
    records = tuple(shapes.values())
    assert len(records) == 2
    publish = rigid.editable_mesh

    def fail_second(mesh, *args, **kwargs):
        if mesh is records[1]:
            raise ValueError("Cannot publish second mesh")
        return publish(mesh, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(rigid, "editable_mesh", fail_second)
        with pytest.raises(ValueError, match="second mesh"):
            _ = link.visual_meshes
    assert tuple(shapes.values()) == records
    assert link.visual_meshes is shapes
    assert all(isinstance(mesh, GeomPrim) and mesh.initialized for mesh in shapes.values())
    assert link._geometry.collision_pending


def test_scale_edit_does_not_change_original_or_rewrite_pose(usd_link):
    link = usd_link
    link.update_meshes()
    record = link._geometry.visual["Visual"]
    assert type(record) is ImportedMesh
    record.prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(3, 4, 5))
    record.prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(8, 9, 10))
    mesh = link.visual_meshes["Visual"]
    assert th.equal(mesh.original_scale, th.tensor([2.0, 2.0, 2.0]))
    assert th.equal(mesh.scale, th.tensor([3.0, 4.0, 5.0]))
    assert mesh.get_position_orientation(frame="parent")[0].tolist() == [8.0, 9.0, 10.0]


def test_refresh_and_remove(usd_link, usd_sim):
    link = usd_link
    link.update_meshes()
    assert link._geometry.collision_pending and link._geometry.visual_pending
    link.update_meshes()
    path = link.prim_path
    link.remove()
    assert not usd_sim.stage.GetPrimAtPath(path)


def test_invalid_instance_rejected(usd_link, usd_sim):
    link = usd_link
    usd_sim.stage.GetPrimAtPath(link.prim_path + "/Visual").SetInstanceable(True)
    with pytest.raises(AssertionError, match="instanceable"):
        link.update_meshes()


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("playing", [False, True])
def test_native_rejects_instances_before_publishing(usd_link, usd_sim, monkeypatch, prepared, playing):
    link = usd_link
    link._load_config["xform_props_pre_loaded"] = prepared
    usd_sim.is_stopped = lambda: not playing
    usd_sim.stage.GetPrimAtPath(link.prim_path + "/Visual").SetInstanceable(True)
    layer = usd_sim.stage.GetRootLayer()
    initial = layer.ExportToString()

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid native geometry must not construct an editable handle")

    monkeypatch.setattr(GeomPrim, "__init__", unexpected)
    with pytest.raises(AssertionError, match="instanceable"):
        link.update_meshes()
    assert layer.ExportToString() == initial


def test_native_reactivation_and_missing_geometry(usd_link, usd_sim, monkeypatch):
    from omnigibson.usd import geometry

    link = usd_link
    stage = usd_sim.stage
    relative = link.relative_prim_path + "/Visual"
    prim = stage.GetPrimAtPath(link.prim_path + "/Visual")
    child = stage.DefinePrim(prim.GetPath().AppendChild("inactive"), "Scope")
    child.SetActive(False)
    prim.SetActive(False)
    layer = stage.GetRootLayer()
    initial = layer.ExportToString()
    expected = GeomPrim(relative_prim_path=relative, name="probe")
    expected.load(link.scene)
    expected_layer = layer.ExportToString()
    assert stage.GetPrimAtPath(link.prim_path + "/Visual/inactive").IsActive()
    layer.ImportFromString(initial)

    def unexpected(*args, **kwargs):
        pytest.fail("Native geometry lookup must not fall back to a handle")

    monkeypatch.setattr(geometry, "NATIVE_ASSETS", True)
    monkeypatch.setattr(GeomPrim, "__init__", unexpected)
    record = geometry.import_visual_mesh(link.scene, relative, "probe")
    assert type(record) is ImportedMesh and record.prim.IsActive()
    assert tensor_signature(record.original_scale) == tensor_signature(expected.original_scale)
    assert layer.ExportToString() == expected_layer
    with pytest.raises(NotImplementedError, match="cannot be created from scratch"):
        geometry.import_visual_mesh(link.scene, relative + "/missing", "missing")
    assert layer.ExportToString() == expected_layer


@pytest.mark.parametrize("case", ["same", "eviction", "different_parent", "different_world", "broken_write"])
def test_verified_round_trips(usd_link, usd_sim, monkeypatch, case):
    link = usd_link
    writes, checks = [], []
    reset = TransformEditor._reset_xform_ops
    write = TransformEditor._set_parent_pose_attributes
    check = TransformEditor._verify_world_pose

    def observed_write(self, *args):
        write(self, *args)
        writes.append(self.prim_path)
        if len(writes) == 2 and case == "broken_write":
            self.prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(77, 0, 0))

    def observed_check(self, *args):
        checks.append(self.prim_path)
        check(self, *args)
        if len(checks) == 1:
            shape = usd_sim.stage.GetPrimAtPath(link.prim_path + "/Shape")
            if case == "different_parent":
                # Keep the next mesh's world transform identical despite the changed parent.
                link.prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(4, 2, 5))
                shape.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 2, 3))
            if case == "different_world":
                shape.GetAttribute("xformOp:translate").Set(Gf.Vec3d(1.0000000001, 2, 3))

    def observed_reset(self):
        if case == "eviction" and len(writes) == 1:
            authoring._PARENT_POSES.clear()
        reset(self)

    monkeypatch.setattr(TransformEditor, "_reset_xform_ops", observed_reset)
    monkeypatch.setattr(TransformEditor, "_set_parent_pose_attributes", observed_write)
    monkeypatch.setattr(TransformEditor, "_verify_world_pose", observed_check)
    if case == "broken_write":
        with pytest.raises(AssertionError, match="old_pos"):
            link.update_meshes()
    else:
        link.update_meshes()
    assert len(writes) == 2
    assert checks == (writes[:1] if case == "same" else writes)
    if case == "same":
        link.update_meshes()
        assert len(writes) == 4 and checks == [writes[0], writes[2]]


def test_different_scales_still_use_individual_geometry(usd_link, usd_sim, monkeypatch):
    link = usd_link
    stage = usd_sim.stage
    stage.GetPrimAtPath(link.prim_path + "/Shape").GetAttribute("xformOp:scale").Set(Gf.Vec3f(2, 3, 4))
    layer = stage.GetRootLayer()
    initial = layer.ExportToString()

    def load(enabled):
        link._defer_meshes = enabled
        link.update_meshes()
        result = [layer.ExportToString(), tensor_signature(link.center_of_mass)]
        for mesh in (link._geometry.visual["Visual"], link._geometry.collision["Shape"]):
            result.append(
                (
                    tensor_signature(mesh.original_scale),
                    tensor_signature(mesh.points_in_parent_frame),
                    tensor_signature(mesh.points_in_world_frame),
                )
            )
        assert result[-1] != result[-2]
        return result

    reference = load(False)
    assert layer.ImportFromString(initial)
    refresh_link_prim(link, usd_sim.stage)
    checks = []

    original_verify = TransformEditor._verify_world_pose

    def verify(self, *args):
        checks.append(self.prim_path)
        original_verify(self, *args)

    monkeypatch.setattr(TransformEditor, "_verify_world_pose", verify)
    assert load(True) == reference
    assert checks == [link.prim_path + "/Visual"]


def test_exact_pose_keys():
    assert authoring._world_pose_bytes((0.0, 0, 0), (0, 0, 0, 1)) != authoring._world_pose_bytes(
        (-0.0, 0, 0), (0, 0, 0, 1)
    )


def test_collision_data_follows_live_geometry(usd_link, usd_sim):
    from og_newton_runtime.geometry import CollisionGeometryPool

    link = usd_link
    usd_sim.physics_backend.collision_geometry = CollisionGeometryPool()
    link.update_meshes()
    record = link._geometry.collision["Shape"]
    assert type(record) is ImportedMesh
    assert record._collision_data is not None
    legacy = rigid_prim.get_mesh_volume_and_com
    volume, com = legacy(record.prim)
    assert volume == record._collision_data.volume
    assert tensor_signature(com) == tensor_signature(th.from_numpy(record._collision_data.center_mass()).float())
    assert record.imported_world_volume() == legacy(record.prim, world_frame=True)[0]
    # The per-handle buffers can be mutated by a client. Stored inputs are immutable.
    original = record._collision_data.source
    record.points[0, 0] = 77
    assert original.arrays()[0][0, 0] == 0.0
    mesh = UsdGeom.Mesh(record.prim)
    points = mesh.GetPointsAttr()
    assert points and points.Set(original.arrays()[0] * 2)
    assert record.imported_world_volume() is None
    assert link.volume == legacy(record.prim, world_frame=True)[0]
    assert link.collision_meshes["Shape"].points[0, 0] == 77


@pytest.mark.parametrize("visual", [False, True])
def test_volume_queries_preserve_imported_geometry(usd_link, usd_sim, visual):
    link = usd_link
    link.update_meshes()
    (record,) = link.geometry(visual=visual)
    assert type(record) is ImportedMesh
    points = th.tensor([[4.1, 4.1, 8.1], [8.0, 4.1, 8.1]])
    before = usd_sim.stage.GetRootLayer().ExportToString()
    result = link.check_points_in_volume(points, use_visual_meshes=visual)
    assert result.tolist() == [True, False]
    assert list(link.geometry(visual=visual)) == [record]
    triangulation = record.delaunay_triangulation
    public = link.visual_meshes if visual else link.collision_meshes
    (mesh,) = public.values()
    assert type(mesh) is GeomPrim
    assert mesh.delaunay_triangulation is triangulation
    assert tensor_signature(mesh.check_points_in_volume(points)) == tensor_signature(result)
    assert usd_sim.stage.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize("schema", [UsdGeom.Cone, UsdGeom.Cube, UsdGeom.Cylinder, UsdGeom.Sphere])
@pytest.mark.parametrize("prepared", [True, False])
def test_native_meta_geometry_matches_eager_import(usd_link, usd_sim, schema, prepared):
    from omnigibson.utils.object_utils import compute_base_aligned_bboxes

    link = usd_link
    link._load_config["xform_props_pre_loaded"] = prepared
    link.prim.CreateAttribute("ig:isMetaLink", Sdf.ValueTypeNames.Bool).Set(True)
    stage = usd_sim.stage
    layer = stage.GetRootLayer()
    shape = schema.Define(stage, link.prim_path + "/meta_fillable")
    shape.AddTranslateOp().Set(Gf.Vec3d(-1, 2, 3))
    shape.AddOrientOp().Set(Gf.Quatf(1))
    shape.AddScaleOp().Set(Gf.Vec3f(2, 1, 3))
    initial = layer.ExportToString()

    def capture(defer):
        link._defer_meshes = defer
        link.update_meshes()
        link._initialize()
        shapes = list(link.geometry(visual=True)) + list(link.geometry(visual=False))
        assert all(type(g) is (ImportedMesh if defer else GeomPrim) for g in shapes)
        analytic = link._geometry.visual["meta_fillable"]
        assert analytic.purpose == "guide"
        query = th.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        values = [tensor_signature(analytic.check_local_points_in_volume(query)), tensor_signature(link.center_of_mass)]
        before = layer.ExportToString()
        bounds = compute_base_aligned_bboxes(SimpleNamespace(links={"Link": link}))["Link"]["visual"]
        values.extend(tensor_signature(bounds[key]) for key in ("extent", "transform"))
        assert link._geometry.has_handles == (not defer)
        handles = []
        for group in (link.visual_meshes, link.collision_meshes):
            for name, mesh in group.items():
                assert type(mesh) is GeomPrim and mesh.initialized
                handles.append(
                    (
                        name,
                        mesh._mesh_type,
                        mesh.purpose,
                        tensor_signature(mesh.original_scale),
                        tensor_signature(mesh.dump_state(serialized=True)),
                    )
                )
        assert layer.ExportToString() == before
        return before, values, handles

    reference = capture(False)
    assert layer.ImportFromString(initial)
    refresh_link_prim(link, usd_sim.stage)
    assert capture(True) == reference


def test_geometry_lifecycle_is_scoped_to_one_import(usd_link, monkeypatch):
    link = usd_link
    link.update_meshes()
    first = link._geometry
    record = first.visual["Visual"]
    assert not first.has_handles and not first.initialized
    link._initialize()
    assert first.initialized and not first.has_handles
    assert not hasattr(record, "initialize") and "_state_size" not in vars(record)
    assert "_authoring" not in vars(record) and not hasattr(record, "finish_import")
    assert not any(isinstance(value, Usd.Prim) for value in vars(record).values())
    handle = link.visual_meshes["Visual"]
    assert handle.initialized and handle.state_size == 7
    link.update_meshes()
    assert link._geometry is not first and not link._geometry.initialized
    assert not link._geometry.has_handles
    new_handle = link.visual_meshes["Visual"]
    assert handle is not new_handle and not new_handle.initialized
    link._initialize()
    assert new_handle.initialized and new_handle.state_size == 7

    def fail(*args, **kwargs):
        pytest.fail("Removing private collision data should not publish it")

    assert not hasattr(record, "materialize")
    monkeypatch.setattr(GeomPrim, "__init__", fail)
    link.remove()


def test_geometry_removal_does_not_follow_a_replaced_stage(usd_link, usd_sim):
    from omnigibson.usd import NATIVE_ASSETS

    if not NATIVE_ASSETS:
        pytest.skip("Stage ownership is checked on native bindings")
    link = usd_link
    link.update_meshes()
    old = usd_sim.stage
    replacement = Usd.Stage.CreateInMemory()
    assert replacement
    path = link.prim_path + "/Visual"
    replacement.DefinePrim(path, "Mesh")
    usd_sim.stage = replacement
    with pytest.raises(ValueError, match="different stage"):
        link.remove()
    assert old.GetPrimAtPath(path)
    assert replacement.GetPrimAtPath(path)


def test_deferred_mesh_cannot_mix_data_from_two_stages(usd_link, usd_sim):
    from omnigibson.usd import NATIVE_ASSETS

    if not NATIVE_ASSETS:
        pytest.skip("Stage ownership is checked on native bindings")
    link = usd_link
    link.update_meshes()
    record = link._geometry.visual["Visual"]
    old = usd_sim.stage
    replacement = Usd.Stage.CreateInMemory()
    assert replacement
    replacement.GetRootLayer().TransferContent(old.GetRootLayer())
    replacement.GetPrimAtPath(record.prim_path).GetAttribute("xformOp:translate").Set(Gf.Vec3d(3, 4, 5))
    stages = (old, replacement)
    snapshots = [s.GetRootLayer().ExportToString() for s in stages]
    usd_sim.stage = replacement
    with pytest.raises(ValueError, match="different stage"):
        record.get_position_orientation()
    with pytest.raises(ValueError, match="different stage"):
        _ = record.scaled_transform
    with pytest.raises(ValueError, match="different stage"):
        _ = link.visual_meshes
    with pytest.raises(ValueError, match="different stage"):
        link.disable_collisions()
    with pytest.raises(ValueError, match="different stage"):
        link.set_collision_approximation("boundingCube")
    assert link._geometry.visual["Visual"] is record
    assert snapshots == [s.GetRootLayer().ExportToString() for s in stages]
    usd_sim.stage = old
    assert link.visual_meshes["Visual"].prim.GetStage() is old


@pytest.mark.parametrize("publish", [False, True])
def test_removed_link_cannot_modify_new_shapes_at_same_path(usd_link, usd_sim, publish):
    from usd_test_utils import define_rigid_link
    from omnigibson.usd import NATIVE_ASSETS

    if not NATIVE_ASSETS:
        pytest.skip("Native geometry ownership")
    link = usd_link
    link.update_meshes()
    private = link._geometry.visual["Visual"]
    if publish:
        assert link.visual_meshes["Visual"].loaded
    stage = usd_sim.stage
    path = link.prim_path
    link.remove()
    define_rigid_link(stage, path)
    expected = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError):
        private.purpose = "guide"
    with pytest.raises(ValueError):
        link.set_collision_approximation("boundingCube")
    with pytest.raises(ValueError):
        _ = link.collision_meshes
    with pytest.raises(ValueError):
        link.remove()
    assert stage.GetRootLayer().ExportToString() == expected


def test_removing_one_private_mesh_keeps_siblings_usable(usd_link, usd_sim):
    from omnigibson.usd.geometry import remove_prim_or_mesh

    link = usd_link
    link.update_meshes()
    visual = link._geometry.visual["Visual"]
    shape = link._geometry.collision["Shape"]
    remove_prim_or_mesh(visual)
    assert shape.prim.IsValid()
    assert link.collision_meshes["Shape"].prim == shape.prim
    usd_sim.stage.DefinePrim(visual.prim_path, "Mesh")
    with pytest.raises(ValueError):
        visual.purpose = "guide"
    link.update_meshes()
    assert link._geometry.visual["Visual"].prim.IsValid()


@pytest.mark.parametrize("refresh", [False, True])
def test_published_and_private_shape_references_retire_together(usd_link, usd_sim, refresh):
    from omnigibson.usd import NATIVE_ASSETS

    if not NATIVE_ASSETS:
        pytest.skip("Native geometry ownership")
    link = usd_link
    link.update_meshes()
    private = next(iter(link.geometry(visual=True)))
    handle = link.visual_meshes["Visual"]
    sibling = next(iter(link.geometry(visual=False)))
    if refresh:
        link.update_meshes()
        assert link.visual_meshes["Visual"].is_valid()
    else:
        handle.remove()
        usd_sim.stage.DefinePrim(private.prim_path, "Mesh")
        assert sibling.prim.IsValid()
    before = usd_sim.stage.GetRootLayer().ExportToString()
    assert not handle.is_valid()
    for shape in (private, handle):
        with pytest.raises(ValueError):
            shape.purpose = "guide"
    handle.remove()
    assert usd_sim.stage.GetRootLayer().ExportToString() == before


def test_link_bounding_boxes_do_not_publish_editable_meshes(usd_link, usd_sim):
    from omnigibson.utils.object_utils import compute_base_aligned_bboxes

    link = usd_link
    link.update_meshes()
    obj = SimpleNamespace(links={"Link": link})
    before = usd_sim.stage.GetRootLayer().ExportToString()
    expected = th.eye(4)
    expected[:3, 3] = th.tensor([2, 3, 4])
    for publish in (False, True):
        if publish:
            assert link.collision_meshes and link.visual_meshes
        boxes = compute_base_aligned_bboxes(obj)["Link"]
        assert list(boxes) == ["collision", "visual"]
        for box in boxes.values():
            assert tensor_signature(box["extent"]) == tensor_signature(th.full((3,), 2.0))
            assert tensor_signature(box["transform"]) == tensor_signature(expected)
        assert link._geometry.has_handles == publish
    assert usd_sim.stage.GetRootLayer().ExportToString() == before
    mesh = link.visual_meshes["Visual"]
    assert mesh.points[1, 0] == 1
    points = mesh.get_attribute("points")
    points[1] = Gf.Vec3f(3, 0, 0)
    mesh.set_attribute("points", points)
    changed = compute_base_aligned_bboxes(obj)["Link"]
    assert changed["visual"]["extent"].tolist() == [6.0, 2.0, 2.0]
    assert changed["collision"]["extent"].tolist() == [2.0, 2.0, 2.0]


@pytest.mark.parametrize("native, renderer", [(True, "none"), (False, "none"), (True, "warp")])
def test_collision_pool_lifetime(monkeypatch, native, renderer):
    from og_newton_runtime.geometry import CollisionGeometryPool
    from omnigibson.physics_backends import newton_backend

    flags = SimpleNamespace(RENDER_BACKEND="none")
    monkeypatch.setattr(newton_backend, "gm", flags)
    monkeypatch.setattr(newton_backend, "NATIVE_ASSETS", True)
    backend = newton_backend.NewtonBackend()
    assert backend.collision_geometry is None
    backend.create_physics_context(1 / 120, 1 / 30, device="cpu")
    first = backend.collision_geometry
    assert isinstance(first, CollisionGeometryPool)
    monkeypatch.setattr(newton_backend, "NATIVE_ASSETS", native)
    flags.RENDER_BACKEND = renderer
    backend.create_physics_context(1 / 120, 1 / 30, device="cpu")
    if native and renderer == "none":
        assert isinstance(backend.collision_geometry, CollisionGeometryPool)
        assert backend.collision_geometry is not first
    else:
        assert backend.collision_geometry is None


@pytest.mark.parametrize("deferred", [False, True])
def test_mesh_refresh_recomputes_link_geometry(usd_link, usd_sim, monkeypatch, deferred):
    link = usd_link
    link._defer_meshes = deferred
    link.update_meshes()
    old_volume = link.volume
    old_visual = link.visual_boundary_points_local
    old_collision = link.collision_boundary_points_local
    old_data = link.collision_mesh_cpu_data
    assert old_volume > 0 and old_data is link.collision_mesh_cpu_data

    def fail(*args, **kwargs):
        raise ValueError("Invalid replacement")

    with monkeypatch.context() as patch:
        patch.setattr(rigid_prim, "import_link_geometry", fail)
        with pytest.raises(ValueError, match="Invalid replacement"):
            link.update_meshes()
    assert link.collision_mesh_cpu_data is old_data
    assert link.visual_boundary_points_local is old_visual
    assert link.collision_boundary_points_local is old_collision
    for name in ("Visual", "Shape"):
        mesh = UsdGeom.Mesh.Get(usd_sim.stage, f"{link.prim_path}/{name}")
        assert mesh
        mesh.GetPointsAttr().Set([(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1)])

    link.update_meshes()
    assert link.volume == 2 * old_volume
    assert link.visual_boundary_points_local[:, 0].max() == old_visual[:, 0].max() + 2
    assert link.collision_boundary_points_local[:, 0].max() == old_collision[:, 0].max() + 2
    new_data = link.collision_mesh_cpu_data
    assert new_data is link.collision_mesh_cpu_data
    assert new_data[0][:, 0].max() == old_data[0][:, 0].max() + 2
    assert tensor_signature(new_data[1]) == tensor_signature(old_data[1])
    assert link._geometry.has_handles == (not deferred)


def test_collision_import_reuses_composed_shape(usd_link, usd_sim, monkeypatch):
    from og_newton_runtime.geometry import CollisionGeometryPool

    usd_sim.physics_backend.collision_geometry = CollisionGeometryPool()

    def unexpected(mesh):
        raise AssertionError("The link importer already holds this USD shape")

    with monkeypatch.context() as importing:
        importing.setattr(ImportedMesh, "prim", property(unexpected))
        usd_link.update_meshes()
    (shape,) = usd_link.geometry(visual=False)
    assert isinstance(shape, ImportedMesh)
    assert shape.purpose == "guide"
    assert shape.points.shape == (4, 3)
    assert th.equal(shape.original_scale, shape.scale)
