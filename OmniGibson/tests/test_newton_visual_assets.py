"""Marker, emitter and material edits must preserve the composed USD layer."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch as th
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from usd_test_utils import tensor_signature

from omnigibson.entities import rigid as rigid_prim
from omnigibson.usd.geometry import ImportedMesh
from omnigibson.usd.handles import GeomPrim


@pytest.mark.parametrize("effect", ["STEAM", "FIRE"])
def test_emitter_frame_preserves_layer_and_pose(usd_link, usd_sim, monkeypatch, effect):
    from omnigibson.objects import usd_object
    from omnigibson.objects.dataset_object import DatasetObject
    from omnigibson.usd import transform
    from omnigibson.utils.constants import EmitterType

    link = usd_link
    layer = usd_sim.stage.GetRootLayer()
    initial = layer.ExportToString()
    monkeypatch.setattr(usd_sim, "get_sim_step_dt", lambda: 1 / 120, raising=False)
    monkeypatch.setattr(usd_sim, "usd_revision", 0, raising=False)
    emitter_type = EmitterType[effect]
    monkeypatch.setattr(DatasetObject, "native_bbox", th.tensor([1.0, 2.0, 3.0]))
    monkeypatch.setattr(DatasetObject, "scale", th.ones(3))

    def capture(native):
        monkeypatch.setattr(transform, "NATIVE_ASSETS", native)
        monkeypatch.setattr(usd_object, "_EMITTER_LAYER_COUNTER", 2)
        obj = object.__new__(DatasetObject)
        obj._name = "box"
        obj._scene = link.scene
        obj._root_link_name = "base"
        obj._links = {"base": link}
        obj._states = {usd_object.OnFire: None}
        obj._emitters = {}
        obj._create_emitter_apis(emitter_type)
        info = obj._emitters[emitter_type]
        assert isinstance(info["mesh"], transform.AuthoredFrame if native else GeomPrim)
        pose = tuple(map(tensor_signature, info["canonical_pose"]))
        before = layer.ExportToString()
        obj._sync_emitter_mesh_on_usd(emitter_type)
        name = "flowEmitterBox" if effect == "STEAM" else "flowEmitterSphere"
        enabled = info["mesh"].prim.GetChild(name).GetAttribute("enabled")
        layers = [layer.ExportToString()]
        for value in (True, True, False, False):
            obj.set_emitter_enabled(emitter_type, value)
            assert enabled.Get() is value
            layers.append(layer.ExportToString())
        if native:
            assert not any(isinstance(value, Usd.Prim) for value in info.values())
            # While idle, even a lookup of the emitter node is unnecessary.
            with monkeypatch.context() as no_lookup:

                def unexpected(frame):
                    raise AssertionError("Unexpected query for a disabled emitter")

                no_lookup.setattr(transform.AuthoredFrame, "prim", property(unexpected))
                obj.set_emitter_enabled(emitter_type, False)

            enabled.Set(True)
            usd_sim.usd_revision += 1
            obj.set_emitter_enabled(emitter_type, False)
            assert enabled.Get() is False
            usd_sim.usd_revision = None
            enabled.Set(True)
            obj.set_emitter_enabled(emitter_type, False)
            assert enabled.Get() is False
        return pose, before, layers

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


def test_toggle_public_matrix_replacement_expires_on_rebuild(monkeypatch):
    from omnigibson.object_states import toggle

    state_cls = toggle.ToggledOn
    replacement = SimpleNamespace(color=None)
    state = object.__new__(state_cls)
    state.marker = None
    obj = SimpleNamespace(states={state_cls: state}, state_updated=lambda: None)
    monkeypatch.setattr(state_cls, "IDX_OBJS", [[obj]])
    monkeypatch.setattr(state_cls, "VALUES_CPU", th.tensor([[True]]))
    monkeypatch.setattr(state_cls, "PREV_VALUES", th.tensor([[False]]))
    monkeypatch.setattr(state_cls, "visual_markers", [[replacement]])
    state_cls.post_update()
    assert replacement.color is state_cls.COLOR_ON

    # Only the layout matters here. Do not allocate the four GPU input buffers.
    monkeypatch.setattr(toggle, "create_tensor_from_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(toggle, "wp", SimpleNamespace(array=lambda *args, **kwargs: None, vec3=None))
    for key in (
        "_marker_to_obj_idx_flat",
        "_marker_parent_link_idx",
        "_marker_radii",
        "_marker_local_offset",
        "_marker_finger_pair",
    ):
        monkeypatch.setattr(state_cls, key, None)
    state_cls._init_marker(1, 1, [])
    markers = state_cls.visual_markers
    assert markers is not None and markers == [[None]]
    assert markers is state_cls.visual_markers
    replacement.color = None
    markers[0][0] = replacement
    state_cls.post_update()
    assert replacement.color is state_cls.COLOR_ON


@pytest.mark.parametrize("public_first", [False, True])
def test_toggle_marker_authoring_and_publication(usd_link, usd_sim, monkeypatch, public_first):
    from omnigibson.object_states.toggle import ToggledOn, _pending_visual_markers
    from omnigibson.usd import geometry
    from omnigibson.utils.constants import PrimType

    link = usd_link
    stage = usd_sim.stage
    layer = stage.GetRootLayer()
    path = link.prim_path + "/visuals/mesh_0"
    assert Sdf.CopySpec(layer, link.prim_path + "/Visual", layer, link.prim_path + "/mesh_0")
    assert not stage.GetPrimAtPath(path)
    initial = layer.ExportToString()
    monkeypatch.setattr(usd_sim.render_backend, "recompute_extents", lambda p: None, raising=False)
    monkeypatch.setattr(geometry, "gm", rigid_prim.gm)
    monkeypatch.setattr(usd_sim, "is_stopped", lambda: False)

    def capture(native):
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        obj = SimpleNamespace(name="switch", scene=link.scene, prim_type=PrimType.RIGID, state_updated=lambda: None)
        state = ToggledOn(obj)
        obj.states = {ToggledOn: state}
        state._links = {"togglebutton": link}
        monkeypatch.setattr(state, "initialize_link_mixin", lambda: None)
        monkeypatch.setattr(ToggledOn, "IDX_OBJS", [[obj, None]])
        monkeypatch.setattr(ToggledOn, "visual_markers", _pending_visual_markers)
        monkeypatch.setattr(ToggledOn, "VALUES_CPU", th.tensor([[True, False]]))
        monkeypatch.setattr(ToggledOn, "PREV_VALUES", th.tensor([[False, False]]))
        state._initialize()
        raw = state._marker
        assert isinstance(raw, ImportedMesh if native else GeomPrim)
        radius = th.min(raw.extent * raw.scale.cpu())
        ToggledOn.post_update()
        assert state._marker is raw
        assert vars(ToggledOn)["visual_markers"] is _pending_visual_markers
        before = layer.ExportToString()
        first = state.marker if public_first else None
        markers = ToggledOn.visual_markers
        assert markers is not None and markers is ToggledOn.visual_markers
        public = markers[0][0]
        assert public is state.marker and (not public_first or public is first)
        assert markers[0][1] is None
        assert isinstance(public, GeomPrim) and public.initialized and public.visible
        assert public.state_size == 7 and public.loaded
        color = public.color
        assert color is not None and th.equal(color, ToggledOn.COLOR_ON)
        assert before == layer.ExportToString()
        state._sync_marker_color(False)
        color = public.color
        assert color is not None and th.equal(color, ToggledOn.COLOR_OFF)
        return (
            tensor_signature(radius),
            tensor_signature(public.dump_state(serialized=True)),
            public.get_init_info(),
            before,
            layer.ExportToString(),
        )

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


@pytest.mark.parametrize("feature", ["toggle", "remover", "applier"])
@pytest.mark.parametrize("publish", [False, True])
def test_removed_state_cannot_publish_another_objects_geometry(usd_link, usd_sim, monkeypatch, feature, publish):
    from omnigibson.object_states.particle_modifier import ParticleApplier, ParticleRemover
    from omnigibson.object_states.toggle import ToggledOn
    from omnigibson.usd import geometry
    from omnigibson.utils.constants import PrimType

    if not geometry.NATIVE_ASSETS:
        pytest.skip("Deferred state geometry")
    monkeypatch.setattr(geometry, "gm", rigid_prim.gm)
    scene = usd_link.scene
    obj = SimpleNamespace(name="switch", scene=scene, prim_type=PrimType.RIGID)
    mesh = geometry.import_visual_mesh(scene, "/Object/Link/Visual", "auxiliary")
    assert isinstance(mesh, ImportedMesh)
    if feature == "toggle":
        state = ToggledOn(obj)
        state._marker = mesh
        field = "marker"
    else:
        state = object.__new__(ParticleRemover if feature == "remover" else ParticleApplier)
        state.obj = obj
        state._projection_mesh = mesh
        if isinstance(state, ParticleApplier):
            state.projection_system_prim = None
        field = "projection_mesh"

    handle = getattr(state, field) if publish else None
    # USDObject removes the whole subtree before notifying its states.
    stage = usd_sim.stage
    stage.RemovePrim(usd_link.prim_path)
    state.remove()
    stage.DefinePrim(mesh.prim_path, "Mesh")
    before = stage.GetRootLayer().ExportToString()
    if publish:
        assert handle is not None and not handle.is_valid()
        with pytest.raises(ValueError):
            handle.visible = False
    else:
        with pytest.raises(ValueError):
            getattr(state, field)
    with pytest.raises(ValueError):
        mesh.purpose = "guide"
    assert stage.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("opacity", [0.375, th.tensor(0.375)])
def test_primitive_appearance_preserves_mesh_identity(usd_link, usd_sim, monkeypatch, published, opacity):
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject
    from omnigibson.utils.constants import PrimType

    link = usd_link
    link.update_meshes()
    link._initialize()
    before = link.visual_meshes["Visual"] if published else link._geometry.visual["Visual"]
    assert type(before) is (GeomPrim if published else ImportedMesh)
    obj = object.__new__(PrimitiveObject)
    obj._links = {"root": link}
    obj._root_link_name = "root"
    obj._prim_type = PrimType.RIGID
    obj._load_config = {"color": (0.125, 0.25, 0.5), "opacity": opacity}
    monkeypatch.setattr(USDObject, "_initialize", lambda self: None)
    obj._initialize()
    assert link._geometry.visual["Visual"] is before
    layer = usd_sim.stage.GetRootLayer()
    authored = layer.ExportToString()
    mesh = link.visual_meshes["Visual"]
    assert mesh.loaded and mesh.initialized and mesh is link.visual_meshes["Visual"]
    assert mesh.opacity.item() == 0.375
    assert mesh.color.tolist() == [0.125, 0.25, 0.5]
    assert layer.ExportToString() == authored


@pytest.mark.parametrize(
    "kind,dimensions,scale",
    [
        ("Sphere", {"radius": 0.25}, [0.5, 0.5, 0.5]),
        ("Cylinder", {"radius": 0.125, "height": 0.75}, [0.25, 0.25, 0.75]),
        ("Cube", {"size": 0.25}, [0.25, 0.25, 0.25]),
    ],
)
def test_primitive_resize_resolves_meshes_on_demand(usd_link, usd_sim, monkeypatch, kind, dimensions, scale):
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject
    from omnigibson.utils.constants import PrimType

    stage = usd_sim.stage
    path = usd_link.prim_path + "/sample"
    root = stage.DefinePrim(path, "Xform")
    stage.DefinePrim(path + "/base_link", "Xform")
    for name in ("visuals", "collisions"):
        mesh = UsdGeom.Mesh.Define(stage, path + "/base_link/" + name)
        assert mesh
        mesh.CreatePointsAttr([(1, 1, 1)])
        mesh.CreateNormalsAttr([(-1, -1, -1)])
    monkeypatch.setattr(PrimitiveObject, "prim", property(lambda self: root))
    monkeypatch.setattr(PrimitiveObject, "prim_path", property(lambda self: path))
    monkeypatch.setattr(USDObject, "_post_load", lambda self: None)
    usd_sim.render_backend.create_default_pbr_material = lambda **kwargs: None
    obj = object.__new__(PrimitiveObject)
    obj._extents = th.ones(3)
    obj._primitive_type = kind
    obj._prim_type = PrimType.RIGID
    obj._root_link_name = "base_link"
    obj._links = {"base_link": SimpleNamespace(set_collision_approximation=lambda approx: None)}
    obj._load_config = dict(scale=None, size=None, radius=None, height=None)
    obj._loaded = True
    obj._post_load()
    assert not any(isinstance(v, UsdGeom.Mesh) for v in vars(obj).values())
    for dim, value in dimensions.items():
        setattr(obj, dim, value)
    for name in ("visuals", "collisions"):
        mesh = stage.GetPrimAtPath(path + "/base_link/" + name)
        assert mesh and mesh.IsA(UsdGeom.Mesh)
        assert list(mesh.GetAttribute("points").Get()[0]) == scale
        assert list(mesh.GetAttribute("normals").Get()[0]) == [-x for x in scale]
        extent = mesh.GetAttribute("extent").Get()
        assert [list(vec) for vec in extent] == [[sign * x / 2 for x in scale] for sign in (-1, 1)]


def test_assisted_grasp_markers(usd_link, usd_sim, monkeypatch):
    from omnigibson.robots.robot import GraspingPoint, Robot
    from omnigibson.usd import geometry
    from omnigibson.utils.usd_utils import _create_mesh_prim_standalone

    robot = object.__new__(Robot)
    robot._scene = usd_link.scene
    robot._links = {"finger": usd_link}
    points = {"arm": [GraspingPoint("finger", (0.25, 0.5, -0.125))]}
    monkeypatch.setattr(Robot, "assisted_grasp_start_points", points)
    monkeypatch.setattr(Robot, "assisted_grasp_end_points", {"arm": None})
    monkeypatch.setattr(geometry, "gm", rigid_prim.gm)
    usd_sim.editing_usd = lambda stage=None: nullcontext()
    usd_sim.render_backend.create_primitive_mesh = _create_mesh_prim_standalone
    layer = usd_sim.stage.GetRootLayer()
    initial = layer.ExportToString()
    monkeypatch.setattr(geometry, "NATIVE_ASSETS", False)
    robot._draw_grasp_points()
    expected = layer.ExportToString()
    layer.ImportFromString(initial)
    monkeypatch.setattr(geometry, "NATIVE_ASSETS", True)
    monkeypatch.setattr(GeomPrim, "__init__", lambda *a, **kw: pytest.fail("Debug sphere published a GeomPrim"))
    robot._draw_grasp_points()
    assert layer.ExportToString() == expected
    prim = usd_sim.stage.GetPrimAtPath(usd_link.prim_path + "/ag_point_0")
    assert tuple(prim.GetAttribute("xformOp:translate").Get()) == (0.25, 0.5, -0.125)


def test_explicit_link_material_does_not_publish_collision_meshes(usd_link, usd_sim, monkeypatch):
    from omnigibson.objects import usd_object

    monkeypatch.setattr(usd_object, "gm", rigid_prim.gm)
    obj = object.__new__(usd_object.USDObject)
    obj._links = {"finger": usd_link}
    monkeypatch.setattr(usd_object.USDObject, "prim_path", property(lambda self: usd_link.prim_path))
    layer = usd_sim.stage.GetRootLayer()
    initial = layer.ExportToString()

    def author(defer):
        usd_link._defer_meshes = defer
        usd_link.update_meshes()
        previous = usd_link._geometry.collision["Shape"]
        params = dict(static_friction=0.625, dynamic_friction=0.375, restitution=0.25)
        # save_init_info retains the caller's dictionary for scene serialization.
        config = {"finger": params.copy()}
        obj._link_physics_materials = config
        obj._bind_link_physics_materials()
        assert config == {"finger": params}
        assert usd_link._geometry.collision["Shape"] is previous
        material = obj._link_physics_materials["finger"]
        assert isinstance(material, usd_object.PhysicsMaterial)
        assert material.prim_path == obj.prim_path + "/Looks/finger_physics_mat"
        assert material.prim.GetAttribute("physics:staticFriction").Get() == 0.625
        assert material.get_static_friction() == 0.625
        assert material.get_dynamic_friction() == 0.375
        assert material.get_restitution() == 0.25
        authored = layer.ExportToString()
        assert usd_link.collision_meshes["Shape"].get_applied_physics_material() is material
        assert layer.ExportToString() == authored
        return authored

    expected = author(False)
    layer.ImportFromString(initial)
    assert author(True) == expected


def test_physics_material_reuses_authored_values_and_schema_defaults(usd_link, usd_sim):
    from omnigibson.utils.usd_utils import PhysicsMaterial

    path = usd_link.prim_path + "/Looks/material"
    with usd_sim.editing_usd():
        material = PhysicsMaterial(path, static_friction=0.625)
    api = UsdPhysics.MaterialAPI(material.prim)
    static = api.GetStaticFrictionAttr()
    dynamic = api.GetDynamicFrictionAttr()
    restitution = api.GetRestitutionAttr()
    assert static and dynamic and restitution
    assert not dynamic.HasAuthoredValueOpinion()
    assert not restitution.HasAuthoredValueOpinion()
    assert material.get_dynamic_friction() == dynamic.Get()
    assert material.get_restitution() == restitution.Get()
    with usd_sim.editing_usd():
        second = PhysicsMaterial(path)
        assert second.get_static_friction() == 0.625
        second.set_static_friction(friction=0.75)
        second.set_dynamic_friction(friction=0.5)
        second.set_restitution(restitution=0.125)
    assert material.get_static_friction() == static.Get() == 0.75
    assert material.get_dynamic_friction() == dynamic.Get() == 0.5
    assert material.get_restitution() == restitution.Get() == 0.125
