"""Compare fully built Newton models after importing the same articulated USD asset."""

from contextlib import nullcontext
from types import SimpleNamespace

import newton
import pytest
import torch as th
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from usd_test_utils import define_rigid_link

import omnigibson as og
from og_newton_runtime.entities import NewtonEntityIndex
from omnigibson.entities import rigid
from omnigibson.objects.newton_entity import NewtonDynamicLink
from omnigibson.physics_backends import newton_backend
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.entity import import_entity


def _make_sim(monkeypatch, native):
    sim = SimpleNamespace(
        device="cpu",
        editing_usd=nullcontext,
        is_stopped=lambda: True,
        floor_plane=None,
        fabric_hierarchy=None,
        render_backend=SimpleNamespace(supports_materials=False),
    )
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr("omnigibson.usd.authoring._PARENT_POSES", {})
    monkeypatch.setattr("omnigibson.utils.usd_utils._MESH_VOLUME_AND_COM", {})
    monkeypatch.setattr(newton_backend, "gm", SimpleNamespace(RENDER_BACKEND="none"))
    monkeypatch.setattr(
        rigid,
        "gm",
        SimpleNamespace(
            PHYSICS_BACKEND="newton",
            RENDER_BACKEND="none",
            VISUAL_ONLY=False,
        ),
    )
    sim.physics_backend = newton_backend.NewtonBackend(sim)
    sim.stage = sim.physics_backend.create_physics_context(1 / 120, 1 / 30, "cpu").stage
    # The simulator builds its empty world before importing scene objects.
    sim.physics_backend._model = newton.ModelBuilder().finalize(device="cpu")
    return sim


def _load(monkeypatch, native, fixed):
    stage = _make_sim(monkeypatch, native).stage
    scene = SimpleNamespace(prim_path="/World/scene_0")
    root = scene.prim_path + "/arm"
    UsdGeom.Xform.Define(stage, root)
    # Authored order differs from lexical order. Use different masses and transforms
    # so that a body swap cannot pass by comparing identical rows.
    if native:
        cls = NewtonDynamicLink
    else:
        from omnigibson.usd.legacy import RigidDynamicPrim

        cls = RigidDynamicPrim
    for name, mass in (("base", 3.0), ("arm", 1.5)):
        prim = define_rigid_link(stage, root + "/" + name)
        prim.AddScaleOp().Set(Gf.Vec3f(1.0, mass, 1.0))
        link = cls(
            relative_prim_path="/arm/" + name, name=name, load_config={"mass": mass, "xform_props_pre_loaded": False}
        )
        if native:
            assert isinstance(link, NewtonDynamicLink)
            import_entity(link, scene, child=prim.GetPrim())
        else:
            link.load(scene)
        assert link._geometry is not None and link._geometry.has_handles == (not native)

    joint = UsdPhysics.RevoluteJoint.Define(stage, root + "/hinge")
    assert joint
    joint.CreateBody0Rel().SetTargets([root + "/base"])
    joint.CreateBody1Rel().SetTargets([root + "/arm"])
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(-35.0)
    joint.CreateUpperLimitAttr(70.0)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(root))

    builder = newton.ModelBuilder()
    info = builder.add_usd(
        stage,
        root_path=root,
        floating=not fixed,
        enable_self_collisions=False,
        collapse_fixed_joints=False,
        load_visual_shapes=False,
        schema_resolvers=[],
        hide_collision_shapes=True,
    )
    maps = {k: list(info[k].items()) for k in ("path_body_map", "path_joint_map", "path_shape_map")}
    model = builder.finalize(device="cpu")
    _verify_host_topology(builder, model, info["path_body_map"], info["path_joint_map"])
    return stage.GetRootLayer().ExportToString(), maps, model


def _verify_host_topology(builder, model, bodies, joints):
    index = NewtonEntityIndex.from_builder(builder, bodies, joints, int(newton.JointType.FREE))
    for host, device in (
        (index.parent, model.joint_parent),
        (index.child, model.joint_child),
        (index.types, model.joint_type),
        (index.q_start, model.joint_q_start),
        (index.qd_start, model.joint_qd_start),
        (index.shape_body, model.shape_body),
    ):
        actual = device.numpy()
        assert host.dtype == actual.dtype and host.shape == actual.shape
        assert host.tobytes() == actual.tobytes()
        assert not host.flags.writeable


def test_empty_world_uses_the_same_end_offsets():
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        _verify_host_topology(builder, builder.finalize(device="cpu"), {}, {})


@pytest.mark.parametrize("fixed", [False, True])
def test_finalized_model_matches_legacy_import(monkeypatch, fixed):
    with wp.ScopedDevice("cpu"):
        usd, maps, expected = _load(monkeypatch, native=False, fixed=fixed)
        layer, indices, actual = _load(monkeypatch, native=True, fixed=fixed)
    assert layer == usd
    assert indices == maps
    assert actual.body_count == actual.shape_count == 2
    assert actual.joint_count == 2
    authored = {
        "body_mass": [3.0, 1.5],
        "joint_parent": [-1, 0],
        "joint_child": [0, 1],
        "shape_body": [0, 1],
    }
    assert actual.body_label == expected.body_label
    assert actual.joint_label == expected.joint_label
    for field in (
        *authored,
        "body_q",
        "body_qd",
        "body_inv_mass",
        "body_com",
        "body_inertia",
        "body_inv_inertia",
        "joint_type",
        "joint_axis",
        "joint_X_p",
        "joint_X_c",
        "joint_limit_lower",
        "joint_limit_upper",
        "joint_q",
        "joint_qd",
        "shape_transform",
        "shape_scale",
        "shape_type",
        "shape_flags",
    ):
        reference, candidate = getattr(expected, field), getattr(actual, field)
        assert reference is not None and candidate is not None, field
        a, b = reference.numpy(), candidate.numpy()
        if field in authored:
            assert b.tolist() == authored[field], field
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), field


@pytest.mark.skipif(not NATIVE_ASSETS, reason="Stage ownership of native body handles")
def test_body_cannot_edit_same_path_on_replacement_stage(monkeypatch):
    with wp.ScopedDevice("cpu"):
        sim = _make_sim(monkeypatch, native=True)
        original = sim.stage
        scene = SimpleNamespace(prim_path="/World/scene_0")
        prim = define_rigid_link(original, scene.prim_path + "/arm/base")
        link = NewtonDynamicLink(
            relative_prim_path="/arm/base", name="base", load_config={"mass": 3.0, "xform_props_pre_loaded": False}
        )
        import_entity(link, scene, child=prim.GetPrim())
        mass = link.mass
        assert isinstance(mass, th.Tensor) and mass.item() == 3.0
        sim.stage = Usd.Stage.CreateInMemory()
        assert sim.stage
        sim.stage.GetRootLayer().TransferContent(original.GetRootLayer())
        before = sim.stage.GetRootLayer().ExportToString()
        assert not link.is_valid()
        with pytest.raises(ValueError):
            link.mass = 10.0
        with pytest.raises(ValueError):
            link.density = 10.0
        with pytest.raises(ValueError):
            link.disable_gravity()
        assert sim.stage.GetRootLayer().ExportToString() == before
        sim.stage = original
        link.mass = 5.0
        mass = link.mass
        assert isinstance(mass, th.Tensor) and mass.item() == 5.0
