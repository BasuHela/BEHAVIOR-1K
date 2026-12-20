"""A manual topology refresh retires the previous links and joints without deleting their USD."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch as th
import warp as wp
from pxr import Usd, UsdPhysics
from usd_test_utils import tensor_signature

from og_newton_runtime.entities import NewtonEntityIndex
from omnigibson.controllers.controller_base import ControlType
from omnigibson.objects.newton_entity import NewtonDynamicLink, NewtonEntity, NewtonJoint, NewtonKinematicLink
from omnigibson.physics_backends.newton_backend import NewtonRigidBodyHandle
from omnigibson.usd import NATIVE_ASSETS

pytestmark = pytest.mark.skipif(not NATIVE_ASSETS, reason="Native ownership during explicit refresh")


def load_entity(monkeypatch, scene, kinematic):
    obj = NewtonEntity(relative_prim_path="/Object", name="box", load_config={"kinematic_only": kinematic})
    # Only bind the existing nodes. No PhysX schemas or simulator startup.
    monkeypatch.setattr(NewtonEntity, "_post_load", NewtonEntity.update_links)
    monkeypatch.setattr(NewtonKinematicLink, "_post_load", NewtonKinematicLink.update_meshes)
    monkeypatch.setattr(NewtonDynamicLink, "_post_load", lambda self: None)
    obj.load(scene)
    return obj


def test_link_refresh_retires_previous_geometry(usd_link, usd_sim, monkeypatch):
    obj = load_entity(monkeypatch, usd_link.scene, kinematic=True)
    old = obj.root_link
    shape = next(iter(old.geometry(visual=True)))
    obj.update_links()
    current = obj.root_link
    assert current is not old and current.is_valid()
    layer = usd_sim.stage.GetRootLayer()
    before = layer.ExportToString()
    assert not old.is_valid()
    with pytest.raises(ValueError):
        old.visible = False
    with pytest.raises(ValueError):
        shape.purpose = "guide"
    with pytest.raises(ValueError):
        old.remove()
    assert layer.ExportToString() == before
    assert current.visual_meshes["Visual"].is_valid()


@pytest.fixture
def articulation(usd_link, usd_sim, monkeypatch):
    obj = load_entity(monkeypatch, usd_link.scene, kinematic=False)
    path = obj.prim_path + "/hinge"
    UsdPhysics.RevoluteJoint.Define(usd_sim.stage, path)
    obj._articulation_view = SimpleNamespace(
        has_dof_metadata=True,
        num_dof=1,
        joint_count=1,
        joint_dof_counts=[1],
        joint_names=["hinge"],
        joint_dof_offsets=[0],
        dof_path=lambda offset: path,
        dof_index_of_path=lambda name: 0,
        get_gains=lambda **kwargs: (th.zeros(1, 1), th.zeros(1, 1)),
        get_joint_positions=lambda joint_indices: th.tensor([[0.25]]),
        get_joint_velocities=lambda joint_indices: th.tensor([[-0.5]]),
        get_measured_joint_efforts=lambda joint_indices: th.zeros(1, 1),
        get_applied_actions=lambda: SimpleNamespace(
            joint_positions=th.tensor([[0.75]]), joint_velocities=th.tensor([[0.125]])
        ),
    )
    monkeypatch.setattr(obj, "update_handles", lambda: None)
    monkeypatch.setattr(obj, "_update_joint_limits", lambda: None)
    obj.update_joints()
    return obj


@pytest.mark.parametrize("dynamic", [False, True])
def test_rigid_link_size_without_a_state_dump(usd_link, usd_sim, monkeypatch, dynamic):
    link = load_entity(monkeypatch, usd_link.scene, kinematic=not dynamic).root_link
    if dynamic:
        usd_sim.is_playing = lambda: True
        usd_sim.physics_backend.physics_sim_view = None
        link._rigid_prim_view = SimpleNamespace(
            is_valid=True,
            initialize=lambda view: None,
            set_coms=lambda positions: None,
            get_world_poses=lambda clone: (th.zeros(1, 3), th.tensor([[1.0, 0, 0, 0]])),
            get_linear_velocities=lambda clone: th.zeros(1, 3),
            get_angular_velocities=lambda clone: th.ones(1, 3),
        )
        link.update_meshes()
    with patch.object(link, "_dump_state", side_effect=AssertionError("Unexpected initialization read")):
        link.initialize()
    state = link.dump_state(serialized=True)
    assert link.state_size == len(state) == (13 if dynamic else 7)
    assert link.deserialize(state)[1] == len(state)


def test_joint_size_without_a_state_dump(articulation):
    with patch.object(NewtonJoint, "_dump_state", side_effect=AssertionError("Unexpected initialization read")):
        articulation.update_joints()
    joint = articulation.joints["hinge"]
    assert joint.state_size == len(joint.dump_state(serialized=True)) == 4


@pytest.fixture
def mixed_joints(articulation, usd_sim):
    obj = articulation
    view = obj._articulation_view
    hinge = obj.prim_path + "/hinge"
    ball = obj.prim_path + "/ball"
    assert UsdPhysics.SphericalJoint.Define(usd_sim.stage, ball)
    view.num_dof = 4
    view.joint_count = 4
    view.joint_names = ["fixed", "hinge", "anchor", "ball"]
    view.joint_dof_counts = [0, 1, 0, 3]
    view.joint_dof_offsets = [0, 0, 1, 1]
    view.dof_path = [hinge, ball, ball, ball].__getitem__
    return obj


def test_joint_import_follows_backend_rows_without_a_reverse_lookup(mixed_joints):
    obj = mixed_joints
    view = obj._articulation_view
    with patch.object(view, "dof_index_of_path", side_effect=AssertionError("Already have the joint row")):
        obj.update_joints()
        assert list(obj.joints) == ["hinge", "ball"]
        for joint in obj.joints.values():
            joint.update_handles()
    assert obj.joints["hinge"].dof_indices == [0]
    assert obj.joints["ball"].dof_indices == [1, 2, 3]
    assert obj.joints["ball"].state_size == 12


def test_joint_binding_and_state_do_not_use_stage_callbacks(articulation, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("A bound joint must only use the authored input and the physics view")

    monkeypatch.setattr(NewtonJoint, "load", unexpected)
    monkeypatch.setattr(NewtonJoint, "_post_load", unexpected)
    monkeypatch.setattr(NewtonJoint, "prim", property(unexpected))
    articulation.update_joints()
    joint = articulation.joints["hinge"]
    assert joint.loaded and joint.initialized and joint.is_revolute
    assert joint.dump_state(serialized=True).tolist() == [0.25, -0.5, 0.75, 0.125]


def test_keep_still_resets_velocity_once_and_preserves_passive_targets(mixed_joints, usd_sim, monkeypatch):
    obj = mixed_joints
    view = obj._articulation_view
    UsdPhysics.DriveAPI.Apply(usd_sim.stage.GetPrimAtPath(obj.prim_path + "/hinge"), "angular")
    monkeypatch.setattr(NewtonEntity, "is_driven", property(lambda self: True))
    obj.update_joints()
    obj._initialized = True
    monkeypatch.setattr(obj, "set_linear_velocity", lambda velocity: None)
    monkeypatch.setattr(obj, "set_angular_velocity", lambda velocity: None)
    monkeypatch.setattr(obj, "wake", lambda: None)

    writes = []
    view.set_joint_velocities = lambda velocities, joint_indices: writes.append(
        ("vel", joint_indices, velocities.tolist())
    )
    view.set_joint_velocity_targets = lambda velocities, joint_indices: writes.append(
        ("target", joint_indices, velocities.tolist())
    )
    view.set_joint_efforts = lambda efforts, joint_indices: writes.append(("effort", joint_indices, efforts.tolist()))
    obj.keep_still()
    assert writes == [
        ("vel", [0, 1, 2, 3], [0.0] * 4),
        ("target", [0], [0.0]),
        ("effort", [0, 1, 2, 3], [0.0] * 4),
    ]

    writes.clear()
    view.joint_names[-1] = "replacement"
    with pytest.raises(RuntimeError, match="stale"):
        obj.keep_still()
    assert not writes


def test_passive_joint_binding_does_not_read_drive_gains(articulation):
    with patch.object(articulation._articulation_view, "get_gains", side_effect=AssertionError("Passive joint")):
        articulation.update_joints()
    assert articulation.joints["hinge"].control_type == ControlType.NONE


@pytest.mark.parametrize(
    "kp,kd,expected",
    [(0.0, 0.0, ControlType.EFFORT), (0.0, 2.0, ControlType.VELOCITY), (3.0, 2.0, ControlType.POSITION)],
)
def test_driven_joint_binding_uses_drive_gains(articulation, usd_sim, monkeypatch, kp, kd, expected):
    prim = usd_sim.stage.GetPrimAtPath(articulation.prim_path + "/hinge")
    UsdPhysics.DriveAPI.Apply(prim, "angular")
    monkeypatch.setattr(NewtonEntity, "is_driven", property(lambda self: True))
    gains = th.tensor([[kp]]), th.tensor([[kd]])
    with patch.object(articulation._articulation_view, "get_gains", return_value=gains) as read:
        articulation.update_joints()
    read.assert_called_once_with(joint_indices=[0])
    assert articulation.joints["hinge"].control_type == expected


def test_joint_refresh_updates_cached_limits(articulation):
    obj = articulation
    view = obj._articulation_view
    limits = th.tensor([[-0.5, 0.75]])
    view.get_joint_limits = lambda joint_indices: limits
    assert obj.joint_lower_limits.tolist() == [-0.5]
    assert obj.joint_upper_limits.tolist() == [0.75]
    limits = th.tensor([[-1.5, 1.75]])
    obj.update_joints()
    assert obj.joint_lower_limits.tolist() == [-1.5]
    assert obj.joint_upper_limits.tolist() == [1.75]


def test_joint_refresh_releases_previous_binding(articulation):
    obj = articulation
    old = obj.joints["hinge"]
    assert old.articulated
    values = old.dump_state(serialized=True)
    assert old.state_size == len(values)
    assert values.tolist() == [0.25, -0.5, 0.75, 0.125]
    obj.update_joints()
    assert not old.is_valid() and not old.articulated
    with pytest.raises(ValueError):
        old.remove()
    assert obj.joints["hinge"].is_valid() and obj.joints["hinge"].articulated


def replace_stage(usd_sim):
    stage = Usd.Stage.CreateInMemory()
    assert stage
    stage.GetRootLayer().TransferContent(usd_sim.stage.GetRootLayer())
    usd_sim.stage = stage


@pytest.mark.parametrize("target", ["object", "joint"])
def test_old_articulation_cannot_drive_replacement(articulation, usd_sim, target):
    obj = articulation
    # After initialization the joint count comes from the model, without a USD lookup.
    obj._initialized = True
    joint = obj.joints["hinge"]
    writes = []
    obj._articulation_view.set_joint_efforts = lambda efforts, joint_indices: writes.append(efforts.item())
    drive = obj.set_joint_efforts if target == "object" else joint.set_effort
    drive(th.tensor([1.0]))
    original = usd_sim.stage
    replace_stage(usd_sim)
    assert not obj.is_valid() and not joint.is_valid()
    with pytest.raises(ValueError, match="Detached Newton entity"):
        drive(th.tensor([2.0]))
    with pytest.raises(ValueError, match="Detached Newton entity"):
        obj.update_joints()
    with pytest.raises(ValueError, match="Detached Newton entity"):
        obj.update_links()
    usd_sim.stage = original
    assert obj.joints["hinge"] is joint and joint.is_valid()
    drive(th.tensor([3.0]))
    assert writes == [1.0, 3.0]


@pytest.mark.parametrize("retire", ["remove", "refresh", "replace"])
def test_old_link_cannot_write_to_reused_body_row(usd_link, usd_sim, monkeypatch, retire):
    obj = load_entity(monkeypatch, usd_link.scene, kinematic=False)
    old = obj.root_link
    velocity = wp.zeros(1, dtype=wp.spatial_vectorf, device="cpu")
    backend = SimpleNamespace(
        _entities=NewtonEntityIndex({old.prim_path: 0}, {}, [], [], [], [0], [0], [], 4),
        _state_0=SimpleNamespace(body_qd=velocity),
    )
    view = NewtonRigidBodyHandle(backend, old.prim_path)
    view.initialize(None)
    old._rigid_prim_view = view
    old.set_linear_velocity(th.tensor([1.0, 2.0, 3.0]))
    assert old.get_linear_velocity().tolist() == [1, 2, 3]
    if retire == "refresh":
        obj.update_links()
    elif retire == "replace":
        replace_stage(usd_sim)
    else:
        old.remove()
    before = tensor_signature(wp.to_torch(velocity))
    with pytest.raises(ValueError):
        old.set_linear_velocity(th.zeros(3))
    assert tensor_signature(wp.to_torch(velocity)) == before


def test_refresh_requires_a_bound_root():
    obj = NewtonEntity(relative_prim_path="/Object", name="box")
    with pytest.raises(ValueError, match="without a bound root"):
        obj.update_links()
    assert obj.links is None
