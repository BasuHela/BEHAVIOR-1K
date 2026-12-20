"""Exercise the USD import boundary and Newton bindings without a scene or GPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch as th
import warp as wp
from pxr import Usd, UsdPhysics

from og_newton_runtime.assets import read_topology
from og_newton_runtime.entities import NewtonEntityIndex
from omnigibson.objects.newton_entity import NewtonDynamicLink, NewtonEntity, NewtonJoint, NewtonKinematicLink
from omnigibson.physics_backends.newton_backend import NewtonRigidBodyHandle
from omnigibson.usd.entity import import_entity
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.utils.usd_utils import count_joints, find_joint_prims


def make_stage():
    stage = Usd.Stage.CreateInMemory()
    assert stage
    stage.DefinePrim("/asset", "Xform")
    for name in ("base", "arm", "tip"):
        stage.DefinePrim(f"/asset/{name}", "Xform")
    stage.DefinePrim("/asset/joints", "Scope")
    stage.DefinePrim("/asset/tip/meta_Attachment_1", "Scope")
    for cls, name, parent, child in (
        (UsdPhysics.RevoluteJoint, "joints/hinge", "base", "arm"),
        (UsdPhysics.FixedJoint, "arm/weld", "arm", "tip"),
        (UsdPhysics.FixedJoint, "root", None, "base"),
    ):
        joint = cls.Define(stage, f"/asset/{name}")
        assert joint
        if parent:
            joint.CreateBody0Rel().SetTargets([f"/asset/{parent}"])
        joint.CreateBody1Rel().SetTargets([f"/asset/{child}"])
    return stage


def test_topology_matches_both_traversals():
    stage = make_stage()
    root = stage.GetPrimAtPath("/asset")
    t = read_topology(root)
    assert t.links == ("base", "arm", "tip")
    assert t.root == "base"
    assert (t.movable, t.fixed, t.has_attachment) == count_joints(root) == (1, 2, True)
    assert [j.name for j in t.joints] == [p.GetName() for p in find_joint_prims(root)]
    assert t == read_topology(root, source=True)
    assert t.joints[0].parent is None
    stage.RemovePrim("/asset/root")
    assert read_topology(root).fixed == 1
    assert t.fixed == 2


def test_live_topology_rejects_invalid_edges():
    stage = make_stage()
    root = stage.GetPrimAtPath("/asset")
    joint = stage.GetPrimAtPath("/asset/joints/hinge")
    joint.GetRelationship("physics:body1").SetTargets([])
    with pytest.raises(ValueError, match="endpoints"):
        read_topology(root)
    stage.RemovePrim("/asset/joints/hinge")
    with pytest.raises(ValueError, match="single root"):
        read_topology(root)


def test_bindings_have_no_prim_base():
    for cls in (NewtonDynamicLink, NewtonKinematicLink, NewtonJoint, NewtonEntity):
        assert not issubclass(cls, BasePrim)


def test_native_pose_tracks_live_state(usd_sim, monkeypatch):
    link = NewtonDynamicLink(relative_prim_path="/asset/base", name="base")
    monkeypatch.setattr(link, "_post_load", lambda: None)
    import_entity(link, None, child=usd_sim.stage.DefinePrim("/World/asset/base", "Xform"))
    backend = SimpleNamespace(
        _entities=NewtonEntityIndex({link.prim_path: 0}, {}, [], [], [], [0], [0], [], 4),
        is_stopped=lambda: False,
    )
    handle = NewtonRigidBodyHandle(backend, link.prim_path)
    handle.initialize(None)
    link._rigid_prim_view = handle
    for sign in (1.0, -1.0):
        row = np.asarray([[-0.0, 7.0, sign, -0.0, 0.0, 0.0, sign]], dtype=np.float32)
        backend._state_0 = SimpleNamespace(body_q=wp.array(row.copy(), dtype=wp.transform, device="cpu"))
        xyz, quat = link._world_pose_xyzw(clone=True)
        assert th.cat((xyz, quat)).numpy().tobytes() == row.tobytes()
        xyz.fill_(5.0)
        quat.fill_(0)
        assert backend._state_0.body_q.numpy().tobytes() == row.tobytes()
    backend.is_stopped = lambda: True
    saved = (th.ones(3), th.ones(4))
    monkeypatch.setattr("omnigibson.utils.usd_utils.get_world_pose", lambda path: saved)
    actual = link._world_pose_xyzw(clone=True)
    assert all(th.equal(a, b) for a, b in zip(actual, saved))


@pytest.mark.parametrize("fixed_base", [False, True])
def test_refresh_updates_link_paths_and_topology_metadata(usd_link, usd_sim, monkeypatch, fixed_base):
    from omnigibson.objects.usd_object import USDObject

    obj = USDObject(name="Object", usd_path="in_memory.usd", abilities={}, kinematic_only=False, fixed_base=fixed_base)
    # Bind the authored stage directly. No asset preparation or physics view is needed.
    monkeypatch.setattr(obj, "_prepare_to_load", lambda: None)
    monkeypatch.setattr(obj, "_post_load", obj.update_links)
    monkeypatch.setattr(obj._dynamic_link_type, "_post_load", lambda self: None)
    obj.load(usd_link.scene)
    original = obj.link_prim_paths
    assert original == [usd_link.prim_path]
    assert obj.get_fixed_link_names_in_subtree() == {"Link"}
    assert obj.n_fixed_joints == 0 and not obj.has_attachment_points
    assert obj.articulation_root_path is None

    stage = usd_sim.stage
    child = obj.prim_path + "/Child"
    stage.DefinePrim(child, "Xform")
    stage.DefinePrim(child + "/meta_attachment", "Scope")
    path = obj.prim_path + "/weld"
    weld = UsdPhysics.FixedJoint.Define(stage, path)
    assert weld
    weld.CreateBody0Rel().SetTargets(original)
    weld.CreateBody1Rel().SetTargets([child])
    obj.update_links()
    assert obj.link_prim_paths == [*original, child]
    assert obj.n_fixed_joints == 1 and obj.has_attachment_points
    assert obj.articulation_root_path == (obj.prim_path if fixed_base else usd_link.prim_path)
    assert obj.get_fixed_link_names_in_subtree() == {"Link", "Child"}
    assert obj.links is not None
    assert obj.link_prim_paths == [link.prim_path for link in obj.links.values()]

    stage.RemovePrim(path)
    stage.RemovePrim(child)
    obj.update_links()
    assert obj.link_prim_paths == original
    assert obj.get_fixed_link_names_in_subtree() == {"Link"}
    assert obj.n_fixed_joints == 0 and not obj.has_attachment_points
    assert obj.articulation_root_path is None


def test_failed_joint_rebind_cannot_write_to_the_old_dof(usd_sim):
    from omnigibson.objects.usd_object import USDObject

    path = "/World/hinge"
    assert UsdPhysics.RevoluteJoint.Define(usd_sim.stage, path)
    paths = [path, "/World/other"]
    writes = []
    view = SimpleNamespace(
        has_dof_metadata=True,
        joint_count=3,
        dof_path=paths.__getitem__,
        dof_index_of_path=paths.index,
        joint_dof_offsets=[0, 0, 1],
        joint_dof_counts=[0, 1, 1],
        joint_names=["fixed", "hinge", "other"],
        set_joint_efforts=lambda efforts, joint_indices: writes.append((joint_indices, efforts.item())),
    )
    joint = USDObject._joint_type(relative_prim_path="/hinge", name="hinge", articulation_view=view)
    joint.load(None)
    joint.update_handles()
    assert joint.joint_name == "hinge" and joint.n_dof == 1
    joint.set_effort(1.0)

    # A view can be invalidated or rebuilt before the joint gets its refresh callback.
    view.has_dof_metadata = False
    with pytest.raises(RuntimeError, match="stale"):
        joint.set_effort(2.0)
    view.has_dof_metadata = True
    paths[:] = ["/World/other"]
    with pytest.raises(RuntimeError, match="stale"):
        joint.set_effort(2.0)

    # A failed lookup must invalidate the old offset even after the row is reused.
    with pytest.raises(ValueError):
        joint.update_handles()
    with pytest.raises(RuntimeError, match="DOF"):
        joint.set_effort(2.0)
    assert joint.joint_name is None and joint.n_dof is None
    with pytest.raises(RuntimeError, match="DOF"):
        joint.deserialize(th.zeros(4))

    paths.append(path)
    view.joint_names = ["fixed", "other", "hinge"]
    joint.update_handles()
    joint.set_effort(3.0)
    assert writes == [([0], 1.0), ([1], 3.0)]


def test_joint_io_uses_the_resolved_range_and_preserves_target_order(usd_sim):
    from omnigibson.controllers.controller_base import ControlType
    from omnigibson.objects.usd_object import USDObject

    assert UsdPhysics.SphericalJoint.Define(usd_sim.stage, "/World/ball")
    rows = th.arange(5, dtype=th.float32)[None, :]
    writes = []
    view = SimpleNamespace(
        has_dof_metadata=True,
        joint_count=4,
        dof_path=lambda offset: "/World/ball",
        dof_index_of_path=lambda path: 1,
        joint_dof_offsets=[0, 1, 1, 4],
        joint_dof_counts=[1, 0, 3, 1],
        joint_names=["first", "fixed", "ball", "last"],
        get_joint_positions=lambda joint_indices: rows[:, joint_indices],
        get_joint_velocities=lambda joint_indices: rows[:, joint_indices] + 5,
        get_measured_joint_efforts=lambda joint_indices: rows[:, joint_indices] + 10,
        get_applied_actions=lambda: SimpleNamespace(joint_positions=rows + 15, joint_velocities=rows + 20),
        set_joint_velocities=lambda velocities, joint_indices: writes.append(
            ("state", joint_indices, velocities.tolist())
        ),
        set_joint_velocity_targets=lambda velocities, joint_indices: writes.append(
            ("target", joint_indices, velocities.tolist())
        ),
    )
    joint = USDObject._joint_type(relative_prim_path="/ball", name="ball", articulation_view=view)
    joint.load(None)
    joint.update_handles()
    assert joint.dof_indices == [1, 2, 3]
    joint.dof_indices.clear()
    assert joint.get_state()[2].tolist() == [11, 12, 13]
    flat = joint.dump_state(serialized=True)
    assert flat.tolist() == [1, 2, 3, 6, 7, 8, 16, 17, 18, 21, 22, 23]
    state, size = joint.deserialize(th.cat([flat, th.tensor([-1.0])]))
    assert size == 12 and th.equal(joint.serialize(state), flat)

    joint._driven = True
    joint._control_type = ControlType.VELOCITY
    joint.set_vel(state["vel"])
    joint.set_vel(state["target_vel"], drive=True)
    assert writes == [
        ("state", [1, 2, 3], [6, 7, 8]),
        ("target", [1, 2, 3], [6, 7, 8]),
        ("target", [1, 2, 3], [21, 22, 23]),
    ]
