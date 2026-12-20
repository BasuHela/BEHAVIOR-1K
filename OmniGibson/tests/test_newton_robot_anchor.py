"""The world anchor belongs to the current robot subtree, including after edits."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch as th
from pxr import Gf, Usd, UsdPhysics

import omnigibson as og
from omnigibson.controllers import ControllerView, controller_view
from omnigibson.objects.usd_object import USDObject
from omnigibson.robots.definition_schema import HolonomicBaseDefinition, ManipulationDefinition, RobotDefinition
from omnigibson.robots.robot import Robot
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.entity import EntityEdits, import_entity
from omnigibson.utils.backend_utils import _ComputeTorchBackend


def test_holonomic_anchor_replacement(monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    assert stage
    root = stage.DefinePrim("/World/scene_0/controllable__r1__robot", "Xform")
    path = "/World/scene_0/controllable__r1__robot/rootJoint"
    original = UsdPhysics.FixedJoint.Define(stage, path)
    assert original
    sim = SimpleNamespace(stage=stage, device="cpu", editing_usd=nullcontext, is_playing=lambda: False)
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr(USDObject, "_post_load", lambda self: None)
    monkeypatch.setattr(USDObject, "set_position_orientation", lambda *args, **kwargs: None)
    monkeypatch.setattr(Robot, "prim", property(lambda self: root))
    monkeypatch.setattr(Robot, "prim_path", property(lambda self: "/World/scene_0/controllable__r1__robot"))
    monkeypatch.setattr(Robot, "base_footprint_link_name", "base")
    monkeypatch.setattr(Robot, "articulation_root_path", "/World/scene_0/controllable__r1__robot")
    monkeypatch.setattr(Robot, "is_manipulation", False)
    robot = object.__new__(Robot)
    robot._definition = RobotDefinition(
        raw_controller_order=[], default_controllers={}, holonomic_base=HolonomicBaseDefinition()
    )
    robot._links = {}
    robot.get_fixed_link_names_in_subtree = lambda subtree_root_link_name=None: set()
    robot._load_sensors = lambda: None
    pose = th.tensor([3.0, 1.0, -2.0]), th.tensor([0.0, 0.0, 0.0, 1.0])
    monkeypatch.setattr(robot, "get_position_orientation", lambda: pose)
    robot._post_load()
    assert original.GetLocalPos0Attr().Get() == Gf.Vec3f(3, 1, -2)
    assert original.GetLocalRot0Attr().Get() == Gf.Quatf(1)
    assert not any(isinstance(value, Usd.Prim) for value in vars(robot).values())

    stage.RemovePrim(path)
    replacement = UsdPhysics.FixedJoint.Define(stage, path)
    assert replacement
    robot.set_position_orientation([7, 8, 9], [0.5, -0.5, 0.5, -0.5])
    assert replacement.GetLocalPos0Attr().Get() == Gf.Vec3f(7, 8, 9)
    assert replacement.GetLocalRot0Attr().Get() == Gf.Quatf(-0.5, 0.5, -0.5, 0.5)


@pytest.fixture
def dual_arm_robot():
    robot = object.__new__(Robot)
    robot._definition = RobotDefinition(
        raw_controller_order=[],
        default_controllers={},
        manipulation=ManipulationDefinition(n_arms=2, arm_names=["left", "right"]),
    )
    robot._ag_obj_in_hand = dict.fromkeys(robot.arm_names)
    robot._ag_obj_constraints = dict.fromkeys(robot.arm_names)
    robot._ag_obj_constraint_params = dict.fromkeys(robot.arm_names)
    return robot


def test_physical_grasp_has_no_assisted_constraints(monkeypatch, dual_arm_robot):
    robot = dual_arm_robot
    robot._grasping_mode = "physical"
    monkeypatch.setattr(og, "sim", None)

    # The physical grasp benchmark checks both fields on every step, even without assisted joints.
    assert all(robot._ag_obj_constraints[arm] is None and robot._ag_obj_in_hand[arm] is None for arm in robot.arm_names)


def test_assisted_grasp_uses_saved_parameters_for_both_arms(monkeypatch, dual_arm_robot):
    stage = Usd.Stage.CreateInMemory()
    assert stage
    active = {}

    def attach(**spec):
        path = spec["prim_path"]
        assert path not in active
        active[path] = spec
        return path

    def detach(handle):
        del active[handle]

    sim = SimpleNamespace(
        stage=stage,
        device="cpu",
        physics_backend=SimpleNamespace(create_attachment_constraint=attach, remove_attachment_constraint=detach),
        get_physics_dt=lambda: 1 / 120,
    )
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr(USDObject, "_dump_state", lambda self: {})
    monkeypatch.setattr(USDObject, "_load_state", lambda self, state: None)
    robot = dual_arm_robot
    robot._grasping_mode = "assisted"
    robot._ag_release_counter = dict.fromkeys(robot.arm_names)
    robot._controllers = {}
    robot.eef_links = {}
    targets = {}
    robot._scene = SimpleNamespace(object_registry=lambda key, name: targets[name])
    for arm in robot.arm_names:
        hand, obj = f"/robot/hand_{arm}", f"/box_{arm}"
        stage.DefinePrim(hand, "Xform")
        stage.DefinePrim(obj, "Xform")
        robot.eef_links[arm] = SimpleNamespace(prim_path=hand, _stage_path=hand)
        targets[arm] = SimpleNamespace(name=arm, links={"base": SimpleNamespace(prim_path=obj)})
        robot._create_assisted_grasp_joint(
            arm,
            dict(
                target_obj=targets[arm],
                target_link_name="base",
                joint_type="FixedJoint",
                parent_frame_pos=th.tensor([1.0, 2.0, 3.0]),
                parent_frame_orn=th.tensor([1.0, 0.0, 0.0, 0.0]),
                child_frame_pos=th.zeros(3),
                child_frame_orn=th.tensor([0.0, 0.0, 0.0, 1.0]),
            ),
        )
    saved = robot._dump_state()
    left, right = robot.arm_names
    expected = {arm: f"/robot/hand_{arm}/ag_constraint" for arm in robot.arm_names}
    assert robot._ag_obj_constraints == expected
    assert set(active) == set(expected.values())
    assert not any(stage.GetPrimAtPath(path) for path in active)
    before = dict(active)
    robot.release_grasp_immediately(arm=left)
    assert robot._ag_obj_constraints == {left: None, right: expected[right]}
    assert list(active) == [expected[right]]
    robot._load_state(saved)
    assert robot._ag_obj_constraints == expected
    assert active[expected[right]] is before[expected[right]]
    for path in expected.values():
        for field, value in before[path].items():
            actual = active[path][field]
            if isinstance(value, th.Tensor):
                assert th.equal(actual, value)
            else:
                assert actual == value
        assert not stage.GetPrimAtPath(path)
    assert not any(
        isinstance(v, Usd.Prim) for entry in vars(robot).values() if isinstance(entry, dict) for v in entry.values()
    )


@pytest.mark.skipif(not NATIVE_ASSETS, reason="Native ownership of controller slots")
@pytest.mark.parametrize("replace_stage", [False, True])
def test_retired_robot_cannot_modify_reused_controller_slot(monkeypatch, replace_stage):
    sim = SimpleNamespace(
        stage=Usd.Stage.CreateInMemory(),
        editing_usd=nullcontext,
        device="cpu",
        render_backend=SimpleNamespace(
            is_prim_ancestral=lambda prim: False,
            delete_prim=lambda path, destructive: sim.stage.RemovePrim(path),
        ),
    )
    scene = SimpleNamespace(prim_path="/World/scene_0")
    monkeypatch.setattr(og, "sim", sim)
    monkeypatch.setattr(Robot, "_post_load", lambda self: None)
    monkeypatch.setattr(USDObject, "remove", EntityEdits.remove)
    groups = {}
    monkeypatch.setattr(ControllerView, "_controller_groups", groups)
    monkeypatch.setattr(controller_view, "cb", _ComputeTorchBackend)
    writes = []

    def register():
        # Simulate a recycled slot while exercising the real Robot and ControllerView dispatch.
        sim.stage.DefinePrim(scene.prim_path + "/robot", "Xform")
        robot = object.__new__(Robot)
        robot._name = "robot"
        robot._relative_prim_path = "/robot"
        robot._loaded = False
        robot._definition = RobotDefinition(raw_controller_order=[], default_controllers={})
        robot._action_type = "continuous"
        robot._last_action = None
        robot._sensors = {}
        robot._control_enabled = True
        robot._controllers = {"arm": ("group", 0)}
        import_entity(robot, scene)
        groups["group"] = SimpleNamespace(
            command_dim=1,
            update_goal=lambda index, command: writes.append(("goal", index)),
            set_control_enabled=lambda index, value: writes.append(("enabled", index)),
            unregister_member=lambda index: writes.append(("release", index)),
            has_no_active_members=lambda: True,
        )
        return robot

    old = register()
    if replace_stage:
        sim.stage = Usd.Stage.CreateInMemory()
    else:
        old.remove()
    current = register()
    writes.clear()
    assert not old.is_valid() and current.is_valid()
    with pytest.raises(ValueError):
        old.apply_action(th.ones(1))
    with pytest.raises(ValueError):
        old.control_enabled = False
    with pytest.raises(ValueError):
        old.reload_controllers()
    with pytest.raises(ValueError):
        old.remove()
    assert not writes and old.control_enabled and old._last_action is None
    current.apply_action(th.ones(1))
    current.control_enabled = False
    current.remove()
    assert writes == [("goal", 0), ("enabled", 0), ("release", 0)]
    assert not ControllerView._controller_groups
