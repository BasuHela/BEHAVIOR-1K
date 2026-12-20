"""Exercise public USD operations through native objects and saved handles."""

import math

import pytest
import torch as th
from pxr import UsdPhysics

from omnigibson.objects.newton_entity import NewtonJoint, SpatialEntity
from omnigibson.usd.handles import XFormPrim
from omnigibson.usd.legacy import JointPrim


@pytest.mark.parametrize("cls", [SpatialEntity, XFormPrim])
def test_stage_access_requires_a_bound_path(usd_sim, monkeypatch, cls):
    for path in ("", "/", "object", "/object/", "/object//part", "/object/2"):
        with pytest.raises(AssertionError):
            cls(relative_prim_path=path, name="invalid")

    frame = cls(relative_prim_path="/frame", name="frame")
    with pytest.raises(AssertionError, match="Scene"):
        _ = frame.scene
    with pytest.raises(RuntimeError, match="loaded"):
        frame.get_attribute("visibility")
    monkeypatch.setattr(frame, "_post_load", lambda: None)
    frame.load(None)
    assert frame.scene is None and frame.loaded
    assert frame.prim == usd_sim.stage.GetPrimAtPath("/World/frame")
    with pytest.raises(AssertionError, match="Already loaded"):
        frame.load(None)
    frame.set_property("visibility", "invisible")
    assert frame.get_property("visibility") == "invisible"
    assert not frame.visible
    monkeypatch.setattr(frame, "get_position_orientation", lambda: (None, th.tensor([0.0, 0.0, 1.0, 0.0])))
    assert abs(frame.get_xy_orientation().item()) == pytest.approx(math.pi)


@pytest.mark.parametrize("cls", [NewtonJoint, JointPrim])
def test_joint_retargeting_invalidates_both_cached_paths(usd_sim, cls):
    stage = usd_sim.stage
    for name in ("base", "arm"):
        stage.DefinePrim(f"/World/{name}", "Xform")
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/anchor")
    assert joint
    joint.CreateBody0Rel().SetTargets(["/World/base"])
    joint.CreateBody1Rel().SetTargets(["/World/arm"])
    binding = cls(relative_prim_path="/anchor", name="anchor")
    binding.load(None)
    assert binding.body0 == "/World/base"
    assert binding.body1 == "/World/arm"
    binding.body0 = "/World/arm"
    binding.body1 = "/World/base"
    assert binding.body0 == "/World/arm"
    assert binding.body1 == "/World/base"
