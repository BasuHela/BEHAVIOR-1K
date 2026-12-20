"""Authored transforms survive steady steps. State rows must never be cached."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Gf, Usd, UsdGeom
import warp as wp

from omnigibson.physics_backends import newton_backend
from omnigibson.utils.usd_utils import _live_matrix_from_pose


def test_live_mounts_are_invalidated_on_stage_edits(monkeypatch):
    monkeypatch.setattr(newton_backend, "NATIVE_ASSETS", True)
    sim = SimpleNamespace(device="cpu")
    backend = newton_backend.NewtonBackend(sim)
    context = backend.create_physics_context(1 / 120, 1 / 30, "cpu")
    sim.stage = context.stage
    root = UsdGeom.Xform.Define(sim.stage, "/World/Body")
    child = UsdGeom.Xform.Define(sim.stage, "/World/Body/Offset")
    fixed = UsdGeom.Xform.Define(sim.stage, "/World/Static")
    assert root and child and fixed
    root.AddTranslateOp().Set((2.0, 0.0, 0.0))
    root.AddScaleOp().Set((1.0, 0.5, 2.0))
    offset = child.AddTranslateOp()
    offset.Set((0.5, -0.25, 1.0))
    fixed.AddTranslateOp().Set((1.0, 3.0, 0.0))
    monkeypatch.setattr(backend, "_path_body_map", {"/World/Body": 0})
    context.play()
    time = Usd.TimeCode.Default()

    def verify(x):
        rows = np.array([[x, 0.5, 1.0, 0.0, 0.0, 0.6, 0.8]], np.float32)
        state = SimpleNamespace(body_q=wp.array(rows, dtype=wp.transform, device="cpu"))
        monkeypatch.setattr(backend, "_state_0", state)
        authored = root.ComputeLocalToWorldTransform(time)
        local = child.ComputeLocalToWorldTransform(time) * authored.GetInverse()
        q = wp.to_torch(state.body_q)[0]
        world = _live_matrix_from_pose(authored, (q[:3], q[3:]))
        for path, expected in (
            ("/World/Body", world),
            ("/World/Body/Offset", local * world),
            ("/World/Static", fixed.ComputeLocalToWorldTransform(time)),
        ):
            actual = backend.get_world_transform_with_scale(path)
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
            actual.SetTranslate(Gf.Vec3d(99.0))

    verify(1.0)
    with patch.object(backend, "_resolve_world_frame", side_effect=AssertionError("Repeated USD traversal")):
        verify(3.0)
    offset.Set((0.5, -0.25, 2.0))
    verify(4.0)
    context.stop()
    assert backend.get_world_transform_with_scale("/World/Body/Offset") == child.ComputeLocalToWorldTransform(time)
