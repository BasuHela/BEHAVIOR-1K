"""Check the runtime array layouts independently of any scene."""

from types import SimpleNamespace

import numpy as np
import torch as th
import warp as wp

from og_newton_runtime.entities import NewtonEntityIndex
from omnigibson.physics_backends import newton_backend as backend


def arrays(offset):
    def typed(values, dtype=None):
        return wp.array(
            np.asarray(values, np.float32) + offset, dtype=wp.float32 if dtype is None else dtype, device="cpu"
        )

    return SimpleNamespace(
        body_q=typed(np.arange(28).reshape(4, 7), wp.transform),
        body_qd=typed(np.arange(24).reshape(4, 6), wp.spatial_vectorf),
        joint_q=typed(np.arange(12)),
        joint_qd=typed(np.arange(9)),
        joint_target_q=typed(np.arange(12) * 2),
        joint_target_qd=typed(np.arange(9) * 2),
        joint_f=typed(np.zeros(9)),
    )


def test_layout_and_buffer_rebinding():
    ids = {"/a/base": 2, "/a/arm": 3, "/b/base": 0, "/b/arm": 1}
    sim = SimpleNamespace(device="cpu")

    def topology(bodies):
        return NewtonEntityIndex(bodies, {}, [], [], [], [], [], [], 4)

    b = SimpleNamespace(sim=sim, _model_generation=1, _entities=topology(ids))
    handles = [
        SimpleNamespace(
            is_physics_handle_valid=lambda: True,
            prim_path="/a",
            _global_q_idx=th.tensor([7, 9]),
            _global_qd_idx=th.tensor([6, 8]),
        ),
        SimpleNamespace(
            is_physics_handle_valid=lambda: True,
            prim_path="/b",
            _global_q_idx=th.tensor([0, 2]),
            _global_qd_idx=th.tensor([0, 2]),
        ),
    ]
    view = backend._NewtonBatchArticulationView(b, handles)
    for n in [0, 11]:
        b._state_0, b._control = arrays(n), arrays(n + 3)
        whole = wp.to_torch(b._state_0.body_q)
        read = view.get_link_transforms()
        assert th.equal(read, whole[th.tensor([[2, 3], [0, 1]])])
        assert th.equal(read[:, 0], view.get_root_transforms())
        assert th.equal(view.get_link_velocities()[:, 0], view.get_root_velocities())
        read.zero_()
        assert th.equal(whole[2], th.arange(14, 21) + n)
        assert th.equal(view.get_dof_positions(), th.tensor([[7, 9], [0, 2]]) + n)
        assert th.equal(view.get_dof_velocities(), th.tensor([[6, 8], [0, 2]]) + n)
        assert th.equal(view.get_dof_position_targets(), th.tensor([[14, 18], [0, 4]]) + n + 3)
        assert th.equal(view.get_dof_velocity_targets(), th.tensor([[12, 16], [0, 4]]) + n + 3)
        commands = th.tensor([[2.5, 3.5], [-1, -2]], dtype=th.float64)
        for write, buffer, columns in (
            (view.set_dof_position_targets_fast, b._control.joint_target_q, [7, 9]),
            (view.set_dof_velocity_targets_fast, b._control.joint_target_qd, [6, 8]),
            (view.set_dof_actuation_forces_fast, b._control.joint_f, [6, 8]),
        ):
            expected = wp.to_torch(buffer).clone()
            expected[columns] = commands[0].float()
            write(commands, th.tensor([0]))
            assert th.equal(wp.to_torch(buffer), expected)

    b._entities = topology({k: (v + 2) % 4 for k, v in ids.items()})
    b._model_generation += 1
    handles[0]._global_q_idx = th.tensor([4, 8])
    assert th.equal(view.get_root_transforms(), whole[[0, 2]])
    assert th.equal(view.get_dof_positions()[0], th.tensor([4, 8]) + n)
    view.set_dof_position_targets_fast(-commands, [0])
    assert th.equal(view.get_dof_position_targets()[0], -commands[0].float())


def test_heterogeneous_dofs_preserve_padding():
    index = NewtonEntityIndex({"/a/base": 0, "/b/base": 1, "/b/arm": 2}, {}, [], [], [], [0], [0], [], 4)
    b = SimpleNamespace(sim=SimpleNamespace(device="cpu"), _model_generation=1, _entities=index, _state_0=arrays(0))

    def handle(path, n):
        return SimpleNamespace(
            prim_path=path,
            is_physics_handle_valid=lambda: True,
            _global_q_idx=th.arange(n),
            _global_qd_idx=th.arange(n),
            get_joint_positions=lambda: th.arange(1, n + 1).reshape(1, -1),
        )

    view = backend._NewtonBatchArticulationView(b, [handle("/a", 1), handle("/b", 2)])
    assert view.get_dof_positions().tolist() == [[1, 0], [1, 2]]
    assert th.equal(view.get_root_transforms(), wp.to_torch(b._state_0.body_q)[[0, 1]])
