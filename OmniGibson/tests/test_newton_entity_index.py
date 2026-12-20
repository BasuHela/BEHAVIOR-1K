"""Structural indices are local to one finalized model and never cache live state."""

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch as th
import warp as wp

from og_newton_runtime.entities import NewtonEntityIndex
from omnigibson.physics_backends.newton_backend import (
    NewtonArticulationHandle,
    NewtonRigidBodyHandle,
    _NewtonRigidBodyBatchView,
)


def topology(bodies=None):
    # Free root, distal joint listed before proximal, extra world joint on an unrelated object.
    return NewtonEntityIndex(
        bodies=bodies or {"/a/root": 0, "/a/link": 1, "/a/nested/tip": 2, "/ab/root": 3},
        joints={"/a/distal": 1, "/a/proximal": 2, "/ab/other": 3},
        parent=np.array([-1, 1, 0, -1]),
        child=np.array([0, 2, 1, 3]),
        types=np.array([4, 1, 1, 1]),
        q_start=np.array([0, 7, 8, 9, 10]),
        qd_start=np.array([0, 6, 7, 8, 9]),
        shape_body=np.array([-1, 2, 2, 0]),
        free_type=4,
    )


def backend():
    index = topology()
    # No joint arrays are provided on this model. Index consumers must not transfer them.
    return SimpleNamespace(
        _entities=index,
        _model=SimpleNamespace(joint_count=4, joint_dof_count=9),
        _model_generation=1,
        _path_body_map=index.bodies,
        _macro_particles_dirty=False,
        sim=SimpleNamespace(device="cpu"),
    )


def test_root_and_prefix():
    x = topology()
    assert x.root_offsets(0) == (0, 0)
    assert x.root_offsets(1) == (None, None)
    assert x.articulation_joints("/a/root") == [2, 1]
    assert x.articulation_joints("/ab/root") == [3]
    assert x.batch_offsets([2, 0, 1, 0]) == ({0: 0}, {0: 0})
    assert x.shape_body.tolist() == [-1, 2, 2, 0]
    with pytest.raises(KeyError):
        x.articulation_joints("/missing")


def test_free_joint_duplicates():
    x = NewtonEntityIndex({}, {}, [-1, -1], [4, 4], [3, 3], [0, 7], [0, 6], [], 3)
    assert x.root_offsets(4) == (0, 0)
    assert x.batch_offsets([4, 4]) == ({4: 7}, {4: 6})


def test_empty():
    x = NewtonEntityIndex({}, {}, [], [], [], [], [], [], 4)
    assert x.root_offsets(0) == (None, None)
    assert x.batch_offsets([]) == ({}, {})


def test_closed_joint_chain():
    x = NewtonEntityIndex(
        {"/a/base": 0, "/a/other": 1}, {"/a/j0": 0, "/a/j1": 1}, [1, 0], [0, 1], [2, 2], [0, 1], [0, 1], [], 4
    )
    assert x.articulation_joints("/a/base") == [0, 1]


@pytest.mark.parametrize("root,indices,starts,ids", [("/a/root", [2, 1], [0, 1], [8, 7]), ("/ab/root", [3], [0], [9])])
def test_articulation(root, indices, starts, ids):
    b = backend()
    h = NewtonArticulationHandle(b, root)
    h.initialize(None)
    assert h._global_joint_idx == indices
    assert h.joint_dof_offsets == starts
    assert h._global_q_idx is not None and h._global_qd_idx is not None
    assert h._global_q_idx.tolist() == ids
    assert h._global_qd_idx.tolist() == [i - 1 for i in ids]
    assert h.prim_path == ("/a/root" if root == "/a/root" else "/ab")
    b._entities = None
    h.initialize(None)
    assert not h.is_physics_handle_valid()


def test_replaced_model():
    b = backend()
    h = NewtonRigidBodyHandle(b, "/a/root")
    h.initialize(None)
    assert h.is_physics_handle_valid() and h._root_free_joint_q_start == 0
    v = _NewtonRigidBodyBatchView(b, [0], ["/a/root"], "/a/root")
    assert v._root_free_joint_q_start == {0: 0}
    b._entities = topology({"/a/root": 1, "/a/link": 0})
    assert not h.is_physics_handle_valid()
    with pytest.raises(RuntimeError, match="stale Newton body"):
        h.get_world_poses()
    b._path_body_map = b._entities.bodies
    b._model_generation += 1
    h.initialize(None)
    assert h._body_idx == 1 and h._root_free_joint_q_start is None
    assert v.prim_paths == ["/a/root"] and v._body_indices.tolist() == [1]
    assert v._root_free_joint_q_start == v._root_free_joint_qd_start == {}
    b._entities = topology({"/c/other": 1})
    b._path_body_map = b._entities.bodies
    b._model_generation += 1
    h.initialize(None)
    assert v.count == 0 and not h.is_physics_handle_valid()


def test_index_owns_paths_and_keeps_aliases_and_nested_joints():
    bodies = {"/a/root": 0, "/a/nested/link": 1, "/a/nested/alias": 1, "/a/tip": 2, "/ab/root": 3}
    x = topology(bodies)
    bodies.clear()
    assert x.body_paths[1] == "/a/nested/alias"
    assert x.joints["/a/distal"] == 1
    assert x.articulation_joints("/a/nested/link") == [2]
    assert x.articulation_joints("/a/root") == [2, 1]
    assert x.articulation_joints("/ab/root") == [3]
    with pytest.raises(KeyError):
        x.articulation_joints("/a/missing")
    x.articulation_joints("/a/root").clear()
    assert x.articulation_joints("/a/root") == [2, 1]
    for paths in (x.bodies, x.body_paths, x.joints, x.joint_paths):
        assert isinstance(paths, MappingProxyType)


def test_indexed_descendants_match_the_ordered_prefix_scan():
    paths = {"/ab/root": 3, "/a/n/tip": 2, "/a/root": 0, "/a/n/link": 1, "/a/n/alias": 1, "/a/root/part": 5}
    x = topology(paths)
    for root in ("/a", "/ab", "/a/root", "/a/n", "/a/n/link", "/missing"):
        scope = root.rsplit("/", 1)[0] if root in paths else root
        expected = sorted(
            ((path, idx) for path, idx in paths.items() if path == root or path.startswith(scope + "/")),
            key=lambda pair: pair[1],
        )
        assert x.entity_links(root) == tuple(expected)
    assert x.links_below("/a/root/") == (("/a/root/part", 5),)
    assert x.links_below("/") == tuple(sorted(paths.items(), key=lambda pair: pair[1]))


def test_world_joint_uses_last_matching_world_attachment():
    x = NewtonEntityIndex({}, {}, [-1, -1, -1, 2], [5] * 4, [1, 4, 1, 1], [0] * 4, [0] * 4, [], 4)
    assert x.world_joint(5, 1) == 2
    assert x.world_joint(5, 4) == 1
    assert x.world_joint(2, 1) is None
    assert x.world_joint(5, 0) is None


def test_subtree_move_uses_current_state_and_host_topology(monkeypatch):
    import newton

    from omnigibson.physics_backends.newton_backend import NewtonBackend

    free, fixed = int(newton.JointType.FREE), int(newton.JointType.FIXED)
    b = NewtonBackend()
    b._entities = NewtonEntityIndex(
        {"/a/root": 0, "/a/nested/base": 1, "/ab/root": 2, "/a/tip": 3},
        {},
        [-1, -1, -1, 0],
        [0, 1, 2, 3],
        [free, fixed, fixed, fixed],
        [0, 7, 7, 7],
        [0, 6, 6, 6],
        [],
        free,
    )
    ident = [0, 0, 0, 0, 0, 0, 1]
    model = SimpleNamespace(joint_count=4, joint_X_p=wp.array([ident] * 4, dtype=wp.transform, device="cpu"))
    monkeypatch.setattr(b, "_model", model)
    monkeypatch.setattr(b, "is_stopped", lambda: False)
    monkeypatch.setattr(b, "_sync_fk", lambda: None)
    notices = []
    monkeypatch.setattr(b, "_solver", SimpleNamespace(notify_model_changed=notices.append))
    for start in (3, 9):
        state = SimpleNamespace(
            joint_q=wp.array([start, *ident[1:]], dtype=wp.float32, device="cpu"),
            joint_qd=wp.array(list(range(6)), dtype=wp.float32, device="cpu"),
        )
        monkeypatch.setattr(b, "_state_0", state)
        b.on_subtree_moved("/a", [1, 0, 0], [0, 0, 0, 1])
        assert state.joint_q.numpy().tolist() == [start + 1, *ident[1:]]
        assert state.joint_qd.numpy().tolist() == list(range(6))
    assert model.joint_X_p.numpy().tolist() == [ident, [2, *ident[1:]], ident, ident]
    assert notices == [newton.ModelFlags.JOINT_PROPERTIES] * 2


def test_index_detaches_from_mutable_arrays_including_world_shapes():
    arrays = [np.array(rows, dtype=np.int32) for rows in ([-1], [0], [4], [0, 7], [0, 6], [-1, 0, 0, -1])]
    x = NewtonEntityIndex({"/a/root": 0}, {}, *arrays, free_type=4)
    for name, original in zip(("parent", "child", "types", "q_start", "qd_start", "shape_body"), arrays, strict=True):
        saved = original.tobytes()
        original.fill(123)
        assert getattr(x, name).tobytes() == saved
        with pytest.raises(ValueError):
            getattr(x, name)[0] = 0


def test_batch_retries_after_an_interrupted_generation_change(monkeypatch):
    b = backend()
    view = _NewtonRigidBodyBatchView(b, [0], ["/a/root"], "/a/root")
    b._entities = topology({"/a/root": 1, "/b/link": 0})
    b._path_body_map = b._entities.bodies
    b._model_generation += 1

    def unavailable(_):
        raise RuntimeError("failed to bind")

    with monkeypatch.context() as m:
        m.setattr(b._entities, "batch_offsets", unavailable)
        with pytest.raises(RuntimeError, match="failed to bind"):
            view.get_transforms()
    assert view._body_indices.tolist() == [0]
    assert view._root_free_joint_q_start == {0: 0}
    assert view.count == 1
    assert view._body_indices.tolist() == [1]
    assert view._root_free_joint_q_start == view._root_free_joint_qd_start == {}


def test_displaced_handles_and_controller_cannot_write_reused_indices():
    from omnigibson.physics_backends.newton_backend import _NewtonBatchArticulationView

    b = backend()
    rigid = NewtonRigidBodyHandle(b, "/a/root")
    articulation = NewtonArticulationHandle(b, "/a/root")
    rigid.initialize(None)
    articulation.initialize(None)
    batch = _NewtonBatchArticulationView(b, [articulation])

    # New handles took the same paths. Only those are initialized by the new build.
    b._entities = topology()
    b._path_body_map = b._entities.bodies
    b._model_generation += 1
    b._state_0 = SimpleNamespace(body_qd=wp.zeros(4, dtype=wp.spatial_vectorf, device="cpu"))
    b._control = SimpleNamespace(
        joint_target_q=wp.zeros(10, dtype=wp.float32, device="cpu"),
        joint_target_qd=wp.zeros(9, dtype=wp.float32, device="cpu"),
        joint_f=wp.zeros(9, dtype=wp.float32, device="cpu"),
    )
    b._model.body_com = wp.zeros(4, dtype=wp.vec3, device="cpu")
    assert not rigid.is_physics_handle_valid()
    assert not articulation.is_physics_handle_valid()
    with pytest.raises(RuntimeError, match="stale"):
        rigid.set_linear_velocities(th.ones(3))
    with pytest.raises(RuntimeError, match="stale"):
        rigid.set_coms(th.ones(3))
    with pytest.raises(RuntimeError, match="articulation"):
        articulation.set_joint_position_targets(th.ones(2))
    for write in (
        batch.set_dof_position_targets_fast,
        batch.set_dof_velocity_targets_fast,
        batch.set_dof_actuation_forces_fast,
    ):
        with pytest.raises(RuntimeError, match="articulation"):
            write(th.ones((1, 2)), [0])
    assert not b._state_0.body_qd.numpy().any()
    assert not b._model.body_com.numpy().any()
    assert all(not a.numpy().any() for a in vars(b._control).values())


def test_missing_body_after_rebuild_cannot_access_reused_usd_path(monkeypatch):
    from omnigibson.utils import usd_utils

    b = backend()
    path = "/a/root"
    old = NewtonRigidBodyHandle(b, path)
    old.initialize(None)
    assert old.is_physics_handle_valid()

    # Removal triggers a build without the path before a new object takes its place.
    b._entities = topology({"/other": 0})
    old.initialize(None)
    assert not old.is_physics_handle_valid()
    b._entities = topology()

    def pose(requested):
        assert requested == path
        return th.tensor([1.0, 2.0, 3.0]), th.tensor([0.0, 0.0, 0.0, 1.0])

    monkeypatch.setattr(usd_utils, "get_world_pose", pose)
    replacement = NewtonRigidBodyHandle(b, path)
    # A new object can read its authored pose before the first binding.
    assert th.equal(replacement.get_world_poses()[0][0], pose(path)[0])
    replacement.initialize(None)
    assert replacement.is_physics_handle_valid()
    for access in (old.get_world_poses, old.get_masses, lambda: old.set_masses([3.0]), old.enable_gravities):
        with pytest.raises(RuntimeError, match="stale Newton body"):
            access()
