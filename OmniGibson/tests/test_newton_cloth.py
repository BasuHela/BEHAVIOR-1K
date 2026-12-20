"""Compare cloth import, live Newton buffers, and archives against the original editable cloth."""

from types import SimpleNamespace

import pytest
import torch as th
import warp as wp
from pxr import UsdPhysics
from usd_test_utils import tensor_signature

from omnigibson.objects.newton_entity import NewtonEntity
from omnigibson.physics_backends.newton_backend import NewtonBackend
from omnigibson.usd.handles import ClothPrim
from omnigibson.usd.entity import import_entity
from omnigibson.usd.legacy_base import BasePrim


@pytest.mark.parametrize("prepared", [True, False])
def test_cloth_import_and_live_state(usd_link, usd_sim, monkeypatch, prepared):
    sim, scene = usd_sim, usd_link.scene
    stage = sim.stage
    old_backend = sim.physics_backend
    sim.get_sim_step_dt = lambda: 1 / 30
    scene.get_system = lambda name: SimpleNamespace(clothify_mesh_prim=lambda mesh_prim: None)
    layer = stage.GetRootLayer()
    initial = layer.ExportToString()
    path = usd_link.prim_path + "/Visual"
    wp.init()

    def capture(cls, archive=None):
        backend = NewtonBackend(sim)
        context = SimpleNamespace(is_stopped=lambda: False, get_physics_dt=lambda: 1 / 120)
        monkeypatch.setattr(backend, "_sim_context", context)
        backend.get_world_transform_with_scale = old_backend.get_world_transform_with_scale
        backend.get_local_transform_with_scale = old_backend.get_local_transform_with_scale
        sim.physics_backend = backend
        link = cls(
            relative_prim_path="/Object/Link/Visual",
            name="cloth",
            load_config={
                "mass": 0.125,
                "remesh": False,
                "xform_props_pre_loaded": prepared,
            },
        )
        if cls is ClothPrim:
            link.load(scene)
        else:
            assert not isinstance(link, BasePrim)
            import_entity(link, scene, child=stage.GetPrimAtPath(path))
            assert link._authoring is None
            assert not any(isinstance(x, UsdPhysics.MassAPI) for x in vars(link).values())
        assert link.loaded and link.prim_path == path and link.mass == 0.125
        before = layer.ExportToString()
        values = [link.faces, link.keyface_idx, link.keypoint_idx, link.centroid_particle_position, link.original_scale]
        positions = link.compute_particle_positions()
        assert positions.shape == (4, 3)
        # A nonzero slice detects writes into the adjacent object's particles.
        q = th.cat([th.full((1, 3), -1.0), positions, th.full((1, 3), 2.0)])
        qd = th.zeros_like(q)
        backend._path_cloth_particle_map = {path: (1, 5)}
        backend._state_0 = SimpleNamespace(
            particle_q=wp.from_torch(q, dtype=wp.vec3), particle_qd=wp.from_torch(qd, dtype=wp.vec3)
        )
        link.initialize()
        assert link.initialized and link.state_size == 9 + 6 * link.n_particles
        link.particle_velocities = th.arange(12, dtype=th.float32).reshape(-1, 3) / 32
        saved = link.dump_state(serialized=True).clone()
        link.set_particle_positions(positions[[1, 3]] + 0.25, idxs=[1, 3])
        link.set_position_orientation(position=th.tensor([4.0, -1.0, 0.5]))
        link.mass = 0.25
        values += [link.points, link.compute_particle_positions(), link.dump_state(serialized=True)]
        link.load_state((saved if archive is None else archive).clone(), serialized=True)
        backend._hold_cloth_particles(release=True)
        assert th.equal(link.dump_state(serialized=True), saved)
        assert link.mass == 0.25
        assert q[0].tolist() == [-1.0] * 3 and q[-1].tolist() == [2.0] * 3
        values += [link.points, link.particle_velocities, saved, q.clone(), qd.clone()]
        link.reset()
        values += [link.points, link.compute_particle_positions(), link.particle_velocities]
        after = layer.ExportToString()
        link.remove()
        assert not stage.GetPrimAtPath(path)
        if cls is NewtonEntity._cloth_link_type:
            # The old physics buffers are still live until the next rebuild. Even a
            # replacement at the same path must not be reachable through this link.
            stage.DefinePrim(path, "Mesh")
            prior = tensor_signature(q), tensor_signature(qd)
            with pytest.raises(ValueError, match="Detached Newton entity"):
                link.set_particle_positions(positions + 1)
            with pytest.raises(ValueError, match="Detached Newton entity"):
                link.particle_velocities = th.ones_like(positions)
            with pytest.raises(ValueError, match="Detached Newton entity"):
                link.compute_particle_positions()
            with pytest.raises(ValueError, match="Detached Newton entity"):
                _ = link.particle_velocities
            with pytest.raises(ValueError, match="Detached Newton entity"):
                link.bend_stiffness = 12.0
            assert (tensor_signature(q), tensor_signature(qd)) == prior
        return (before, after, tuple(map(tensor_signature, values))), saved

    expected, old_archive = capture(ClothPrim)
    assert layer.ImportFromString(initial)
    actual, _ = capture(NewtonEntity._cloth_link_type, old_archive)
    assert actual == expected
