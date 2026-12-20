"""Check scene views and exercise Kit constructors with the USD edit guard enabled."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.objects.primitive_object import PrimitiveObject
from omnigibson.sensors.scan_sensor import ScanSensor


requires_kit = pytest.mark.skipif(
    gm.PHYSICS_BACKEND != "physx" or gm.RENDER_BACKEND != "kit", reason="Requires a live PhysX and Kit session"
)


def test_physx_scene_view_considers_children_of_kinematic_roots():
    from omnigibson.entities.dynamic import DynamicBodyAPI
    from omnigibson.entities.kinematic import KinematicBodyAPI
    from omnigibson.physics_backends.physx_backend import PhysXBackend
    from omnigibson.utils.constants import PrimType

    obj = SimpleNamespace(prim_type=PrimType.RIGID, kinematic_only=True, links={"root": Mock(spec=KinematicBodyAPI)})
    backend = PhysXBackend(sim=SimpleNamespace(scenes=[SimpleNamespace(objects=[obj])]))
    create = Mock()
    backend._sim_context = SimpleNamespace(physics_sim_view=SimpleNamespace(create_rigid_body_view=create))
    assert backend.create_scene_rigid_body_view() is None
    create.assert_not_called()

    obj.links["child"] = Mock(spec=DynamicBodyAPI)
    assert backend.create_scene_rigid_body_view() is create.return_value
    create.assert_called_once_with(pattern="/World/scene_*/*/*")


@pytest.fixture
def sim(stopped_env):
    """Use the simulator created by stopped_env before env starts playback."""
    assert og.sim is not None
    return og.sim


@requires_kit
def test_cloth_wall_lifetime(env, sim):
    from pxr import Usd, UsdPhysics

    backend = sim.physics_backend
    half_extent = th.tensor([0.65, 0.7, 0.24], device=sim.device)
    centers = th.tensor([[1, 0, 1], [-1, 0, 1]], device=sim.device) * half_extent
    normals = th.tensor([[-1.0, 0, 0], [1.0, 0, 0]], device=sim.device)
    walls, offset = backend.create_cloth_crumple_walls(env.scene, centers, normals, half_extent)
    try:
        assert len(walls) == len(centers) and offset == 0.0
        for wall, center in zip(walls, centers):
            assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(wall.prim))
            th.testing.assert_close(wall.get_position_orientation()[0], center)
    finally:
        backend.remove_cloth_crumple_walls(env.scene, walls)
    sim.step()
    for wall in walls:
        prim = sim.stage.GetPrimAtPath(wall.prim_path)
        assert not prim or not prim.IsActive()


@requires_kit
def test_lidar_lifetime(env, sim):
    sensor = ScanSensor(relative_prim_path="/scanner", name="scanner", modalities="scan")
    sensor.load(env.scene)
    try:
        sensor.initialize()
        for _ in range(4):
            sim.step()
        scan = sensor.get_obs()[0]["scan"]
        assert scan.numel() == sensor.n_horizontal_rays * sensor.n_vertical_rays
        assert th.isfinite(scan).all()
    finally:
        sensor.remove()
    prim = sim.stage.GetPrimAtPath(sensor.prim_path)
    assert not prim or not prim.IsActive()


@requires_kit
def test_explicit_link_material(env, sim):
    from pxr import UsdShade

    sim.stop()
    obj = PrimitiveObject(
        name="material_cube",
        primitive_type="Cube",
        fixed_base=True,
        link_physics_materials={"base_link": {"static_friction": 0.75, "dynamic_friction": 0.5, "restitution": 0.25}},
    )
    env.scene.add_object(obj)
    sim.play()
    sim.step()
    material = obj._link_physics_materials["base_link"]
    assert material.get_static_friction() == 0.75
    assert material.get_dynamic_friction() == 0.5
    assert material.get_restitution() == 0.25
    assert obj.root_link.collision_meshes
    for mesh in obj.root_link.collision_meshes.values():
        assert mesh.get_applied_physics_material() is material
        binding = UsdShade.MaterialBindingAPI(mesh.prim).GetDirectBinding(materialPurpose="physics")
        assert binding is not None
        assert str(binding.GetMaterialPath()) == material.prim_path


@requires_kit
def test_kinematic_only_scene_updates_device_poses(env, sim):
    import warp as wp

    from omnigibson.utils.usd_utils import RigidBodyViewAPI

    sim.stop()
    cube = PrimitiveObject(name="static_cube", primitive_type="Cube", fixed_base=True, kinematic_only=True)
    env.scene.add_object(cube)
    sim.play()
    for x in (0.25, 0.75):
        cube.set_position_orientation(position=th.tensor([x, 0.0, 1.0], device=sim.device))
        sim.step()
        idx = RigidBodyViewAPI.get_flat_idx(cube.root_link.prim_path)
        assert idx is not None
        poses = RigidBodyViewAPI.POSES_GPU
        assert poses is not None
        device_pose = wp.to_torch(poses)[idx].cpu()
        th.testing.assert_close(device_pose, th.cat(cube.root_link.get_position_orientation()).cpu())
        assert device_pose[0] == x
