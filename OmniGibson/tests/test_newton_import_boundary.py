"""Import each API in a fresh process before any compatibility exports are cached."""

from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import pytest


class _ForbidLegacyPrims:
    def __init__(self, *, native):
        self.forbidden = {"omnigibson.prims"}
        if native:
            self.forbidden.update(
                (
                    "omnigibson.usd.handles",
                    "omnigibson.usd.legacy",
                    "omnigibson.usd.legacy_base",
                    "omnigibson.physics_backends.physx_particles",
                    "omnigibson.usd.material",
                )
            )

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.forbidden or fullname.startswith("omnigibson.prims."):
            raise AssertionError(f"Internal import loaded {fullname}")


def _check_native_imports():
    for module in ("assets", "entities", "geometry"):
        import_module(f"og_newton_runtime.{module}")
    assert "omnigibson" not in sys.modules

    import omnigibson as og
    from omnigibson.entities.state import EntityState
    from omnigibson.usd import NATIVE_ASSETS
    from omnigibson.objects.dataset_object import DatasetObject
    from omnigibson.objects.newton_entity import (
        NewtonClothLink,
        NewtonDynamicLink,
        NewtonEntity,
        NewtonJoint,
        NewtonKinematicLink,
    )
    from omnigibson.robots.robot import Robot
    from omnigibson.sensors.scan_sensor import ScanSensor
    from omnigibson.sensors.vision_sensor import VisionSensor

    assert NATIVE_ASSETS
    assert not hasattr(og, "prims")
    assert issubclass(DatasetObject, NewtonEntity) and issubclass(Robot, NewtonEntity)
    assert NewtonEntity._cloth_link_type is NewtonClothLink
    for cls in (
        DatasetObject,
        Robot,
        NewtonDynamicLink,
        NewtonKinematicLink,
        NewtonClothLink,
        NewtonJoint,
        VisionSensor,
        ScanSensor,
    ):
        assert issubclass(cls, EntityState)
        for base in cls.__mro__:
            assert base.__name__ not in {"_NewtonBinding", "StageNode", "BasePrim"}
            assert not {"load", "initialize", "remove", "prim"}.issubset(vars(base))
    assert "omnigibson.usd.legacy" not in sys.modules
    assert "omnigibson.usd.legacy_base" not in sys.modules
    _check_drive_joints()
    _check_native_link()
    _check_cache_teardown()
    assert "omnigibson.prims" not in sys.modules


def _check_drive_joints():
    from pxr import Usd

    from omnigibson.objects.dataset_object import _drive_joints

    stage = Usd.Stage.CreateInMemory()
    assert stage
    root = stage.DefinePrim("/object", "Xform")
    first = stage.DefinePrim("/object/base/a", "PhysicsRevoluteJoint")
    slide = stage.DefinePrim("/object/base/child/slide", "PhysicsPrismaticJoint")
    second = stage.DefinePrim("/object/joints/b", "PhysicsRevoluteJoint")
    disabled = stage.DefinePrim("/object/disabled", "PhysicsRevoluteJoint")
    assert disabled
    disabled.SetActive(False)
    assert _drive_joints(root) == ([slide], [first, second])
    assert "omnigibson.utils.asset_conversion_utils" not in sys.modules


def _check_native_link():
    """Exercise creation, refresh and removal before any explicit compatibility request."""
    from usd_test_utils import make_rigid_link

    # The import guard is active for the entire test, including refresh and teardown.
    with pytest.MonkeyPatch.context() as patch:
        link = make_rigid_link(patch)
        assert link.is_valid()
        assert not hasattr(link, "_prim") and "_authoring" not in vars(link)
        link.update_meshes()
        old = next(iter(link.geometry(visual=True)))
        link.update_meshes()
        with pytest.raises(ValueError):
            _ = old.prim
        assert len(link.geometry(visual=False)) == 1
        link.remove()
        assert not link.is_valid()


def _check_compatibility_imports(guard):
    import omnigibson as og
    from omnigibson.objects.usd_object import USDObject
    from omnigibson.physics_backends.physx_backend import PhysXBackend
    from omnigibson.usd.legacy import EntityPrim

    assert issubclass(USDObject, EntityPrim)
    # Exercise the PhysX helper's imports without creating any Kit objects.
    assert PhysXBackend().create_cloth_crumple_walls(None, (), (), ()) == ([], 0.0)
    assert "omnigibson.prims" not in sys.modules
    # Explicit access from a legacy client still exposes the original class.
    sys.meta_path.remove(guard)
    assert og.prims.entity_prim.EntityPrim is EntityPrim
    assert og.prims.EntityPrim is EntityPrim
    from omnigibson.prims.cloth_prim import CLOTH_CONFIGURATIONS
    from omnigibson.usd import cloth

    assert CLOTH_CONFIGURATIONS is cloth.CLOTH_CONFIGURATIONS


def _check_saved_stage_handles(*, check_exports=False):
    """Restore standalone records without requiring a legacy import."""
    from omnigibson.usd.handles import ClothPrim, GeomPrim, XFormPrim
    from omnigibson.utils.python_utils import create_object_from_init_info

    assert issubclass(ClothPrim, GeomPrim) and issubclass(GeomPrim, XFormPrim)
    for module, name in (
        ("prim_base", "BasePrim"),
        ("rigid_prim", "RigidPrim"),
        ("rigid_dynamic_prim", "RigidDynamicPrim"),
        ("rigid_kinematic_prim", "RigidKinematicPrim"),
        ("joint_prim", "JointPrim"),
        ("entity_prim", "EntityPrim"),
        ("xform_prim", "XFormPrim"),
        ("geom_prim", "GeomPrim"),
        ("cloth_prim", "ClothPrim"),
        ("material_prim", "MaterialPrim"),
        ("material_prim", "OmniPBRMaterialPrim"),
        ("material_prim", "OmniGlassMaterialPrim"),
        ("material_prim", "OmniSurfaceMaterialPrim"),
        ("material_prim", "VRayMaterialPrim"),
    ):
        saved = {
            "class_module": f"omnigibson.prims.{module}",
            "class_name": name,
            "args": {"relative_prim_path": "/object/child", "name": "child"},
        }
        if name == "OmniSurfaceMaterialPrim":
            saved["args"]["preset_name"] = "OmniSurface"
        restored = create_object_from_init_info(saved)
        assert type(restored).__name__ == name
        assert restored.get_init_info() == saved
        if check_exports:
            assert type(restored) is getattr(import_module(saved["class_module"]), name)


def test_saved_physx_instancer():
    from omnigibson.physics_backends.physx_particles import PhysxParticleInstancer
    from omnigibson.systems import micro_particle_system
    from omnigibson.utils.python_utils import create_object_from_init_info

    saved = {
        "class_module": "omnigibson.systems.micro_particle_system",
        "class_name": "PhysxParticleInstancer",
        "args": {"relative_prim_path": "/water/points", "name": "points", "idn": 3},
    }
    instancer = create_object_from_init_info(saved)
    assert type(instancer) is micro_particle_system.PhysxParticleInstancer is PhysxParticleInstancer
    assert instancer.idn == 3 and instancer.get_init_info() == saved


def test_legacy_exports():
    _check_saved_stage_handles(check_exports=True)


def _check_cache_teardown():
    import omnigibson as og
    from omnigibson.usd import authoring

    cache = authoring._PARENT_POSES
    cache["old_scene"] = object()
    og._clear_load_caches()
    assert not cache
    og._clear_load_caches()
    assert authoring._PARENT_POSES is cache


def test_clear_load_caches():
    _check_cache_teardown()


@pytest.mark.parametrize("case", ["native", "compatibility", "saved"])
def test_import_boundary(case):
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])),
        CUDA_VISIBLE_DEVICES="",
        OMNIGIBSON_DEVICE="cpu",
        OMNIGIBSON_HEADLESS="1",
        OMNIGIBSON_PHYSICS_BACKEND="newton",
        OMNIGIBSON_RENDER_BACKEND="none",
        OMNIGIBSON_NEWTON_NATIVE_ASSETS="0" if case == "compatibility" else "1",
    )
    result = subprocess.run(
        [sys.executable, __file__, case], cwd=root, env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0 and "imports verified" in result.stdout, result.stdout + result.stderr


if __name__ == "__main__":
    case = sys.argv[1]
    guard = _ForbidLegacyPrims(native=case == "native")
    sys.meta_path.insert(0, guard)
    if case == "native":
        _check_native_imports()
    elif case == "saved":
        _check_saved_stage_handles()
        assert "omnigibson.prims" not in sys.modules
    else:
        _check_compatibility_imports(guard)
    print("imports verified", flush=True)
