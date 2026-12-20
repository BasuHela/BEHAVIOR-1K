"""Particle templates, editable instances and fluid material inputs retain their authored values."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch as th
from pxr import Sdf, UsdPhysics, UsdShade
from usd_test_utils import refresh_link_prim, tensor_signature

from omnigibson.entities import rigid
from omnigibson.systems import system_base
from omnigibson.systems.macro_particle_system import (
    MacroParticleSystem,
    MacroPhysicalParticleSystem,
    MacroVisualParticleSystem,
)
from omnigibson.usd import geometry
from omnigibson.usd.geometry import ImportedMesh
from omnigibson.usd.handles import GeomPrim
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.utils.usd_utils import PhysicsMaterial


@pytest.mark.parametrize("scale", [0.25, 0.0001], ids=["normal", "minimum-radius"])
def test_fragment_material_and_publication(usd_link, usd_sim, monkeypatch, scale):
    link = usd_link
    sim = usd_sim
    layer = sim.stage.GetRootLayer()
    initial = layer.ExportToString()
    monkeypatch.setattr(system_base, "UUID_TO_SYSTEM_NAME", {})
    monkeypatch.setattr(geometry, "gm", rigid.gm)
    sim.physics_backend.apply_collision_schemas = lambda prim: None
    sim.physics_backend.configure_collision_approximation = lambda prim, approximation: None
    sim.render_backend.add_semantic_labels = lambda prim, label, instance_name: prim.SetCustomDataByKey(
        instance_name, label
    )
    sim.render_backend.copy_prim = lambda src, dst: Sdf.CopySpec(layer, src, layer, dst)
    sim.remove_prim = geometry.remove_prim_or_mesh
    created = []
    original = BasePrim.__init__

    def observe(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self.name)

    monkeypatch.setattr(BasePrim, "__init__", observe)

    def capture(native):
        created.clear()
        link._defer_meshes = native
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        refresh_link_prim(link, sim.stage)
        link.update_meshes()
        system = MacroPhysicalParticleSystem(
            "crumb", create_particle_template=None, particle_density=97.0, scale=th.full((3,), scale)
        )
        system._scene = link.scene
        system.initialized = True
        system._particle_template = SimpleNamespace(root_link=link)
        system.process_particle_object()
        sim.stage.DefinePrim(system.prim_path + "/particles", "Scope")
        material = PhysicsMaterial(
            system.prim_path + "/material", static_friction=0.4, dynamic_friction=0.3, restitution=0.1
        )
        system.particle_physics_material = material
        updated = []
        sim.update_handles = lambda: updated.append(system.n_particles)
        system._sync_particles(2)
        if native:
            assert created == []
        before = layer.ExportToString()
        particles = system.particles
        assert particles is not None and particles is system.particles
        assert len(particles) == 2
        for particle in particles.values():
            assert isinstance(particle, GeomPrim) and particle.loaded and not particle.initialized
            assert particle.get_applied_physics_material() is material
            prim = particle.prim
            assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            density = UsdPhysics.MassAPI(prim).GetDensityAttr()
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
            assert density and density.Get() == system.particle_density
            assert enabled and enabled.Get()
            binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding(materialPurpose="physics")
            assert binding and binding.GetMaterialPath() == material.prim.GetPath()
        assert layer.ExportToString() == before
        system.remove_particle_by_name(next(iter(particles)))
        system._sync_particles(2)
        extra = system.add_particle(system.relative_prim_path + "/particles", system.max_scale)
        assert particles[extra.name] is extra and len(particles) == 3
        assert all(p.get_applied_physics_material() is material for p in particles.values())
        assert updated == [1, 2, 1, 2, 3]
        radius = system.particle_radius
        assert radius is not None
        return before, layer.ExportToString(), tensor_signature(system._particle_offset), float(radius)

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


@pytest.mark.parametrize("scale", [None, 0.25, 0.0001], ids=["water", "grains", "grains-min-radius"])
def test_particle_prototype_publication(usd_link, usd_sim, monkeypatch, scale):
    from omnigibson.systems.micro_particle_system import FluidSystem, GranularSystem
    from omnigibson.utils.usd_utils import _create_mesh_prim_standalone

    scene = usd_link.scene
    layer = usd_sim.stage.GetRootLayer()
    monkeypatch.setattr(system_base, "UUID_TO_SYSTEM_NAME", {})
    monkeypatch.setattr(geometry, "gm", rigid.gm)
    monkeypatch.setattr(usd_sim, "editing_usd", lambda stage=None: nullcontext())
    monkeypatch.setattr(usd_sim.render_backend, "create_primitive_mesh", _create_mesh_prim_standalone, raising=False)

    def label(prim, label, instance_name):
        prim.SetCustomDataByKey(instance_name, label)

    monkeypatch.setattr(usd_sim.render_backend, "add_semantic_labels", label, raising=False)
    monkeypatch.setattr(scene, "add_object", lambda obj, register: None, raising=False)
    usd_link.update_meshes()
    template = SimpleNamespace(scale=th.ones(3), links={"Link": usd_link}, root_link=usd_link)
    initial = layer.ExportToString()

    def capture(native):
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        if scale is None:
            system = FluidSystem("water", particle_contact_offset=0.02, particle_density=1000)
        else:
            system = GranularSystem(
                "rice",
                particle_density=1000,
                create_particle_template=lambda **kw: template,
                scale=th.full((3,), scale),
            )
        system._scene = scene
        system.initialized = True
        prototypes = system._create_particle_prototypes()
        assert type(prototypes[0]) is (ImportedMesh if native else GeomPrim)
        system.particle_prototypes = prototypes
        before = layer.ExportToString()
        public = system.particle_prototypes
        mesh = public[0]
        assert public is system.particle_prototypes and mesh is system.particle_prototypes[0]
        assert isinstance(mesh, GeomPrim) and mesh.loaded and not mesh.initialized and not mesh.visible
        assert mesh.prim and mesh.prim.GetCustomDataByKey("class") == system.name
        assert layer.ExportToString() == before
        return (
            system.particle_contact_radius,
            tensor_signature(mesh.scale),
            tensor_signature(mesh.original_scale),
            mesh.get_init_info(),
            before,
        )

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


def test_remove_unpublished_particle(usd_link, usd_sim, monkeypatch):
    monkeypatch.setattr(geometry, "NATIVE_ASSETS", True)
    monkeypatch.setattr(geometry, "gm", rigid.gm)
    particle = geometry.import_visual_mesh(usd_link.scene, "/Object/Link/Visual", "particle")
    assert isinstance(particle, ImportedMesh) and not hasattr(particle, "remove")
    system = object.__new__(MacroParticleSystem)
    system._particles = {particle.name: particle}
    removed = []

    def remove_prim(mesh):
        removed.append(mesh)
        geometry.remove_prim_or_mesh(mesh)

    monkeypatch.setattr(usd_sim, "remove_prim", remove_prim, raising=False)
    system.remove_particle_by_name(particle.name)
    assert removed == [particle]
    assert not usd_sim.stage.GetPrimAtPath(particle.prim_path)
    assert not system._particles


@pytest.mark.parametrize("publish_early", [False, True])
def test_visual_particles_restore_in_input_order(usd_link, usd_sim, monkeypatch, publish_early):
    from omnigibson.utils.constants import PrimType

    link = usd_link
    layer = usd_sim.stage.GetRootLayer()
    obj = SimpleNamespace(name="box", prim_type=PrimType.RIGID, links={"Link": link}, uuid=41)
    link.scene.object_registry = lambda key, val: obj if getattr(obj, key) == val else None
    monkeypatch.setattr(system_base, "UUID_TO_SYSTEM_NAME", {})
    monkeypatch.setattr(geometry, "gm", rigid.gm)
    monkeypatch.setattr(usd_sim, "is_stopped", lambda: False)
    monkeypatch.setattr(usd_sim, "remove_prim", geometry.remove_prim_or_mesh, raising=False)
    for i in (7, 2, 9):
        assert Sdf.CopySpec(layer, link.prim_path + "/Visual", layer, link.prim_path + f"/dirtParticle{i}")
    initial = layer.ExportToString()

    def capture(native):
        monkeypatch.setattr(geometry, "NATIVE_ASSETS", native)
        system = MacroVisualParticleSystem(name="dirt", create_particle_template=None)
        system._scene = link.scene
        system.initialized = True
        system._group_objects = {}
        system._particles_info = {}
        system._particles_local_mat = {}
        system._cloth_face_ids = {}
        initial_particles = system.particles
        assert initial_particles is None
        system._sync_particle_groups([obj], [[7, 2]], [["Link", "Link"]])
        assert system.particle_idns == {7, 2}
        assert list(system._particles) == ["dirtParticle7", "dirtParticle2"]
        public = system.particles if publish_early else None
        system.set_particles_local_pose(
            positions=th.tensor([[2.0, -0.5, 0.125], [1.25, 0.0, 3.0]]),
            orientations=th.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        )
        state = system._dump_state()
        state["scales"] = th.tensor([[0.5, 2.0, 3.0], [1.5, 1.0, 4.0]])
        system._load_state(state)
        saved = tensor_signature(system.serialize(system._dump_state()))
        pose = tuple(map(tensor_signature, system.get_particle_local_pose(0)))
        kind = ImportedMesh if native and not publish_early else GeomPrim
        assert all(type(p) is kind for p in system._particles.values())
        before = layer.ExportToString()
        if public is None:
            public = system.particles
        assert type(public) is dict and public is system.particles
        for name, mesh in public.items():
            assert mesh is system._group_particles[obj.name][name]
            assert isinstance(mesh, GeomPrim) and mesh.loaded and not mesh.initialized
            assert mesh.visible and th.equal(mesh.original_scale, th.full((3,), 2.0))
        assert layer.ExportToString() == before
        assert tensor_signature(system.serialize(system._dump_state())) == saved
        system.remove_particle_by_name("dirtParticle7")
        assert list(public) == ["dirtParticle2"]
        new = system.add_particle("/Object/Link", th.ones(3), idn=9)
        assert isinstance(new, GeomPrim) and new is public["dirtParticle9"]
        return saved, pose, before, layer.ExportToString(), [p.get_init_info() for p in public.values()]

    expected = capture(False)
    assert layer.ImportFromString(initial)
    assert capture(True) == expected


def test_headless_fluid_color_matches_material(monkeypatch):
    from omnigibson.usd import surface
    from omnigibson.usd.material import OmniSurfaceMaterialPrim

    mdl = """export material OmniSurface_Test(*) = base(
    diffuse_reflection_weight: float(1),
    diffuse_reflection_color: color(1, 0, 0),
    enable_specular_transmission: true,
    specular_transmission_weight: float(1),
    specular_transmission_color: color(0, 1, 0),
    specular_transmission_scattering_color: color(0)
);"""
    monkeypatch.setattr(surface, "_presets_mdl_text", lambda: mdl)
    assert surface.preset_color_inputs("missing") is None
    preset = surface.preset_color_inputs("Test")
    assert preset is not None
    assert OmniSurfaceMaterialPrim.preset_color_inputs("Test") == preset
    inputs = [preset[k] for k in surface.COLOR_INPUT_NAMES]
    for api in (surface, OmniSurfaceMaterialPrim):
        color, transmission = api.average_color_and_transmission(*inputs)
        assert th.equal(color, th.tensor([0.5, 0.25, 0.0]))
        assert transmission == 0.5
        color, transmission = api.average_color_and_transmission(0.0, inputs[1], False, *inputs[3:])
        assert th.equal(color, th.tensor([0.0, 0.0, 1.0]))
        assert transmission == 0.0


def test_particle_template_read_does_not_publish_handles(usd_link, monkeypatch):
    link = usd_link
    link.update_meshes()
    monkeypatch.setattr(system_base, "UUID_TO_SYSTEM_NAME", {})
    system = MacroVisualParticleSystem(name="stain", create_particle_template=None, scale_relative_to_parent=True)
    system._particle_template = SimpleNamespace(root_link=link)
    system._group_objects = {"box": SimpleNamespace(aabb_extent=th.tensor([1.0, 2.0, 4.0]))}
    record = system._particle_geometry
    assert type(record) is ImportedMesh
    assert record.material is None
    extent = tensor_signature(system.particle_aabb_extent)
    scales = tuple(map(tensor_signature, system._compute_relative_group_scales("box")))
    assert len(link.geometry(visual=False)) == len(link.geometry(visual=True)) == 1
    assert link._geometry.collision_pending and link._geometry.visual_pending
    public = system.particle_object
    assert system._particle_geometry is public
    assert tensor_signature(public.aabb_extent) == extent
    assert tuple(map(tensor_signature, system._compute_relative_group_scales("box"))) == scales
    public.scale = th.tensor([1.0, 1.0, 1.0])
    assert tensor_signature(system.particle_aabb_extent) != extent
    assert link._geometry.collision_pending and not link._geometry.visual_pending
