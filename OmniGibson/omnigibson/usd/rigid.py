"""Import one composed rigid link. Physics objects consume the result without walking the stage."""

from collections.abc import Iterator
from typing import TYPE_CHECKING
from dataclasses import dataclass, field

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.authoring import get_prim_scale
from omnigibson.usd.geometry import ImportedMesh, editable_mesh, import_mesh, remove_prim_or_mesh
from omnigibson.usd.stage import StageReference, set_prim_attribute
from omnigibson.utils.constants import GEOM_TYPES
import omnigibson.utils.transform_utils as T
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    absolute_prim_path_to_scene_relative,
    apply_collision_approximation,
    check_extent_radius_ratio,
    get_mesh_volume_and_com,
)

if TYPE_CHECKING:
    from omnigibson.usd.handles import GeomPrim

log = create_module_logger(module_name=__name__)


class CollisionEdits:
    """Native links retain paths, including APIs on non-mesh scopes. Resolve schemas only for edits."""

    def __init__(self, stage):
        self.stage = StageReference(stage) if NATIVE_ASSETS else None
        self.scopes = []
        self.meshes = []
        self.engine = []

    def add_scope(self, prim):
        self.scopes.append(prim.GetPath() if self.stage else lazy.pxr.UsdPhysics.CollisionAPI(prim))

    def add_mesh(self, prim):
        self.meshes.append(prim.GetPath() if self.stage else (prim, lazy.pxr.UsdPhysics.MeshCollisionAPI(prim)))

    def colliders(self):
        if self.stage is None:
            return self.scopes
        stage = self.stage.get()
        return (lazy.pxr.UsdPhysics.CollisionAPI.Get(stage, path) for path in self.scopes)

    def set_approximation(self, value):
        stage = self.stage.get() if self.stage is not None else None
        for entry in self.meshes:
            if stage is None:
                prim, schema = entry
            else:
                prim = stage.GetPrimAtPath(entry)
                schema = lazy.pxr.UsdPhysics.MeshCollisionAPI(prim)
            apply_collision_approximation(prim, schema, value)


@dataclass(slots=True)
class LinkGeometry:
    """One generation of imported shapes, replaced as a unit on a mesh refresh."""

    edits: CollisionEdits
    visual: dict[str, "ImportedMesh | GeomPrim"] = field(default_factory=dict)
    collision: dict[str, "ImportedMesh | GeomPrim"] = field(default_factory=dict)
    initialized: bool = False
    visual_pending: bool = False
    collision_pending: bool = False

    @property
    def has_handles(self):
        return (bool(self.visual) and not self.visual_pending) or (bool(self.collision) and not self.collision_pending)

    def _handles(self) -> Iterator["GeomPrim"]:
        """Visit only published groups. Unpublished shapes have no handle lifecycle."""
        for shapes, pending in ((self.collision, self.collision_pending), (self.visual, self.visual_pending)):
            if not pending:
                for mesh in shapes.values():
                    assert not isinstance(mesh, ImportedMesh)
                    yield mesh

    def initialize(self):
        """Initialize only the handles requested before their parent link was ready."""
        assert not self.initialized, "Link geometry has already been initialized"
        for mesh in self._handles():
            mesh.initialize()
        self.initialized = True

    def publish(self, scene, *, collision):
        """Publish the whole group together. A failed conversion leaves the original entries intact."""
        if self.edits.stage is not None:
            self.edits.stage.get()
        shapes = self.collision if collision else self.visual
        pending = self.collision_pending if collision else self.visual_pending
        if pending:
            handles = {}
            for key, mesh in shapes.items():
                assert isinstance(mesh, ImportedMesh)
                handles[key] = editable_mesh(mesh, scene, initialized=self.initialized)
            shapes.update(handles)
            if collision:
                self.collision_pending = False
            else:
                self.visual_pending = False
        return shapes

    def remove(self):
        if self.edits.stage is not None:
            self.edits.stage.get()
        for shapes in (self.collision, self.visual):
            for mesh in shapes.values():
                remove_prim_or_mesh(mesh)
        self.detach()

    def detach(self):
        if self.edits.stage is not None:
            for mesh in self._handles():
                mesh._detach()
            self.edits.stage.clear()


def _shapes(root, edits, backend):
    """Traverse once in authoring order. Descendants inherit collision classification from their scope."""
    geom_prims = []

    def _find_geom_prims(prim, is_collision=False):
        # If this prim has collision APIs, add them to the link-level lists
        if prim.HasAPI(lazy.pxr.UsdPhysics.CollisionAPI):
            edits.add_scope(prim)
            is_collision = True
        engine_collision_api = backend.get_collision_api(prim)
        if engine_collision_api is not None:
            edits.engine.append(engine_collision_api)
            is_collision = True

        if prim.GetPrimTypeInfo().GetTypeName() in GEOM_TYPES:
            # MeshCollisionAPI is inherently per-geom-prim; store alongside prim reference
            check_dimensions = prim.HasAPI(lazy.pxr.UsdPhysics.MeshCollisionAPI)
            if check_dimensions:
                edits.add_mesh(prim)
            geom_prims.append((prim, is_collision, check_dimensions))

        for child in prim.GetChildren():
            _find_geom_prims(child, is_collision)

    _find_geom_prims(root)
    return geom_prims


def import_link_geometry(root, scene, name, prepared, *, defer_meshes, contact_offset, rest_offset):
    """Finish all required USD writes and validations before publishing the link."""
    sim = og.require_simulator()
    edits = CollisionEdits(root.GetStage())
    result = LinkGeometry(edits)
    shapes = _shapes(root, edits, sim.physics_backend)
    with sim.editing_usd():
        for api in edits.engine:
            api.GetContactOffsetAttr().Set(contact_offset)
            api.GetRestOffsetAttr().Set(rest_offset)
    # Templates can be added while playing. Use the same live pose and volume
    # reads as an editable mesh, without publishing a handle for those reads.
    reuse_geometry = defer_meshes and sim.is_stopped()
    verified_poses = {} if reuse_geometry else None
    geometry = getattr(sim.physics_backend, "collision_geometry", None) if reuse_geometry else None
    coms, vols = [], []
    for prim, is_collision, check_dimensions in shapes:
        mesh_name, mesh_path = prim.GetName(), prim.GetPath().pathString
        mesh_kwargs = {
            "relative_prim_path": absolute_prim_path_to_scene_relative(scene, mesh_path),
            "name": f"{name}:{'collision' if is_collision else 'visual'}_{mesh_name}",
            "load_config": {"xform_props_pre_loaded": prepared},
        }
        ordinary_mesh = prim.GetTypeName() == "Mesh" and "meta" not in mesh_kwargs["name"]
        if defer_meshes:
            mesh = import_mesh(
                scene,
                prim=prim,
                verified_poses=verified_poses if ordinary_mesh else None,
                stage_ref=edits.stage,
                **mesh_kwargs,
            )
        else:
            from omnigibson.usd.handles import GeomPrim

            mesh = GeomPrim(**mesh_kwargs)
            mesh.load(scene)
        if is_collision:
            # Collision meshes should not show up in rendering by default
            set_prim_attribute(prim, "purpose", "guide")
            result.collision[mesh_name] = mesh
            result.collision_pending = defer_meshes

            # Reuse the composed child during import. No shape needs to resolve
            # its own stage address just to read the same geometry again.
            imported = None
            if check_dimensions and ordinary_mesh and geometry is not None and isinstance(mesh, ImportedMesh):
                imported = mesh.import_collision_geometry(geometry.read(prim))
            volume, com = get_mesh_volume_and_com(prim) if imported is None else imported
            # We need to transform the volume and CoM from the mesh's local frame to the link's local frame
            local_pos, local_orn = mesh.get_position_orientation(frame="parent")
            scale = get_prim_scale(prim) if defer_meshes else mesh.scale
            vols.append(volume * T.prod3(scale))
            # Trimesh computes the center on the CPU. The local pose and scale use the simulation device.
            coms.append(T.quat2mat(local_orn) @ (com.to(local_orn.device) * scale) + local_pos)
            # If the ratio between the max extent and min radius is too large (i.e. shape too oblong), use
            # boundingCube approximation for the underlying collision approximation for GPU compatibility
            if check_dimensions and not check_extent_radius_ratio(mesh, com, prim=prim):
                log.warning(f"Got overly oblong collision mesh: {mesh.name}; use boundingCube approximation")
                apply_collision_approximation(prim, lazy.pxr.UsdPhysics.MeshCollisionAPI(prim), "boundingCube")
        else:
            result.visual[mesh_name] = mesh
            result.visual_pending = defer_meshes
            # TODO: tmp fix for visible metalinks
            if "meta" in mesh.name:
                if "togglebutton" in mesh.name:
                    # Make sure togglebutton mesh is visible
                    set_prim_attribute(prim, "purpose", "default")
                elif any(
                    metalink in mesh.name
                    for metalink in [
                        "particlesource",
                        "particlesink",
                        "fillable",
                        "particleremover",
                        "particleapplier",
                        "slicer",
                    ]
                ):
                    # Make sure particlesource, particlesink and fillable meshes are not visible
                    set_prim_attribute(prim, "purpose", "guide")

    # If we have any collision meshes, compute the center of mass from collision geometry
    center = None
    if coms:
        coms_tensor = th.stack(coms)
        # vols' elements are 0-d tensors now (volume * T.prod3(mesh.scale) tracks og.sim.device) --
        # th.stack (not th.tensor, which mishandles/CPU-defaults a list of tensors) to match.
        vols_tensor = th.stack(vols).unsqueeze(1)
        center = th.sum(coms_tensor * vols_tensor, dim=0) / th.sum(vols_tensor)
    return result, center
