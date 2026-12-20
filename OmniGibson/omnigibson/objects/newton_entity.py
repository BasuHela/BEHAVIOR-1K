"""Bindings for the opt-in Newton object path.

USD edits and the public object methods share code with the legacy backend.
Only the short-lived import reads USD topology. During play the physics
handles bind to the current Newton model, including after a rebuild.
"""

import torch as th

import omnigibson as og
from og_newton_runtime.assets import read_topology

from omnigibson.macros import gm
from omnigibson.entities.articulation import ArticulationAPI
from omnigibson.entities.joint import JointAPI
from omnigibson.entities.dynamic import DynamicBodyAPI
from omnigibson.entities.kinematic import KinematicBodyAPI
from omnigibson.entities.rigid import RigidBodyAPI
from omnigibson.usd.cloth import ClothAPI
from omnigibson.usd.entity import EntityEdits, bind_address, import_entity
from omnigibson.usd.transform import TransformAPI
from omnigibson.utils.constants import PrimType


class SpatialEntity(TransformAPI, EntityEdits):
    """Pose and serialization shared by user objects, physical links and sensors."""

    def load(self, scene):
        return import_entity(self, scene)


class _RigidLink(RigidBodyAPI, SpatialEntity):
    _defer_meshes = True

    def _detach(self):
        if self._geometry is not None:
            self._geometry.detach()
        super()._detach()


class NewtonDynamicLink(DynamicBodyAPI, _RigidLink):
    @property
    def _rigid_prim_view(self):
        # A new body can reuse the row without changing the old handle.
        if self._body_view is not None:
            self._current_stage()
        elif self.loaded:
            raise ValueError(f"Detached Newton body: {self.prim_path}")
        return self._body_view

    @_rigid_prim_view.setter
    def _rigid_prim_view(self, view):
        self._body_view = view

    def _serialized_size(self) -> int:
        # Keep the quaternion check, without reading velocities just to count elements.
        self.get_position_orientation()
        return 7 + 6

    def _detach(self):
        self._rigid_prim_view = None
        super()._detach()


class NewtonKinematicLink(KinematicBodyAPI, _RigidLink):
    """A native link whose motion is prescribed by the caller."""

    def _serialized_size(self) -> int:
        self._current_stage()
        return 7  # xyz and xyzw


class NewtonClothLink(ClothAPI, SpatialEntity):
    """Read live cloth state through the backend's particle range for this link."""


class _ArticulationAccess(EntityEdits):
    """A joint and its owner share a view, but each can be detached independently."""

    @property
    def _articulation_view(self):
        # The constructor can receive a view before import assigns a stage.
        if self._bound_articulation is not None and self._stage_ref is not None:
            self._current_stage()
        return self._bound_articulation

    @_articulation_view.setter
    def _articulation_view(self, view):
        self._bound_articulation = view

    def _detach(self):
        self._articulation_view = None
        super()._detach()


class NewtonJoint(JointAPI, _ArticulationAccess):
    def _bind_layout(self, scene, layout):
        # Drive schemas can change on an explicit refresh. The layout itself
        # comes from Newton and needs no USD load or post-load callback.
        prim = bind_address(self, scene)
        self._read_joint_properties(prim)
        self._layout = layout
        self.initialize()

    def _serialized_size(self) -> int:
        # Position, velocity and their targets use the same DOF range.
        return 4 * self._require_layout().dof_count

    def load(self, scene):
        return import_entity(self, scene)


class NewtonEntity(ArticulationAPI, _ArticulationAccess, SpatialEntity):
    _dynamic_link_type = NewtonDynamicLink
    _kinematic_link_type = NewtonKinematicLink
    _cloth_link_type = NewtonClothLink
    _joint_type = NewtonJoint
    _import_topology = None

    def load(self, scene):
        if gm.PHYSICS_BACKEND != "newton" or gm.RENDER_BACKEND != "none":
            raise RuntimeError("Native asset bindings require Newton and the 'none' render backend")
        return super().load(scene)

    def _post_load(self):
        # A composed scene may have additional fixed joints or overrides.
        # Discard the index before object-state callbacks can edit the stage.
        if self._prim_type == PrimType.RIGID:
            self._import_topology = read_topology(self.prim)
        try:
            super()._post_load()
        finally:
            self._import_topology = None

    def update_links(self):
        if self._prim_type != PrimType.RIGID:
            return super().update_links()
        root = self.prim
        if not root:
            raise ValueError(f"Cannot refresh links without a bound root for {self.name}")
        topology = self._import_topology or read_topology(root)
        self._root_link_name = topology.root
        self._load_links({name: (PrimType.RIGID, root.GetChild(name)) for name in topology.links})

    def _bind_link(self, link, prim):
        import_entity(link, self.scene, child=prim)

    def _load_links(self, links_to_create):
        if self._links:
            for link in self._links.values():
                link._detach()
        super()._load_links(links_to_create)

    def update_joints(self):
        self._current_stage()
        if self._joints:
            for joint in self._joints.values():
                joint._detach()
        super().update_joints()

    def _keep_joints_still(self, joints):
        # Each velocity write runs forward kinematics on the entire Newton model.
        # Validate all joint ranges before writing to the shared view once.
        view = self._articulation_view
        if view is None or og.sim is None:
            raise RuntimeError("Cannot reset joints without a live articulation view")
        indices = []
        driven = []
        for joint in joints:
            bound_view, rows = joint._view_and_indices()
            if bound_view is not view:
                raise RuntimeError(f"Joint {joint.name} belongs to a different articulation view")
            indices.extend(rows)
            if joint.driven:
                driven.extend(rows)

        zeros = th.zeros(len(indices), device=og.sim.device)
        view.set_joint_velocities(velocities=zeros, joint_indices=indices)
        if driven:
            view.set_joint_velocity_targets(velocities=zeros[: len(driven)], joint_indices=driven)
        view.set_joint_efforts(efforts=zeros, joint_indices=indices)

    def _joint_edges(self):
        if self._import_topology is None:
            yield from super()._joint_edges()
        else:
            for edge in self._import_topology.joints:
                if edge.parent and edge.child and "Joint" in edge.type_name:
                    yield edge.parent, edge.child, edge.name, edge.type_name

    def _joint_counts(self):
        topology = self._import_topology
        if topology is None:
            return super()._joint_counts()
        return topology.movable, topology.fixed, topology.has_attachment
