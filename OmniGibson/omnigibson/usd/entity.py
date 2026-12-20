"""USD import and on-demand edits for public Newton entities."""

import weakref
from typing import TYPE_CHECKING

import omnigibson as og
from omnigibson.entities.state import EntityState
from omnigibson.usd.stage import UsdProperties, resolve_for_load, validate_relative_prim_path
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import delete_or_deactivate_prim, scene_relative_prim_path_to_absolute

if TYPE_CHECKING:
    from pxr import Usd


log = create_module_logger(module_name=__name__)


def bind_address(entity, scene, *, child=None):
    """Resolve a scene address once, reusing an active child from topology traversal."""
    assert not entity.loaded, f"Already loaded {entity.name}"
    entity._scene = scene
    path = scene_relative_prim_path_to_absolute(scene, entity.relative_prim_path)
    entity._path = path
    stage = og.require_simulator().stage
    if not child or not child.IsActive() or child.GetPath().pathString != path or child.GetStage() != stage:
        child = resolve_for_load(path, entity._load)
    entity._stage_ref = weakref.ref(stage)
    entity._loaded = True
    return child


def import_entity(entity, scene, *, child=None):
    """Borrow the composed node only while running the entity's authoring callbacks."""
    child = bind_address(entity, scene, child=child)
    entity._authoring = child
    try:
        entity._post_load()
    finally:
        del entity._authoring
    return child


class EntityEdits(UsdProperties, EntityState):
    """Resolve explicit USD edits by address on the owning stage.

    The native entity provides runtime state and physics access. No second
    object or stage handle is allocated for its editing interface.
    """

    _path: str | None = None
    _stage_ref: "weakref.ReferenceType[Usd.Stage] | None" = None
    _authoring: "Usd.Prim | None" = None

    def __init__(self, relative_prim_path, name, load_config=None):
        validate_relative_prim_path(relative_prim_path)
        self._relative_prim_path = relative_prim_path
        super().__init__(name=name, load_config=load_config)

    @property
    def prim_path(self):
        assert self._path is not None, "Scene has not been assigned to this entity yet!"
        return self._path

    @property
    def relative_prim_path(self):
        return self._relative_prim_path

    def _current_stage(self) -> "Usd.Stage":
        stage = self._stage_ref() if self._stage_ref is not None else None
        if stage is None or stage is not getattr(og.sim, "stage", None):
            raise ValueError(f"Detached Newton entity: {self._path}")
        return stage

    @property
    def _stage_path(self):
        if self._loaded:
            self._current_stage()
        return self.prim_path

    @property
    def prim(self):
        if self._authoring is not None or not self._loaded:
            return self._authoring
        return self._current_stage().GetPrimAtPath(self._path)

    def is_valid(self):
        if not self._loaded or self._stage_ref is None:
            return False
        stage = self._stage_ref()
        return stage is not None and stage is getattr(og.sim, "stage", None) and super().is_valid()

    def remove(self) -> None:
        if not self._loaded:
            raise ValueError("Cannot remove an entity that was never loaded.")
        self._current_stage()
        if delete_or_deactivate_prim(self._path):
            self._detach()
        else:
            log.warning(f"Entity {self.name} at {self._path} could not be deleted or deactivated.")

    def _detach(self):
        """Release this binding without deleting a node that may have a new owner."""
        self._stage_ref = None

    def _post_load(self):
        pass
