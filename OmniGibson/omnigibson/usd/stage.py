import string
import weakref
from typing import TYPE_CHECKING, Any

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.utils.usd_utils import (
    get_sdf_value_type_name,
    activate_prim_and_children,
    is_prim_path_valid,
    get_prim_at_path,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Protocol

    from pxr import Sdf, Usd

    from omnigibson.scenes.scene_base import Scene

    # The USD extension ships builds whose generated stubs declare these
    # queries as returning None. Limit the contract to the operations used here.
    class _Relationship(Protocol):
        def GetTargets(self) -> list[Sdf.Path]: ...
        def SetTargets(self, paths: list[Sdf.Path]) -> bool: ...

    class _PrimTypeInfo(Protocol):
        def GetTypeName(self) -> str: ...

    class _LoadedPrim(Protocol):
        def GetChild(self, name: str) -> "_LoadedPrim": ...
        def GetName(self) -> str: ...
        def GetPath(self) -> Sdf.Path: ...
        def GetPrimTypeInfo(self) -> _PrimTypeInfo: ...
        def GetChildren(self) -> Iterable["_LoadedPrim"]: ...
        def GetRelationship(self, name: str) -> _Relationship: ...
        def GetPropertyNames(self) -> list[str]: ...
        def GetProperty(self, name: str) -> Usd.Attribute: ...
        def GetCustomData(self) -> dict: ...
        def HasAttribute(self, name: str) -> bool: ...
        def GetAttribute(self, name: str) -> Usd.Attribute: ...
        def CreateAttribute(self, name: str, value_type: Sdf.ValueTypeName) -> Usd.Attribute: ...
        def RemoveProperty(self, name: str) -> bool: ...


def validate_relative_prim_path(relative_prim_path):
    assert relative_prim_path.startswith("/"), f"Relative prim path {relative_prim_path} must start with a '/'!"
    assert all(component and component[0] in string.ascii_letters for component in relative_prim_path[1:].split("/")), (
        f"Each component of relative prim path {relative_prim_path} must start with a letter!"
    )


def require_prim(prim) -> "_LoadedPrim":
    """Reject edits before loading or after the binding has been retired."""
    if prim is None:
        raise RuntimeError("This operation requires a loaded USD prim")
    return prim


def get_prim_attribute(prim, attr) -> Any:
    """USD determines the Python value type from the authored schema at runtime."""
    attribute = prim.GetAttribute(attr)
    return attribute.Get() if attribute.IsValid() else None


def set_prim_attribute(prim, attr, val):
    with og.require_simulator().editing_usd():
        attribute = prim.GetAttribute(attr)
        if not attribute.IsValid():
            attribute = prim.CreateAttribute(attr, get_sdf_value_type_name(val))
        attribute.Set(val)


def set_prim_visibility(prim, visible):
    with og.require_simulator().editing_usd():
        imageable = lazy.pxr.UsdGeom.Imageable(prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


def resolve_for_load(path, create):
    """Resolve the composed path exactly once. Restore inactive subtrees before use."""
    prim = get_prim_at_path(path)
    if not prim or not prim.IsValid():
        return create()
    if not prim.IsActive():
        activate_prim_and_children(path)
    return prim


class StageReference:
    """One revocable stage reference shared by all shapes in a geometry import."""

    __slots__ = ("_ref",)

    def __init__(self, stage):
        self._ref = weakref.ref(stage)

    def get(self):
        if self._ref is None:
            raise ValueError("This geometry import is no longer active")
        stage = self._ref()
        if stage is None or stage is not og.require_simulator().stage:
            raise ValueError("Cannot use imported geometry from a different stage")
        return stage

    def clear(self):
        self._ref = None


class UsdProperties:
    """Stateless editing API. Callers decide when and how to resolve the current prim."""

    if TYPE_CHECKING:
        # Both EntityEdits and BasePrim provide these members to cooperative mixins.
        def __init__(self, *, relative_prim_path: str = ..., name: str = ..., load_config: dict | None = ...): ...
        def _post_load(self) -> None: ...
        def _initialize(self) -> None: ...
        def remove(self) -> None: ...

        @property
        def prim(self) -> Usd.Prim | None: ...

        @property
        def prim_path(self) -> str: ...

        @property
        def name(self) -> str: ...

        @property
        def scene(self) -> Scene | None: ...

        @property
        def initialized(self) -> bool: ...

    @property
    def _stage_path(self):
        """Path used by operations that look up the current simulator stage."""
        return self.prim_path

    @property
    def property_names(self):
        return set(require_prim(self.prim).GetPropertyNames())

    @property
    def visible(self):
        imageable = lazy.pxr.UsdGeom.Imageable(require_prim(self.prim))
        return imageable.ComputeVisibility(lazy.pxr.Usd.TimeCode.Default()) != lazy.pxr.UsdGeom.Tokens.invisible

    @visible.setter
    def visible(self, visible):
        set_prim_visibility(require_prim(self.prim), visible)

    def is_valid(self):
        return is_prim_path_valid(self.prim_path)

    def is_attribute_valid(self, attr):
        return require_prim(self.prim).GetAttribute(attr).IsValid()

    def get_attribute(self, attr):
        """Return the authored value or None for an absent attribute."""
        return get_prim_attribute(require_prim(self.prim), attr)

    def set_attribute(self, attr, val):
        """Create a missing attribute using the value's USD type before writing it."""
        set_prim_attribute(require_prim(self.prim), attr, val)

    def create_attribute(self, attr, val):
        """Declare an attribute using the type of val without authoring its value."""
        with og.require_simulator().editing_usd():
            require_prim(self.prim).CreateAttribute(attr, get_sdf_value_type_name(val))

    def get_property(self, prop):
        return require_prim(self.prim).GetProperty(prop).Get()

    def set_property(self, prop, val):
        require_prim(self.prim).GetProperty(prop).Set(val)

    def get_custom_data(self):
        return require_prim(self.prim).GetCustomData()
