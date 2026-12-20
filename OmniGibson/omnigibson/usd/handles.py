"""Concrete Prim classes for rendering, standalone archives and explicit USD edits."""

import weakref

from omnigibson.usd.cloth import ClothAPI
from omnigibson.usd.geometry import GeometryAPI, ImportedMesh, detach_mesh_import
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.usd.transform import TransformAPI


class XFormPrim(TransformAPI, BasePrim):
    """USD prim implementing the TransformAPI interface."""

    def _adopt_transform(self, scene, prim, original_scale):
        """Publish previously imported data without reauthoring the transform."""
        assert not self._loaded
        self._scene = scene
        self._prim = prim
        self._loaded = True
        self.original_scale = original_scale


class GeomPrim(GeometryAPI, XFormPrim):
    """Editable USD geometry for explicit access and rendering backends."""

    _import_ref: "weakref.ReferenceType[ImportedMesh] | None" = None

    def _detach(self):
        if self._import_ref is not None:
            detach_mesh_import(self._import_ref())
            self._import_ref = None
        super()._detach()


class ClothPrim(ClothAPI, GeomPrim):
    """Editable USD cloth with the original public type and archive format."""
