"""Compare independent collision data with Trimesh on the authored USD geometry."""

import numpy as np
from pxr import Usd, UsdGeom
import trimesh

from og_newton_runtime.geometry import CollisionGeometryPool


def author(stage, path, vertices, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    assert mesh
    mesh.CreatePointsAttr().Set(np.asarray(vertices, dtype=np.float32))
    mesh.CreateFaceVertexCountsAttr().Set([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr().Set(np.asarray(faces, dtype=np.int32).flatten())
    return mesh


def test_import_and_edit():
    stage = Usd.Stage.CreateInMemory()
    assert stage
    box = trimesh.creation.box([1, 2, 3])
    mesh = author(stage, "/a", box.vertices, box.faces)
    other = author(stage, "/b", box.vertices, box.faces)
    pool = CollisionGeometryPool()
    local = pool.read(mesh.GetPrim())
    assert local is not None and local is pool.read(other.GetPrim())
    assert local.matches(other.GetPrim())
    v, f = local.source.arrays()
    assert not v.flags.writeable and not f.flags.writeable
    np.testing.assert_array_equal(v, box.vertices)
    np.testing.assert_array_equal(f, box.faces)
    center = local.center_mass()
    center[:] = 7
    assert local.center_mass().tobytes() == np.asarray(box.center_mass).tobytes()
    mesh.GetPointsAttr().Set(v * 2)
    assert not local.matches(mesh.GetPrim())
    edited = pool.read(mesh.GetPrim())
    assert edited is not None and edited.volume == 8 * local.volume
    assert local.matches(other.GetPrim())
    mesh.GetPointsAttr().Set(v.copy())
    mesh.GetFaceVertexIndicesAttr().Set(f[::-1].copy().flatten())
    assert not local.matches(mesh.GetPrim())
    mesh.GetFaceVertexIndicesAttr().Set(f.copy().flatten())
    mesh.GetFaceVertexCountsAttr().Set([4] * 9)
    assert not local.matches(mesh.GetPrim()) and pool.read(mesh.GetPrim()) is None
    mesh.GetFaceVertexCountsAttr().Set([3] * len(f))
    assert pool.read(mesh.GetPrim()) is local
    assert CollisionGeometryPool(max_entries=0).read(mesh.GetPrim()) is None
    assert CollisionGeometryPool(max_bytes=local.size - 1).read(mesh.GetPrim()) is None
    exact = CollisionGeometryPool(max_entries=1, max_bytes=local.size)
    assert exact.read(mesh.GetPrim()) is exact.read(other.GetPrim())
    mesh.GetPointsAttr().Set(v * 2)
    assert exact.read(mesh.GetPrim()) is None


def test_world_volume_after_merging_vertices():
    stage = Usd.Stage.CreateInMemory()
    assert stage
    shape = trimesh.creation.icosphere(subdivisions=1, radius=0.58)
    # Split every seam. The public buffers must retain every point, while volume
    # depends on the processed, welded mesh.
    v = np.asarray(shape.triangles, dtype=np.float32).reshape(-1, 3)
    f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
    p = author(stage, "/seams", v, f).GetPrim()
    data = CollisionGeometryPool().read(p)
    assert data is not None
    assert data.source.arrays()[0].tobytes() == v.tobytes()
    assert len(data.vertices) == len(shape.vertices) * 3 * 8
    rng = np.random.default_rng(76)
    transforms = [np.eye(4), np.diag([1.0, -1.0, 1.0, 1.0]), np.diag([1.0, 1.0 + 1e-9, 1.0, 1.0])]
    for _ in range(40):
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3] = rng.normal(size=(3, 4))
        matrix[:3, 3] *= 1e3
        transforms.append(matrix)
    for transform in transforms:
        reference = trimesh.Trimesh(vertices=v, faces=f).apply_transform(transform)
        assert reference.is_volume
        assert np.float64(data.world_volume(transform)).tobytes() == np.float64(reference.volume).tobytes()
    assert data.world_volume(np.diag([1.0, 1.0, 0.0, 1.0])) is None


def test_unsupported_mesh_returns_to_legacy_reader():
    stage = Usd.Stage.CreateInMemory()
    assert stage
    pool = CollisionGeometryPool()
    cube = UsdGeom.Cube.Define(stage, "/cube")
    missing = UsdGeom.Mesh.Define(stage, "/missing")
    assert cube and missing
    assert pool.read(cube.GetPrim()) is None
    assert pool.read(missing.GetPrim()) is None
    box = trimesh.creation.box()
    v, f = np.array(box.vertices), np.array(box.faces)
    for i, bad in enumerate([f[:-1], f[:, ::-1], f - 1, f + 1, f * 0]):
        assert pool.read(author(stage, f"/bad{i}", v, bad).GetPrim()) is None
    v[0, 1] = np.nan
    assert pool.read(author(stage, "/nan", v, f).GetPrim()) is None
