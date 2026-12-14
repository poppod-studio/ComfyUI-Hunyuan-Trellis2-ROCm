"""CPU tests for the pure-PyTorch flexible dual grid (nodes/dual_grid.py). Needs only torch + pytest:

    pip install torch pytest   # CPU torch is enough
    pytest -q tests

If TRELLIS.2's compiled o_voxel package is installed, the result is also compared voxel-for-voxel with it.
"""
import importlib.util
import math
import os

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dual_grid", os.path.join(HERE, "..", "nodes", "dual_grid.py"))
dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dg)


def icosphere(subdiv=3):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = [list(map(float, x)) for x in v]
    for _ in range(subdiv):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                cache[k] = len(v)
                v.append([(v[a][i] + v[b][i]) / 2 for i in range(3)])
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    V = torch.tensor(v, dtype=torch.float64)
    return V / V.norm(dim=1, keepdim=True), torch.tensor(f, dtype=torch.long)


def to_grid(V, res, radius=0.4):
    return (V * radius + 0.5) * res  # sphere of radius 0.4 inside the [-0.5, 0.5] cube, in grid units


@pytest.mark.parametrize("res", [32, 64])
def test_sphere_shell(res):
    V, F = icosphere(4)
    idx, dual, inter = dg.mesh_to_flexible_dual_grid(to_grid(V, res), F, res)
    assert idx.dtype == torch.int64 and idx.shape[1] == 3
    assert dual.shape == idx.shape and inter.shape == idx.shape and inter.dtype == torch.bool
    # unique voxels, all inside the grid
    assert torch.unique(idx, dim=0).shape[0] == idx.shape[0]
    assert (idx >= 0).all() and (idx < res).all()
    # each dual vertex lies in (or on the boundary of) its own voxel
    rel = dual - idx.double()
    assert ((rel >= -1e-6) & (rel <= 1 + 1e-6)).all()
    # the shell hugs the surface: dual vertices sit close to the sphere (grid units)
    r = (dual - res / 2).norm(dim=1)
    assert (r - 0.4 * res).abs().max() < 1.0
    # voxel count of a thin shell scales ~ with surface area: 4*pi*r^2 voxels, order of magnitude
    area = 4 * math.pi * (0.4 * res) ** 2
    assert 0.5 * area < idx.shape[0] < 4 * area
    # `intersected` flags the voxel's own 3 primal edges that cross the surface; voxels added only by a
    # neighbour's crossing have none, so expect a clear majority, not all
    assert inter.any(1).float().mean() > 0.5


def test_degenerate_triangles_are_ignored():
    V, F = icosphere(2)
    F2 = torch.cat([F, F[:5, [0, 0, 1]]])  # zero-area faces
    a = dg.mesh_to_flexible_dual_grid(to_grid(V, 32), F, 32)
    b = dg.mesh_to_flexible_dual_grid(to_grid(V, 32), F2, 32)
    assert torch.equal(a[0], b[0])


def test_empty_mesh_raises():
    V = torch.zeros(3, 3, dtype=torch.float64) + 0.25
    F = torch.tensor([[0, 1, 2]])
    with pytest.raises(ValueError):
        dg.mesh_to_flexible_dual_grid(V, F, 32)


def test_matches_o_voxel_if_installed():
    ovc = pytest.importorskip("o_voxel.convert")  # API: o-voxel/o_voxel/convert/flexible_dual_grid.py
    res = 64
    V, F = icosphere(4)
    idx, dual, inter = dg.mesh_to_flexible_dual_grid(to_grid(V, res), F, res)
    vz = (V * 0.4).float()
    ref = ovc.mesh_to_flexible_dual_grid(vz, F.int(), grid_size=res, aabb=[[-0.5] * 3, [0.5] * 3],
                                                face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2)
    ridx = ref[0].long()
    ours = set(map(tuple, idx.tolist()))
    theirs = set(map(tuple, ridx.tolist()))
    assert len(ours ^ theirs) <= 0.001 * len(theirs)
