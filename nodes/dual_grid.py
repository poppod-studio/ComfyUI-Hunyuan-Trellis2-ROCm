"""Pure-PyTorch port of TRELLIS.2 o-voxel `mesh_to_flexible_dual_grid` (CPU C++ original:
microsoft/TRELLIS.2 o-voxel/src/convert/flexible_dual_grid.cpp). Works in grid units (voxel size 1).

Input vertices must already be inside [0, res) (the caller maps the [-0.5, 0.5] cube to it).
Returns (voxel_indices [N,3] int64, dual_vertices [N,3] float in grid units, intersected [N,3] bool).
"""
import torch


def _keys(xyz, res):
    return (xyz[:, 0] * res + xyz[:, 1]) * res + xyz[:, 2]


def _expand_ranges(lo, hi):
    """For per-row integer ranges [lo, hi] (inclusive, may be empty) return (row_index, value)."""
    n = (hi - lo + 1).clamp_min(0)
    rows = torch.repeat_interleave(torch.arange(lo.shape[0], device=lo.device), n)
    if rows.numel() == 0:
        return rows, rows
    start = torch.cumsum(n, 0) - n
    offs = torch.arange(rows.numel(), device=lo.device) - start[rows]
    return rows, lo[rows] + offs


def _plane_quadrics(tri):
    """tri [T,3,3] -> 4x4 plane quadric per triangle [T,4,4] (float64), normals [T,3]."""
    e0 = tri[:, 1] - tri[:, 0]
    e1 = tri[:, 2] - tri[:, 1]
    n = torch.linalg.cross(e0, e1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-30)
    plane = torch.cat([n, -(n * tri[:, 0]).sum(1, keepdim=True)], 1)
    return plane[:, :, None] * plane[:, None, :], n


def _intersections(tri, res, chunk=20000):
    """Edge/surface crossings along the 3 axes, yielded per chunk as
    (voxel_xyz [M,3], point [M,3], tri_id [M] (global), flag_axis [M], is_corner0 [M])."""
    T = tri.shape[0]
    for ax2 in range(3):
        ax0, ax1 = (ax2 + 1) % 3, (ax2 + 2) % 3
        for s in range(0, T, chunk):
            out = []
            t = tri[s:s + chunk]
            a = t[:, :, ax0]
            b = t[:, :, ax1]
            c = t[:, :, ax2]
            # candidate grid lines strictly above the min and up to the max (scan-line convention)
            g0_lo = torch.floor(a.min(1).values).long() + 1
            g0_hi = torch.floor(a.max(1).values).long()
            g1_lo = torch.floor(b.min(1).values).long() + 1
            g1_hi = torch.floor(b.max(1).values).long()
            g0_lo = g0_lo.clamp(1, res - 1); g0_hi = g0_hi.clamp(max=res - 1)
            g1_lo = g1_lo.clamp(1, res - 1); g1_hi = g1_hi.clamp(max=res - 1)
            r0, g0 = _expand_ranges(g0_lo, g0_hi)
            if r0.numel() == 0:
                continue
            # expand the second dimension per (tri, g0)
            r1, g1 = _expand_ranges(g1_lo[r0], g1_hi[r0])
            if r1.numel() == 0:
                continue
            ti = r0[r1]
            g0 = g0[r1].double()
            g1 = g1.double()
            ax, bx, cx = a[ti], b[ti], c[ti]
            # barycentric in the (ax0, ax1) plane
            d = (bx[:, 1] - bx[:, 2]) * (ax[:, 0] - ax[:, 2]) + (ax[:, 2] - ax[:, 1]) * (bx[:, 0] - bx[:, 2])
            ok = d.abs() > 1e-12
            ds = torch.where(ok, d, torch.ones_like(d))
            l0 = ((bx[:, 1] - bx[:, 2]) * (g0 - ax[:, 2]) + (ax[:, 2] - ax[:, 1]) * (g1 - bx[:, 2])) / ds
            l1 = ((bx[:, 2] - bx[:, 0]) * (g0 - ax[:, 2]) + (ax[:, 0] - ax[:, 2]) * (g1 - bx[:, 2])) / ds
            l2 = 1 - l0 - l1
            inside = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            if not inside.any():
                continue
            z = l0 * cx[:, 0] + l1 * cx[:, 1] + l2 * cx[:, 2]
            zi = torch.floor(z).long()
            inside &= (zi >= 0) & (zi < res)
            g0, g1, z, zi, ti = g0[inside], g1[inside], z[inside], zi[inside], ti[inside]
            gi0 = g0.long() - 1
            gi1 = g1.long() - 1
            pt = torch.zeros(g0.shape[0], 3, dtype=torch.float64, device=tri.device)
            pt[:, ax0], pt[:, ax1], pt[:, ax2] = g0, g1, z
            for dx in (0, 1):
                for dy in (0, 1):
                    vx = torch.zeros(g0.shape[0], 3, dtype=torch.long, device=tri.device)
                    vx[:, ax0], vx[:, ax1], vx[:, ax2] = gi0 + dx, gi1 + dy, zi
                    out.append((vx, pt, ti + s, torch.full_like(ti, ax2), torch.full_like(ti, int(dx == 0 and dy == 0), dtype=torch.bool)))
            if out:
                yield [torch.cat(x) for x in zip(*out)]


def _face_overlap(tri, n, Qt, voxel_keys_sorted, res, qefs, chunk=8000):
    """Add each triangle's plane quadric to every existing voxel it overlaps (box/triangle SAT, as in face_qef)."""
    T = tri.shape[0]
    for s in range(0, T, chunk):
        t = tri[s:s + chunk]; nn_ = n[s:s + chunk]
        lo = torch.floor(t.min(1).values).long().clamp(0, res)
        hi = (torch.floor(t.max(1).values).long() + 1).clamp(0, res)          # exclusive
        ext = (hi - lo).clamp_min(0)
        cnt = ext[:, 0] * ext[:, 1] * ext[:, 2]
        rows = torch.repeat_interleave(torch.arange(t.shape[0], device=t.device), cnt)
        if rows.numel() == 0:
            continue
        start = torch.cumsum(cnt, 0) - cnt
        k = torch.arange(rows.numel(), device=t.device) - start[rows]
        ex = ext[rows]
        x = lo[rows, 0] + k // (ex[:, 1] * ex[:, 2])
        y = lo[rows, 1] + (k // ex[:, 2]) % ex[:, 1]
        z = lo[rows, 2] + k % ex[:, 2]
        p = torch.stack([x, y, z], 1).double()
        v0, v1, v2 = t[rows, 0], t[rows, 1], t[rows, 2]
        nr = nn_[rows]
        e0, e1, e2 = v1 - v0, v2 - v1, v0 - v2
        c = (nr > 0).double()                       # voxel size 1
        d1 = (nr * (c - v0)).sum(1)
        d2 = (nr * (1 - c - v0)).sum(1)
        ndp = (nr * p).sum(1)
        keep = ((ndp + d1) * (ndp + d2)) <= 0
        for (i, j, nax) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):     # XY, YZ, ZX projections
            mul = torch.where(nr[:, nax] < 0, -1.0, 1.0).double()
            for e, v in ((e0, v0), (e1, v1), (e2, v2)):
                ne_i = -mul * e[:, j]
                ne_j = mul * e[:, i]
                dd = -(ne_i * v[:, i] + ne_j * v[:, j]) + ne_i.clamp_min(0) + ne_j.clamp_min(0)
                keep &= (ne_i * p[:, i] + ne_j * p[:, j] + dd) >= 0
        if not keep.any():
            continue
        key = _keys(torch.stack([x, y, z], 1)[keep], res)
        pos = torch.searchsorted(voxel_keys_sorted, key).clamp_max(voxel_keys_sorted.numel() - 1)
        hit = voxel_keys_sorted[pos] == key
        qefs.index_add_(0, pos[hit], Qt[(rows[keep] + s)[hit]].reshape(-1, 16))


def _boundary_qef(verts, faces, voxel_keys_sorted, res, weight, qefs):
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(1).values
    ue, cnt = torch.unique(e, dim=0, return_counts=True)
    be = ue[cnt == 1]
    if be.numel() == 0:
        return 0
    a, b = verts[be[:, 0]], verts[be[:, 1]]
    d = b - a
    L = d.norm(dim=1)
    ok = L > 1e-6
    a, b, d, L = a[ok], b[ok], d[ok], L[ok]
    dirn = d / L[:, None]
    A = torch.eye(3, dtype=torch.float64)[None] - dirn[:, :, None] * dirn[:, None, :]
    bv = -(A @ a[:, :, None])[:, :, 0]
    cc = (a[:, None, :] @ A @ a[:, :, None])[:, 0, 0]
    Q = torch.zeros(a.shape[0], 4, 4, dtype=torch.float64)
    Q[:, :3, :3] = A; Q[:, :3, 3] = bv; Q[:, 3, :3] = bv; Q[:, 3, 3] = cc
    # voxels crossed by each segment: dense sampling (stand-in for the DDA walk)
    steps = (L * 4).ceil().long() + 1
    seg, k = _expand_ranges(torch.zeros_like(steps), steps - 1)
    t = k.double() / (steps[seg] - 1).clamp_min(1).double()
    pts = a[seg] + t[:, None] * d[seg]
    vx = torch.floor(pts).long()
    inb = ((vx >= 0) & (vx < res)).all(1)
    seg, vx = seg[inb], vx[inb]
    key = _keys(vx, res)
    pair = torch.unique(torch.stack([seg, key], 1), dim=0)
    pos = torch.searchsorted(voxel_keys_sorted, pair[:, 1]).clamp_max(voxel_keys_sorted.numel() - 1)
    hit = voxel_keys_sorted[pos] == pair[:, 1]
    qefs.index_add_(0, pos[hit], weight * Q[pair[hit, 0]].reshape(-1, 16))
    return int(be.shape[0])


def _solve_box_qef(Q, lo):
    """Minimize p^T Q p (p=[x,1]) inside the unit box [lo, lo+1]; mirrors the C++ enumeration."""
    hi = lo + 1
    A = Q[:, :3, :3]
    b = -Q[:, :3, 3]
    v = torch.linalg.solve(A, b[:, :, None])[:, :, 0]
    inside = ((v >= lo - 1e-9) & (v <= hi + 1e-9)).all(1)
    out = v.clone()
    bad = (~inside).nonzero()[:, 0]
    if bad.numel() == 0:
        return out
    Qb, lob, hib = Q[bad], lo[bad], hi[bad]
    M = Qb.shape[0]
    best = torch.full((M,), float("inf"), dtype=torch.float64)
    bestp = torch.zeros(M, 3, dtype=torch.float64)

    def consider(p, valid):
        ph = torch.cat([p, torch.ones(M, 1, dtype=torch.float64)], 1)
        err = (ph[:, None, :] @ Qb @ ph[:, :, None])[:, 0, 0]
        better = valid & (err < best)
        best[better] = err[better]
        bestp[better] = p[better]

    for f in range(3):                                   # one coordinate fixed to a face
        a1, a2 = (f + 1) % 3, (f + 2) % 3
        A2 = Qb[:, [a1, a2]][:, :, [a1, a2]]
        B2 = Qb[:, [a1, a2]][:, :, [f, 3]]
        for bound in (lob, hib):
            q = torch.stack([bound[:, f], torch.ones(M, dtype=torch.float64)], 1)
            rhs = -(B2 @ q[:, :, None])
            try:
                x = torch.linalg.solve(A2, rhs)[:, :, 0]
            except RuntimeError:
                x = (torch.linalg.pinv(A2) @ rhs)[:, :, 0]
            p = torch.zeros(M, 3, dtype=torch.float64)
            p[:, f] = bound[:, f]; p[:, a1] = x[:, 0]; p[:, a2] = x[:, 1]
            valid = (x[:, 0] >= lob[:, a1]) & (x[:, 0] <= hib[:, a1]) & (x[:, 1] >= lob[:, a2]) & (x[:, 1] <= hib[:, a2])
            consider(p, valid)
    for f in range(3):                                   # one coordinate free (an edge of the box)
        a1, a2 = (f + 1) % 3, (f + 2) % 3
        a = Qb[:, f, f]
        for c1 in (lob, hib):
            for c2 in (lob, hib):
                x = -(Qb[:, f, a1] * c1[:, a1] + Qb[:, f, a2] * c2[:, a2] + Qb[:, f, 3]) / torch.where(a.abs() > 1e-30, a, torch.ones_like(a))
                p = torch.zeros(M, 3, dtype=torch.float64)
                p[:, f] = x; p[:, a1] = c1[:, a1]; p[:, a2] = c2[:, a2]
                valid = (a.abs() > 1e-30) & (x >= lob[:, f]) & (x <= hib[:, f])
                consider(p, valid)
    for cx in (lob, hib):                                # corners
        for cy in (lob, hib):
            for cz in (lob, hib):
                p = torch.stack([cx[:, 0], cy[:, 1], cz[:, 2]], 1)
                consider(p, torch.ones(M, dtype=torch.bool))
    out[bad] = bestp
    return out


@torch.no_grad()
def mesh_to_flexible_dual_grid(verts, faces, res, face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, log=None):
    """verts: [V,3] float in grid units within [0,res); faces: [F,3] long. All work on CPU in float64."""
    verts = verts.detach().double().cpu()
    faces = faces.detach().long().cpu()
    tri = verts[faces]
    tri = tri[(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1]).norm(dim=1) > 1e-12)]
    Qt, n = _plane_quadrics(tri)

    # pass 1: which voxels exist
    keys = [torch.unique(_keys(rec[0], res)) for rec in _intersections(tri, res)]
    if not keys:
        raise ValueError("mesh produced no voxel crossings (empty or degenerate mesh?)")
    ukeys = torch.unique(torch.cat(keys))                         # sorted
    del keys
    N = ukeys.numel()
    means = torch.zeros(N, 3, dtype=torch.float64)
    cnt = torch.zeros(N, dtype=torch.float64)
    qefs = torch.zeros(N, 16, dtype=torch.float64)
    inter = torch.zeros(N, 3, dtype=torch.bool)
    # pass 2: accumulate crossings chunk by chunk
    for vx, pt, ti, fax, corner0 in _intersections(tri, res):
        ids = torch.searchsorted(ukeys, _keys(vx, res))
        means.index_add_(0, ids, pt)
        cnt.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float64))
        qefs.index_add_(0, ids, Qt[ti].reshape(-1, 16))
        inter[ids[corner0], fax[corner0]] = True
    if log: log(f"dual grid: {tri.shape[0]} tris -> {N} voxels")

    if face_weight > 0:
        _face_overlap(tri, n, Qt, ukeys, res, qefs)
    nb = 0
    if boundary_weight > 0:
        nb = _boundary_qef(verts, faces, ukeys, res, boundary_weight, qefs)
    if log: log(f"dual grid: boundary edges {nb}")

    Q = qefs.reshape(N, 4, 4)
    if regularization_weight > 0:
        p = means / cnt[:, None]
        Qr = torch.zeros(N, 4, 4, dtype=torch.float64)
        Qr[:, :3, :3] = torch.eye(3, dtype=torch.float64)
        Qr[:, :3, 3] = -p; Qr[:, 3, :3] = -p
        Qr[:, 3, 3] = (p * p).sum(1)
        Q = Q + (regularization_weight * cnt)[:, None, None] * Qr
    xyz = torch.stack([ukeys // (res * res), (ukeys // res) % res, ukeys % res], 1)
    dual = _solve_box_qef(Q, xyz.double())
    return xyz, dual, inter
