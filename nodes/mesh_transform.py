"""AlignMeshToReference: fit one mesh onto another's frame.
Coarse search (48 signed axis permutations x yaw steps about +Y) + similarity ICP (rotation, uniform scale, translation).
ApplyMeshTransform applies or undoes a MESH_TRANSFORM (from AlignMeshToReference or Trellis2EncodeMesh)."""
import copy
import itertools
import logging
import math

import torch
from comfy_api.latest import IO

MeshTransform = IO.Custom("MESH_TRANSFORM")

def _items(x):
    if x is None:
        return None
    return list(x) if isinstance(x, list) else [x[i] for i in range(x.shape[0])]


def _axis_transforms(allow_reflection: bool):
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = torch.zeros(3, 3, dtype=torch.float64)
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if allow_reflection or torch.det(M) > 0:
                out.append(M)
    return out


def _rot_y(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64)


def _surface_points(v, f, n, gen):
    """Area-weighted random points on the triangles (robust to uneven vertex density)."""
    if f is None or f.numel() == 0:
        idx = torch.randint(0, v.shape[0], (n,), generator=gen)
        return v[idx]
    f = f.long()
    if f.shape[0] > 2_000_000:  # keep memory sane on huge meshes
        f = f[torch.randperm(f.shape[0], generator=gen)[:2_000_000]]
    tri = v[f]
    area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1)
    idx = torch.multinomial(area.float() + 1e-12, n, replacement=True, generator=gen)
    a = torch.rand(n, 1, generator=gen, dtype=v.dtype)
    b = torch.rand(n, 1, generator=gen, dtype=v.dtype)
    m = (a + b) > 1
    a[m], b[m] = 1 - a[m], 1 - b[m]
    t = tri[idx]
    return t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])


def _norm_params(p):
    c = p.mean(0)
    r = (p - c).norm(dim=1).pow(2).mean().sqrt().clamp_min(1e-12)
    return c, r


def _nn_dist(x, y, chunk=4096):
    out = []
    for s in range(0, x.shape[0], chunk):
        d, i = torch.cdist(x[s:s + chunk], y).min(dim=1)
        out.append((d, i))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def _chamfer(x, y):
    return (_nn_dist(x, y)[0].mean() + _nn_dist(y, x)[0].mean()).item()


def _umeyama(X, Y):
    """Similarity transform (s, R, t) minimizing |s R X + t - Y| (proper rotation). Done on CPU in float64."""
    X, Y = X.double().cpu(), Y.double().cpu()
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    Sig = Yc.T @ Xc / X.shape[0]
    U, D, Vt = torch.linalg.svd(Sig)
    S = torch.eye(3, dtype=torch.float64)
    if torch.det(U) * torch.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_x = Xc.pow(2).sum(1).mean()
    s = (D * S.diagonal()).sum() / var_x.clamp_min(1e-12)
    t = my - s * (R @ mx)
    return s, R, t


class AlignMeshToReference(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AlignMeshToReference",
            display_name="Align Mesh To Reference",
            category="3d/mesh",
            description=("Move/rotate/scale `mesh` so it overlaps `reference` (e.g. a canonical Hunyuan3D shape onto a "
                         "camera-aligned Pixal3D/TRELLIS.2 shape). Coarse search over axis permutations x yaw about +Y, "
                         "then similarity ICP."),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Mesh.Input("reference"),
                IO.Combo.Input("orientation", options=["auto_yaw", "auto_yaw_no_mirror", "auto_48", "none"],
                               default="auto_yaw",
                               tooltip="auto_yaw: 48 axis permutations (incl. mirror) x yaw steps about +Y, then ICP. "
                                       "auto_48: axis-aligned only. none: ICP from identity."),
                IO.Float.Input("yaw_step", default=5.0, min=1.0, max=90.0, step=1.0,
                               tooltip="Yaw search step in degrees for auto_yaw."),
                IO.Int.Input("icp_iters", default=40, min=0, max=500,
                             tooltip="Similarity-ICP refinement iterations (0 = coarse only)."),
                IO.Int.Input("samples", default=6000, min=500, max=50000, step=500,
                             tooltip="Surface points per mesh for the search/ICP."),
            ],
            outputs=[IO.Mesh.Output("mesh"), IO.String.Output("info"), MeshTransform.Output("transform")],
        )

    @classmethod
    def execute(cls, mesh, reference, orientation, yaw_step, icp_iters, samples) -> IO.NodeOutput:
        transforms = []
        gen = torch.Generator().manual_seed(0)
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        rv = _items(reference.vertices)[0].detach().double().cpu()
        rf = _items(reference.faces)[0]
        rf = None if rf is None else rf.detach().cpu()
        ref_p = _surface_points(rv, rf, samples, gen)
        rc, rr = _norm_params(ref_p)
        ref_n = ((ref_p - rc) / rr).float().to(dev)
        ref_coarse = ref_n[: min(2500, samples)]

        new_v, new_f, info = [], [], []
        for v, f in zip(_items(mesh.vertices), _items(mesh.faces)):
            vdev, vdt = v.device, v.dtype
            src = v.detach().double().cpu()
            fc = None if f is None else f.detach().cpu()
            src_p = _surface_points(src, fc, samples, gen)
            sc, sr = _norm_params(src_p)
            src_n = (src_p - sc) / sr  # float64 cpu
            src_coarse = src_n[: min(2500, samples)].float().to(dev)

            # coarse candidates: matrices A applied to normalized src
            cands = []
            if orientation == "none":
                cands = [torch.eye(3, dtype=torch.float64)]
            else:
                bases = _axis_transforms(orientation in ("auto_yaw", "auto_48"))
                yaws = [0.0] if orientation == "auto_48" else [i * yaw_step for i in range(int(round(360 / yaw_step)))]
                for B in bases:
                    for y in yaws:
                        cands.append(_rot_y(y) @ B)
                # dedupe (yaw-of-base duplicates)
                uniq, seen = [], set()
                for A in cands:
                    k = tuple(torch.round(A * 1e4).long().flatten().tolist())
                    if k not in seen:
                        seen.add(k)
                        uniq.append(A)
                cands = uniq
            scores = []
            with torch.no_grad():
                for A in cands:
                    x = src_coarse @ A.float().to(dev).T
                    scores.append((_chamfer(x, ref_coarse), A))
            scores.sort(key=lambda z: z[0])

            # ICP-refine the best few coarse candidates, keep the best final fit
            best = None
            for coarse_score, A in scores[: (3 if orientation != "none" else 1)]:
                T_s, T_R, T_t = torch.tensor(1.0, dtype=torch.float64), A.clone(), torch.zeros(3, dtype=torch.float64)
                X = src_n.float().to(dev)
                for _ in range(icp_iters):
                    cur = (T_s * (T_R @ src_n.T).T + T_t).float().to(dev)
                    d, idx = _nn_dist(cur, ref_n)
                    keep = d <= torch.quantile(d, 0.9)
                    s2, R2, t2 = _umeyama(cur[keep], ref_n[idx[keep]])
                    T_s, T_R, T_t = s2 * T_s, R2 @ T_R, s2 * (R2 @ T_t) + t2
                cur = (T_s * (T_R @ src_n.T).T + T_t).float().to(dev)
                final = _chamfer(cur, ref_n)
                if best is None or final < best[0]:
                    best = (final, coarse_score, A, T_s, T_R, T_t)
            final, coarse_score, A, T_s, T_R, T_t = best
            # full map in original units: v' = rr * (T_s * T_R @ ((v - sc)/sr) + T_t) + rc
            out_v = rr * (T_s * ((src - sc) / sr) @ T_R.T + T_t) + rc
            # same map as v' = A v + b, kept so ApplyMeshTransform can undo it later
            A = (rr * T_s / sr) * T_R
            b = rr * T_t - A @ sc + rc
            transforms.append({"A": A.tolist(), "b": b.tolist()})
            mirrored = torch.det(T_R) < 0
            yaw_guess = math.degrees(math.atan2(T_R[0, 2].item(), T_R[2, 2].item()))
            info.append(f"candidates={len(cands)} coarse_best={coarse_score:.4f} (2nd {scores[1][0] if len(scores) > 1 else float('nan'):.4f}) "
                        f"final_chamfer={final:.4f} scale={float(T_s * rr / sr):.4f} mirrored={bool(mirrored)} yaw~{yaw_guess:.1f}deg "
                        f"R={[[round(x, 3) for x in row] for row in T_R.tolist()]}")
            new_v.append(out_v.to(device=vdev, dtype=vdt))
            if f is not None and mirrored:
                f = f[..., [0, 2, 1]]
            new_f.append(f)

        out = copy.copy(mesh)
        if isinstance(mesh.vertices, list):
            out.vertices, out.faces = new_v, new_f
        else:
            out.vertices, out.faces = torch.stack(new_v), torch.stack(new_f)
        for attr in ("normals", "tangents"):
            if getattr(out, attr, None) is not None:
                setattr(out, attr, None)
        msg = "\n".join(info)
        logging.info("[AlignMeshToReference] %s", msg.replace("\n", " | "))
        return IO.NodeOutput(out, msg, transforms)


class ApplyMeshTransform(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ApplyMeshTransform",
            display_name="Apply Mesh Transform",
            category="3d/mesh",
            description=("Apply (or undo) the transform from Align Mesh To Reference. With invert on, a mesh that was "
                         "aligned for baking goes back to its original pose and size; UVs and textures are kept."),
            inputs=[
                IO.Mesh.Input("mesh"),
                MeshTransform.Input("transform"),
                IO.Boolean.Input("invert", default=True, tooltip="On: undo the alignment. Off: apply it."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh, transform, invert) -> IO.NodeOutput:
        verts, faces = _items(mesh.vertices), _items(mesh.faces)
        new_v, new_f = [], []
        for i, (v, f) in enumerate(zip(verts, faces)):
            tr = transform[min(i, len(transform) - 1)]
            A = torch.tensor(tr["A"], dtype=torch.float64)
            b = torch.tensor(tr["b"], dtype=torch.float64)
            x = v.detach().double().cpu()
            y = (x - b) @ torch.linalg.inv(A).T if invert else x @ A.T + b
            new_v.append(y.to(device=v.device, dtype=v.dtype))
            if f is not None and torch.det(A) < 0:
                f = f[..., [0, 2, 1]]
            new_f.append(f)
        out = copy.copy(mesh)
        if isinstance(mesh.vertices, list):
            out.vertices, out.faces = new_v, new_f
        else:
            out.vertices, out.faces = torch.stack(new_v), torch.stack(new_f)
        for attr in ("normals", "tangents"):
            if getattr(out, attr, None) is not None:
                setattr(out, attr, None)
        return IO.NodeOutput(out)
