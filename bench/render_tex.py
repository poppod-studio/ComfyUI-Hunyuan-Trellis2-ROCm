"""Render textured GLBs (base color, per-point UV sampling) from 4 yaw angles into one comparison PNG.
usage: render_tex.py out.png a.glb [b.glb ...]   (labels = file names)"""
import sys, os, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import load, rotY

def bary(n):
    pts = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    return np.array(pts)

def render(V, F, UV, tex, R, size=512, n=None):
    # enough samples per triangle to cover its pixels (sparse samples let back faces show through)
    if n is None:
        n = int(np.ceil(7 * np.sqrt(150000 / len(F)))) + 2
    P = V @ R.T; c = (P.max(0) + P.min(0)) / 2; P = P - c; P *= 0.92 / np.abs(P[:, :2]).max()
    tri = P[F]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    L = np.array([0.3, 0.5, 0.8]); L /= np.linalg.norm(L); lam = np.clip(np.abs(nrm @ L), 0, 1) * 0.35 + 0.65
    uvt = UV[F]; h, w, _ = tex.shape
    img = np.full((size, size, 3), 1.0); zb = np.full((size, size), -1e9)
    for a, b in bary(n):
        p = tri[:, 0] + a * (tri[:, 1] - tri[:, 0]) + b * (tri[:, 2] - tri[:, 0])
        uv = uvt[:, 0] + a * (uvt[:, 1] - uvt[:, 0]) + b * (uvt[:, 2] - uvt[:, 0])
        col = tex[np.clip((uv[:, 1] * (h - 1)).astype(int), 0, h - 1), np.clip((uv[:, 0] * (w - 1)).astype(int), 0, w - 1)] * lam[:, None]
        x = ((p[:, 0] + 1) / 2 * (size - 1)).astype(int); y = ((1 - (p[:, 1] + 1) / 2) * (size - 1)).astype(int); z = p[:, 2]
        o = np.argsort(z); x, y, z, col = x[o], y[o], z[o], col[o]
        upd = z > zb[y, x]; zb[y[upd], x[upd]] = z[upd]; img[y[upd], x[upd]] = col[upd]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

rows = []
for f in sys.argv[2:]:
    V, F, UV, tex = load(f)
    row = np.concatenate([render(V, F, UV, tex, rotY(a)) for a in (0, 90, 180, 270)], 1)
    im = Image.fromarray(row); ImageDraw.Draw(im).text((8, 8), os.path.basename(f).replace("bench_", "")[:60], fill=(0, 0, 0))
    rows.append(np.asarray(im)); print(os.path.basename(f), "F", len(F), "tex", tex.shape, flush=True)
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1]); print("saved", sys.argv[1])
