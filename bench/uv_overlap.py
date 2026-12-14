"""UV overlap check: rasterize UV triangles (dense barycentric samples) at N^2 and count texels claimed by
faces whose 3D positions are far apart (= two surfaces share texture). usage: uv_overlap.py a.glb ..."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import load
N = 1024
for f in sys.argv[1:]:
    V, F, UV, tex = load(f)
    uv = UV[F]; P = V[F]; ext = np.ptp(V, 0).max()
    a2 = 0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
    owner = np.full(N * N, -1, np.int64); conflict = np.zeros(N * N, bool); cover = np.zeros(N * N, bool)
    for a in np.linspace(0.02, 0.96, 9):
        for b in np.linspace(0.02, 0.96 - a, max(1, int(9 * (1 - a)))):
            q = uv[:, 0] + a * (uv[:, 1] - uv[:, 0]) + b * (uv[:, 2] - uv[:, 0])
            p = P[:, 0] + a * (P[:, 1] - P[:, 0]) + b * (P[:, 2] - P[:, 0])
            pix = np.clip((q[:, 1] * (N - 1)).astype(int), 0, N - 1) * N + np.clip((q[:, 0] * (N - 1)).astype(int), 0, N - 1)
            prev = owner[pix]
            far = (prev >= 0) & (np.linalg.norm(P[np.maximum(prev, 0)].mean(1) - p, axis=1) > 0.03 * ext)
            conflict[pix[far]] = True
            owner[pix] = np.arange(len(F)); cover[pix] = True
    print(f"{os.path.basename(f)[:40]:42} faces {len(F):7d}  uv area sum {a2.sum():.3f}  "
          f"covered {cover.mean():.3f}  texels shared by far-apart surfaces {conflict.sum() / max(cover.sum(), 1) * 100:.2f}%")
