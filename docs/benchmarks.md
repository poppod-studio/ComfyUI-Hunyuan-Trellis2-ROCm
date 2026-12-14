# Benchmarks

All numbers are from one machine and one test image, so treat them as relative, not absolute.

- **Machine:** AMD RX 7800 XT 16 GB (gfx1101), Intel i5-13500, 32 GB DDR4-2400, Windows 11, ComfyUI Desktop (AMD),
  torch 2.9.1+rocm7.2.1, ComfyUI 0.45.0 and 0.48.0.
- **Input:** one image of a stylized cottage (generated with Google Gemini). Hunyuan3D 2.1 shape, 30 steps, octree
  384, decimated to ~145k faces. TRELLIS.2 texture: 12 steps, cfg 1, 2048² texture.
- **Method:** [`bench/run_bench.py`](../bench/run_bench.py) queues an API workflow, records when each node starts and
  ends over the ComfyUI websocket, polls free RAM/VRAM every 2 s and interrupts the run if free RAM drops below
  2 GiB. "Full" runs start from an empty cache (`/free`); variant runs re-execute only the nodes whose inputs changed.
  Raw results: [`bench/results/`](../bench/results/).

## End-to-end time

| # | ComfyUI | Configuration | Total | vs. baseline | Quality |
|---|---|---|---|---|---|
| 0 | 0.45 | baseline: encode 1024, CPU unwrap (`adaptive`) | **645 s** | – | reference |
| 1 | 0.45 | 1024 + GPU unwrap (`pec`) | ≈490 s¹ | −24 % | same as #0 |
| 2 | 0.48 | 1536 + `pec` | 816 s | +27 % | sharpest |
| 3 | 0.48 | 1536 + `pec` + INT8 attention | 567 s² | **−12 %** | same as #2 |
| 4 | 0.48 | 1536 + `pec` + `spark-attn` | 574 s | −11 % | colours drift slightly, flatter roof tiles |
| 5 | 0.48 | 1536 + `pec` + `spark-attn` + INT8 | ≈549 s¹ | −15 % | as #4 |
| 6 | 0.48 | 1024 + `pec` + `spark-attn` | 398 s | −38 % | roof turns light blue: preview only |
| P1 | 0.48 | **preset `fast`** (1024 + `pec` + INT8), this repo's workflow | **447 s** | **−31 %** | as #1 |
| P2 | 0.48 | **preset `quality`** (1536 + `pec` + INT8), this repo's workflow | **≈620 s**³ | −4 % | as #3: sharpest |

¹ Sum of per-node times from a full run plus the measured time of the changed nodes.
² Run G: INT8 on both the Hunyuan and TRELLIS.2 models; INT8 did not speed up Hunyuan, so this equals TRELLIS-only INT8.
³ Run right after P1 with the Hunyuan stage cached: 329 s measured + 291 s for the cached nodes as timed in P1.
P1 and P2 include model loading (~45 s); P1's texture sampling at 1024 took 43 s with INT8 vs 78 s dense.
The two presets side by side: [presets_fast_vs_quality.jpg](images/presets_fast_vs_quality.jpg).

## Where the time goes (seconds per node)

| Step | 0.45 baseline (1024) | 1536 | 1536 + INT8 | 1536 + spark | 1536 + spark + INT8 | 1024 + spark |
|---|---|---|---|---|---|---|
| Hunyuan sampling (30 steps) | 48 | 50 | 53 | 48 | – | 49 |
| Hunyuan VAE decode | 113 | 113 | 115 | 114 | – | 114 |
| `VoxelToMesh` (CPU) | 81 | 80 | 81 | 78 | – | 82 |
| **`Trellis2EncodeMesh`** (dual grid + encoder) | 42 | 85 | 96 | 85 | – | 38 |
| **TRELLIS.2 texture sampling** (12 steps) | 87 | **329** | **121** | **114** | **90** | 47 |
| UV unwrap | **202** (`adaptive`) | 61 | 57 | 42 | – | 48 |
| Bake | 8 | 18 | 16 | 18 | 14 | 7 |

Encode breakdown on the 145k-face mesh: dual grid 32 s → 4.9 M voxels → 18.6k latent tokens at 1024;
75 s → 11.0 M voxels → 42.7k tokens at 1536. The encoder itself takes 10–13 s.

Lowest free RAM during a full 1536 run: 7.7 GB (of 32 GB). During one run a local LLM (Ollama, 12B) loaded at the same
time and free RAM fell to 2.9 GB, so do not share the machine during a run.

## Unwrap and decimation (0.45, cached upstream)

| UV unwrap | Faces | Unwrap | Bake | Result |
|---|---|---|---|---|
| `adaptive` (CPU) | 145k | 202 s | 8 s | reference |
| `pec` (GPU) | 145k | 48 s | 8 s | same |
| `adaptive` | 40k | 69 s | 8 s | same (lighter mesh) |
| `pec` | 40k | 40 s | 7 s | same (lighter mesh) |

UV overlap between distant surfaces (texels shared by surfaces >3 % of the model size apart), from
[`bench/uv_overlap.py`](../bench/uv_overlap.py): 0.08–0.30 % for all four.

## Images

| | |
|---|---|
| Before / after (two-shape bake vs. one pass) | [before_after.png](images/before_after.png) |
| 1024 vs. 1536 | [res_1024_vs_1536.jpg](images/res_1024_vs_1536.jpg) |
| Attention at 1536: dense / INT8 / spark / spark + INT8 | [attention_1536.jpg](images/attention_1536.jpg) |
| spark at 1024 (colour drift) | [spark_1024_color_drift.jpg](images/spark_1024_color_drift.jpg) |

Note: Hunyuan's shape differs slightly between ComfyUI 0.45 and 0.48 with the same seed, so compare images within one version.

## Reproduce

```bash
pip install websocket-client numpy pillow
export COMFY=127.0.0.1:8188
python bench/run_bench.py example_workflows/api/hunyuan21_trellis2_texture_quality.json my_run bench/patches/input_house.json
python bench/render_tex.py compare.png output/3d/*.glb
```

A patch file overrides node inputs by node id (`{"16": {"resolution": "1536"}}`), adds nodes (`{"36": {"class_type": ...}}`)
or removes them (`{"19": null}`). The patches used for the tables are in [`bench/patches/`](../bench/patches/); those
were applied to [`bench/dev_onepass_api.json`](../bench/dev_onepass_api.json), the development workflow (0.45-era node
layout, encoder file under its old name `trellis_2_shape_enc_fp16.safetensors`) that the example workflows were made from.
