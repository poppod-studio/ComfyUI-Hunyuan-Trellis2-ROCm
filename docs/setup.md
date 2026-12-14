# Setup

## Requirements

- **ComfyUI 0.48.0 or newer** (tested on 0.45.0 and 0.48.0). The example workflows use the `Model Attention Backend`
  node from 0.48. On 0.45–0.47, delete that node and connect `UNETLoader` straight to the texture `KSampler`.
- A GPU that ComfyUI's native TRELLIS.2 nodes run on. Tested: **AMD RX 7800 XT 16 GB, Windows 11, ComfyUI Desktop
  (AMD build), torch 2.9.1+rocm7.2.1**. Nothing is AMD-specific, so NVIDIA should work too, but it has not been tested.
- System RAM: 32 GB tested. The lowest free RAM during a 1536 run was about 7.7 GB; the dual grid and Hunyuan's
  `VoxelToMesh` are the CPU-heavy steps.
- No extra Python packages. Nothing to compile.

## Install the nodes

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/poppod-studio/ComfyUI-Hunyuan-Trellis2-ROCm
```

ComfyUI Desktop on Windows keeps its install under
`%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\<name>\ComfyUI\custom_nodes`.

The startup log should show:

```
[rocm_linalg_fallback] active (HIP ...): solve, solve_ex, cholesky, ...   (only on ROCm builds)
... seconds: ...\custom_nodes\ComfyUI-Hunyuan-Trellis2-ROCm
```

## Download the models

| File | Folder (`ComfyUI/models/...`) | Download |
|---|---|---|
| `shape_enc_next_dc_f16c32_fp16.safetensors` (709 MB) | `vae/` | [microsoft/TRELLIS.2-4B › ckpts](https://huggingface.co/microsoft/TRELLIS.2-4B/resolve/main/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors) |
| `trellis_2_int8_convrot.safetensors` (5.3 GB) | `diffusion_models/` | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors) |
| `trellis_2_shape_vae_bf16.safetensors` (1.1 GB) | `vae/` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors) |
| `trellis_2_texture_vae_bf16.safetensors` (0.9 GB) | `vae/` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors) |
| `dino_v3_L_naf_fp32.safetensors` (1.2 GB) | `clip_vision/` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors) |
| `hunyuan_3d_v2.1.safetensors` (7.4 GB) | `checkpoints/` | [Comfy-Org/hunyuan3D_2.1_repackaged](https://huggingface.co/Comfy-Org/hunyuan3D_2.1_repackaged/resolve/main/hunyuan_3d_v2.1.safetensors) |
| `birefnet.safetensors` (0.4 GB) | `background_removal/` | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors) |

The encoder file is Microsoft's release, unchanged (SHA-256 `f37c5ff5…4636c41`). Any file name works as long as it
is in `models/vae`; the node lists `vae` files whose name contains `enc`. Check each model's license first: see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Run

1. Drag `example_workflows/hunyuan21_trellis2_texture_quality.json` (or `_fast.json`) into ComfyUI.
2. Pick your image in **Load Image**. One object, with any background (BiRefNet removes it).
3. Queue. The GLB is saved to `output/3d/hunyuan21_trellis2_*.glb`; the group 5 preview shows the baked base colour.

| Preset | Encode | Attention | Time on RX 7800 XT* | Use for |
|---|---|---|---|---|
| `fast` | 1024 | INT8 | 447 s | quick iterations |
| `quality` | 1536 | INT8 | ≈620 s | final assets |

\* Full run from an empty cache. Re-running with a new seed only for the texture reuses the cached Hunyuan shape.

### Options worth knowing

- **Lighter asset:** add a `DecimateMesh` (e.g. 40 000 faces) between `Trellis2EncodeMesh.normalized_mesh` and the first
  `MeshSmoothNormals`. The texture is still generated from the full-detail shape.
- **Faster preview:** add `Model Sparse Attention` (method `spark-attn`, keep 20 %) after `Model Attention Backend`.
  It cuts the texture stage at 1536 to ~90 s, but colours drift (lighter blue roof in the test), so check before using it.
- **Older ComfyUI (0.45–0.47):** remove `Model Attention Backend`; everything else works.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `HIPBLAS_STATUS_ALLOC_FAILED ... hipblasDgetrfBatched` in UnwrapMesh | ROCm hipBLAS LU. The pack's fallback handles it; make sure `HT2_ROCM_LINALG_FALLBACK` is not `0`. |
| `torch.linalg.cholesky ... requires compiling PyTorch with MAGMA` | Windows ROCm torch has no MAGMA; same fallback. |
| `Trellis2EncodeMesh: checkpoint mismatch` | Wrong file in `vae/`: use `shape_enc_...` from TRELLIS.2-4B, not `tex_enc_...` and not the shape *decoder* VAE. |
| Out of RAM during `VoxelToMesh` / the dual grid | Close other apps; on 32 GB, do not run an LLM on the same machine at the same time. |
| Texture looks speckled in your viewer | Check in Blender or another real renderer first; quick point-splat previews show false speckles on coarse meshes. |
