# Related work and where the ideas came from

This pack is small glue on top of other people's work. This page says what came from where, what overlaps with
other projects, and what is new here. Last checked: 2026-12-14.

## Built on

| Project | What this pack uses |
|---|---|
| [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT) | The texturing method (encode a mesh into a shape latent, then run the texture flow model); the flexible dual grid algorithm (ported from `o-voxel`); the encoder architecture and the released encoder weights. |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) native TRELLIS.2 and Pixal3D nodes (GPL-3.0) | Sparse modules the encoder is built from; the texture stage, VAE decoders, UV unwrap (`pec`), voxel bake, mesh tools. Since v0.48: INT8 and sparse attention. |
| ComfyUI native Hunyuan3D 2.1 nodes | Shape generation (smooth geometry). |
| [Tencent Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | The shape model. |

## Similar projects (and how this one differs)

| Project | Overlap | Difference |
|---|---|---|
| [thatname/ComfyUI-Hi3D](https://github.com/thatname/ComfyUI-Hi3D) | Has a "Trellis2 Encode Mesh" node with **the same core idea**: turn an external mesh into a TRELLIS.2 shape latent for the texture stage. Also supports 1536. | Needs the compiled `o_voxel` from the ComfyUI-Trellis2 pack plus CUDA packages (spconv-cu126, flash-attn); no AMD support. This pack's dual grid is pure PyTorch and the encoder uses ComfyUI's own modules, so nothing has to be compiled. Hi3D's main job is image-guided geometry refinement, which this pack does not do. |
| [TwelveNights/ComfyUI-3D-rocm](https://github.com/TwelveNights/ComfyUI-3D-rocm) | Same target: image to textured 3D in ComfyUI on AMD (also tested on an RX 7800 XT, Windows), no compiled extensions. | Textures with a PyTorch port of **Hunyuan3D-2.1 Paint** (multi-view diffusion + projection), about 165 s per object. This pack uses **TRELLIS.2 latent texturing** on the voxel grid instead. Not yet compared side by side on the same images. |
| [toastmanAu/trellis-2-rocm-comfyui](https://github.com/toastmanAu/trellis-2-rocm-comfyui) | TRELLIS.2 on AMD. | An install guide that builds six native extensions with HIP on Linux, for the GGUF TRELLIS.2 node pack. Not Windows; no external-mesh texturing. |
| [MrForExample/ComfyUI-3D-Pack](https://github.com/MrForExample/ComfyUI-3D-Pack) | Many 3D models in ComfyUI. | CUDA-oriented, compiled extensions. |

## Ideas borrowed during tuning

| Change | Effect | Came from |
|---|---|---|
| Measure every node before optimizing | found the 202 s CPU UV unwrap | the gap to ComfyUI-3D-rocm's ~165 s total made it worth looking |
| UV unwrap segmenter `pec` (GPU) | unwrap 202 s → 48 s | an existing ComfyUI option |
| Decimate before unwrap (~40k faces) | small gain once `pec` is used; lighter asset | ComfyUI-3D-rocm remeshes to ~40k faces before texturing |
| Encode at 1536 | visibly sharper texture | ComfyUI-Hi3D offers 1024/1536; TRELLIS.2 has a 1536 cascade |
| INT8 attention (`comfy kitchen attention`) | texture sampling at 1536: 329 s → 121 s | ComfyUI 0.48; the same goal as ComfyUI-3D-rocm's SageAttention patch |
| `spark-attn` sparse attention | 1536: → 90 s with INT8, but colours drift | ComfyUI 0.48 ([arXiv:2611.24256](https://arxiv.org/abs/2611.24256)); made usable on Windows ROCm by this pack's linalg fallback |

## What is new here

1. A **pure-PyTorch flexible dual grid** (no `o_voxel`, no CUDA), tested against invariants and optionally voxel-for-voxel against `o_voxel`.
2. The **TRELLIS.2 shape encoder rebuilt on ComfyUI's native sparse modules**, loading Microsoft's checkpoint as released.
3. A **one-pass Hunyuan3D 2.1 shape → TRELLIS.2 PBR texture** workflow that uses only native nodes plus these three small nodes, and puts the mesh back at its original scale and pose.
4. **ROCm fixes** for `torch.linalg` (hipBLAS LU failure, missing MAGMA) that also make ComfyUI 0.48's sparse attention run on Windows AMD.
5. A **per-node benchmark harness** (`bench/`) with RAM guard and the measured numbers in [benchmarks.md](benchmarks.md).
