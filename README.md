# ComfyUI-Hunyuan-Trellis2-ROCm

**Paint TRELLIS.2 PBR textures onto any mesh, such as a smooth Hunyuan3D 2.1 shape, in ComfyUI. Pure PyTorch, nothing to compile, runs on AMD (ROCm on Windows).**

[ภาษาไทย](README.th.md)

![input image and the textured result from four sides](docs/images/hero.png)

Image → Hunyuan3D 2.1 shape → **texture generated directly on that shape** by TRELLIS.2 → GLB with base colour, metallic
and roughness. Tested on an AMD RX 7800 XT 16 GB with ComfyUI 0.48.

## Why

In ComfyUI, Hunyuan3D 2.1 makes clean shapes but has no texture stage that runs without CUDA and ~21 GB of VRAM.
TRELLIS.2 makes good PBR textures but **only for its own shape latent**: ComfyUI cannot encode another mesh into one.
Baking a texture from a second TRELLIS.2 shape onto the Hunyuan mesh smears and darkens it because the shapes differ:

![before / after](docs/images/before_after.png)

This pack adds the missing piece: **`Trellis2EncodeMesh`** turns any mesh into a TRELLIS.2 shape latent, so the stock
TRELLIS.2 texture nodes paint the real geometry in one pass.

## What's in the pack

| Node | What it does |
|---|---|
| **Trellis2 Encode Mesh** | Mesh → TRELLIS.2 shape latent (resolution 512 / 1024 / 1536). Also outputs the mesh normalized into the TRELLIS cube (bake onto this one) and the transform back to the original size and pose. |
| **Apply Mesh Transform** | Applies or undoes a `MESH_TRANSFORM`. |
| **Align Mesh To Reference** | Fits one mesh onto another (48 axis permutations × yaw search + similarity ICP). Useful when two generators disagree on orientation. |
| ROCm linalg fallback (no node) | On ROCm builds, retries `torch.linalg` ops that fail on the GPU (hipBLAS LU, missing MAGMA) on the CPU. Fixes `UnwrapMesh` and ComfyUI 0.48's `spark-attn` on Windows AMD. |

Two ready workflows are in [`example_workflows/`](example_workflows/): **fast** (1024) and **quality** (1536).

## How it works (short)

1. A **pure-PyTorch port of TRELLIS.2's flexible dual grid** (`o-voxel`, originally C++/CUDA) voxelizes the mesh and solves
   a dual vertex per voxel.
2. The **TRELLIS.2 shape encoder**, rebuilt from ComfyUI's native sparse modules, loads Microsoft's released checkpoint
   and encodes the grid into a shape latent.
3. ComfyUI's own `Trellis2TextureStage` → `KSampler` → `VaeDecodeTextureTrellis` generate PBR voxel colours, which are
   baked onto a GPU-unwrapped UV atlas and moved back to the original pose.

Full write-up: [docs/how-it-works.md](docs/how-it-works.md).

## Results (RX 7800 XT, one test image)

| Configuration | Total time | Notes |
|---|---|---|
| First working version (ComfyUI 0.45, 1024, CPU UV unwrap) | 645 s | |
| **quality**: 1536 + GPU unwrap + INT8 attention (0.48) | ≈620 s (~10 min) | sharpest texture |
| **fast**: 1024 + GPU unwrap + INT8 attention (0.48) | 447 s (~7.5 min) | |

The biggest wins were measured per node, not guessed: GPU UV unwrap (202 s → 48 s) and INT8 attention for the texture
stage at 1536 (329 s → 121 s, no visible change). Sparse attention is faster still but shifts colours.
Details and raw data: [docs/benchmarks.md](docs/benchmarks.md).

## Install

1. ComfyUI **0.48+** (the nodes also work on 0.45; see [setup](docs/setup.md#run)).
2. `cd ComfyUI/custom_nodes && git clone https://github.com/poppod-studio/ComfyUI-Hunyuan-Trellis2-ROCm` and restart.
3. Download the models listed in [docs/setup.md](docs/setup.md#download-the-models). The only extra file compared with
   ComfyUI's own TRELLIS.2 / Hunyuan templates is Microsoft's `shape_enc_next_dc_f16c32_fp16.safetensors` → `models/vae/`.
4. Load `example_workflows/hunyuan21_trellis2_texture_quality.json`, choose an image, queue.

No extra Python packages, nothing to compile.

## Credits and related work

Built on [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (method, dual grid algorithm, encoder weights),
[ComfyUI](https://github.com/Comfy-Org/ComfyUI)'s native TRELLIS.2 / Hunyuan3D nodes, and
[Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1).
[ComfyUI-Hi3D](https://github.com/thatname/ComfyUI-Hi3D) has a mesh-encoding node based on the same idea (CUDA,
compiled `o_voxel`); [ComfyUI-3D-rocm](https://github.com/TwelveNights/ComfyUI-3D-rocm) also does image-to-textured-3D on
AMD, with Hunyuan Paint instead of TRELLIS.2. What came from where: [docs/related-work.md](docs/related-work.md).

## Limitations

- Tested on one AMD GPU and one Windows setup; NVIDIA and Linux are untested.
- Benchmarks use one test image. Characters, animals and hard-surface props are not yet benchmarked.
- The mesh is not retopologized: fine for props and scenery, not for rigging.
- Back sides are invented by TRELLIS.2 from a single view and can show stray details.

## License

GPL-3.0 (same as ComfyUI). Ported TRELLIS.2 code is MIT; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which also
lists the licenses of the models the workflows use (the Hunyuan3D 2.1 license excludes the EU, UK and South Korea).
