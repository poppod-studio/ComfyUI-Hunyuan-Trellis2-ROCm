# How it works

## The problem

ComfyUI can make a **shape** from one image with Hunyuan3D 2.1, and it can make a **textured** model with TRELLIS.2.
Each has a gap:

| | Shape | Texture |
|---|---|---|
| Hunyuan3D 2.1 in ComfyUI (native nodes) | smooth, clean surfaces | none: Hunyuan3D-Paint needs a compiled CUDA rasterizer and about 21 GB of VRAM; newer Hunyuan versions are paid API nodes |
| TRELLIS.2 in ComfyUI (native nodes) | bumpier surfaces | good PBR texture (base color, metallic, roughness), but **only for TRELLIS.2's own shape latent** |

The TRELLIS.2 texture model paints a *shape latent*. ComfyUI's TRELLIS.2 VAE can only **decode** latents, so there is no
way to turn someone else's mesh into a latent that the texture model can paint.

The obvious workaround is to generate a second shape with TRELLIS.2, texture it, and bake those colours onto the
Hunyuan mesh. Because the two shapes do not match exactly, colours land in the wrong places: windows and doors smear,
and most of the surface goes dark.

![before / after](images/before_after.png)

## The idea: encode the Hunyuan mesh into a TRELLIS.2 shape latent

TRELLIS.2 itself can do this. Its texturing pipeline (`Trellis2TexturingPipeline.encode_shape_slat`) converts a mesh
into a *flexible dual grid* and runs a **shape encoder**, which Microsoft released as
`shape_enc_next_dc_f16c32_fp16.safetensors`. The conversion is in `o_voxel`, a compiled C++/CUDA package, and the
encoder is built from the TRELLIS.2 sparse-convolution modules. Neither is part of ComfyUI.

This pack ports both so they run on ComfyUI's own code:

```
image ──► Hunyuan3D 2.1 shape ──► Trellis2EncodeMesh ──► TRELLIS.2 texture stage ──► bake ──► GLB
                                  (this pack)            (stock ComfyUI nodes)
```

### 1. Normalize the mesh (`nodes/encode_mesh.py`)

- Center the bounding box of the used vertices and scale it into the TRELLIS cube `[-0.5, 0.5]` (`0.99999 / max extent`).
- Turn Y-up into TRELLIS Z-up: `(x, y, z) -> (x, -z, y)`, the same as the upstream pipeline.
- Keep the inverse similarity transform (`MESH_TRANSFORM`) so the final mesh can be put back at its original size and pose.

### 2. Flexible dual grid in pure PyTorch (`nodes/dual_grid.py`)

A port of `o-voxel/src/convert/flexible_dual_grid.cpp`, vectorized with torch on the CPU in float64:

1. **Crossings.** For each axis, find where the grid lines along that axis cross each triangle (scan-line ranges plus a
   barycentric test, processed in chunks). Each crossing point belongs to a voxel, which becomes occupied; the voxel
   collects the crossing points, the plane quadric of the crossed triangle and an `intersected` flag for that axis.
2. **QEF per voxel.** Add the plane quadrics of every triangle that overlaps the voxel (box/triangle separating-axis
   test, as in `face_qef`), a term for open boundary edges of the mesh (`boundary_weight`) and a regularization term
   that pulls towards the mean of the voxel's crossing points (`regularization_weight`).
3. **Dual vertices.** Solve each QEF for the voxel's dual vertex, constrained to the voxel's box.

Output: voxel indices `[N,3]`, dual vertices `[N,3]` and intersected flags `[N,3]`, the same three arrays `o_voxel` returns.

This step runs on the CPU: a 145k-triangle Hunyuan mesh becomes 4.9 M voxels in ~32 s at 1024 and 11 M voxels in ~75 s at 1536.

### 3. Shape encoder on ComfyUI's sparse modules

`FlexiDualGridVaeEncoder` mirrors the TRELLIS.2 encoder (channels 64-128-256-512-1024, blocks 0-4-8-16-4), built from
`comfy.ldm.trellis2.vae` (`SparseConv3d`, `SparseConvNeXtBlock3d`, `SparseSpatial2Channel`), so the released checkpoint
loads with `strict` key matching. As upstream, the input/output linear layers and the residual-block LayerNorms stay
in fp32 while the convolution torso runs in fp16.

- Input features per voxel (6 channels): `dual - index - 0.5` and `intersected - 0.5`.
- The encoder downsamples 16x: a 1024 grid becomes a 64³ latent grid (18.6k tokens on the test mesh), 1536 becomes 96³ (42.7k tokens).
- The posterior mean is normalized with ComfyUI's `Trellis2ShapeSLAT` latent format and sorted by voxel key (computed
  element-wise: ROCm has no integer matmul on the GPU, `addmv` on `Long` fails), then
  returned as a normal TRELLIS.2 `LATENT` (`coords`, `coord_resolution`, `model_frame: z_up`).
- The encoder is not a ComfyUI `ModelPatcher`, so the node unloads other models before it runs to make room.

### 4. Stock TRELLIS.2 nodes do the rest

- `VaeDecodeShapeTrellis` decodes the encoded latent. It gives a reconstruction mesh (used as the bake reference) and the
  subdivision guides the texture decoder needs.
- `Trellis2TextureStage` + `KSampler` (12 steps, cfg 1) + `VaeDecodeTextureTrellis` produce voxel colours (PBR) **for the
  Hunyuan geometry**.
- `UnwrapMesh` (segmenter `pec`, on the GPU) unwraps the normalized Hunyuan mesh, `BakeTextureFromVoxel` samples the voxel
  colours per texel (snapping texels onto the reconstruction surface), `ApplyTextureToMesh` attaches base colour,
  metallic and roughness.
- `ApplyMeshTransform` (this pack) undoes the normalization, so the GLB has the original Hunyuan size and pose.

## Running on AMD (ROCm) without compiled extensions

Everything above is PyTorch, so it runs wherever ComfyUI's native TRELLIS.2 nodes run. Two ROCm-specific problems
were found and fixed:

| Problem on ROCm (Windows, torch 2.9.1+rocm7.2.1) | Fix in this pack |
|---|---|
| `torch.linalg.solve` fails in hipBLAS batched LU (`HIPBLAS_STATUS_ALLOC_FAILED`), which breaks `UnwrapMesh` (LSCM) | `rocm_linalg_fallback.py` retries the op on CPU and returns the result on the GPU |
| Windows ROCm wheels have no MAGMA, so `torch.linalg.cholesky_ex` raises. This breaks ComfyUI 0.48's `spark-attn` sparse attention | the same fallback covers the `cholesky`, `inv`, `eigh` and `lu_factor` families |

The fallback only installs on HIP builds of PyTorch and only switches an op to the CPU after it has failed once.
Set `HT2_ROCM_LINALG_FALLBACK=0` to turn it off.

## Making it faster

Measured per node (see [benchmarks.md](benchmarks.md)), the slow steps were not where expected:

1. **UV unwrap** took 202 s with the CPU `adaptive` segmenter. ComfyUI's GPU `pec` segmenter does it in 48 s with the same result.
2. **TRELLIS.2 texture sampling** grows fast with resolution (87 s at 1024 vs 329 s at 1536). ComfyUI 0.48's INT8
   attention (`Model Attention Backend` → `comfy kitchen attention`) brings 1536 down to 121 s with no visible change.
   `spark-attn` sparse attention is faster still (90 s together with INT8) but shifts colours, so it is not the default.
3. Decimating to 40k faces before the unwrap saves little once `pec` is used. It is still useful when you want a lighter game asset.

## A note on checking results

Early comparisons used a quick point-splat renderer. On meshes with large triangles it let back faces show through
the gaps, which looked like speckles and "ghost" doors on the wrong wall. The bench renderer (`bench/render_tex.py`)
now scales samples with triangle size; check suspicious artifacts in a real viewer before you blame the pipeline.
