# Third-party notices

This project is licensed under GPL-3.0 (see `LICENSE`), the same license as ComfyUI, whose APIs it imports.
It contains code ported from the projects below. No model weights are included or redistributed.

## microsoft/TRELLIS.2 (MIT)

- `nodes/dual_grid.py` is a pure-PyTorch port of `o-voxel/src/convert/flexible_dual_grid.cpp`
  (`mesh_to_flexible_dual_grid`) from https://github.com/microsoft/TRELLIS.2.
- `nodes/encode_mesh.py` mirrors the TRELLIS.2 shape encoder architecture (`FlexiDualGridVaeEncoder`,
  `SparseResBlockS2C3d`) and the preprocessing of `Trellis2TexturingPipeline.encode_shape_slat`, so it can load the
  released `shape_enc_next_dc_f16c32_fp16.safetensors` checkpoint (MIT, https://huggingface.co/microsoft/TRELLIS.2-4B).

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE```

## Models used by the example workflows (downloaded by the user, not included)

| Model | Source | License |
|---|---|---|
| TRELLIS.2 shape encoder `shape_enc_next_dc_f16c32_fp16.safetensors` | microsoft/TRELLIS.2-4B | MIT |
| TRELLIS.2 texture model, shape/texture VAEs (ComfyUI repackaged) | Comfy-Org/TRELLIS.2, Comfy-Org/Pixal3D | MIT |
| DINOv3 ViT-L + NAF image encoder `dino_v3_L_naf_fp32` | Comfy-Org/Pixal3D (DINOv3 by Meta) | repo tagged MIT; the DINOv3 weights themselves are under Meta's DINOv3 License |
| Hunyuan3D 2.1 (ComfyUI repackaged) | Comfy-Org/hunyuan3D_2.1_repackaged (from tencent/Hunyuan3D-2.1) | Tencent Hunyuan 3D 2.1 Community License (does not apply in the EU, UK and South Korea) |
| BiRefNet background removal | Comfy-Org/BiRefNet (from ZhengPeng7/BiRefNet) | MIT |

Check each model card before commercial use; the Hunyuan3D 2.1 license also has terms about the outputs you generate with it.
