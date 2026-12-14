"""Trellis2EncodeMesh: encode an external mesh (e.g. a Hunyuan3D 2.1 shape) into a TRELLIS.2 shape latent,
so the stock Trellis2TextureStage / VaeDecodeTextureTrellis nodes can paint PBR texture directly onto it.

Port of microsoft/TRELLIS.2 Trellis2TexturingPipeline.encode_shape_slat (preprocess -> o-voxel flexible dual grid
-> FlexiDualGridVaeEncoder), rebuilt on ComfyUI's native sparse modules (comfy.ldm.trellis2.vae), so it needs no
compiled extension. Needs the encoder checkpoint ckpts/shape_enc_next_dc_f16c32_fp16.safetensors from
microsoft/TRELLIS.2-4B (MIT) in models/vae.
"""
import copy
import logging
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.latent_formats
import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import IO
from comfy.ldm.trellis2.vae import SparseTensor, SparseConv3d, SparseConvNeXtBlock3d, SparseSpatial2Channel

from .dual_grid import mesh_to_flexible_dual_grid

MeshTransform = IO.Custom("MESH_TRANSFORM")
_ENCODER_CACHE = {}


class _LN32(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


class SparseResBlockS2C3d(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.channels, self.out_channels = channels, out_channels
        self.norm1 = _LN32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = _LN32(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, out_channels // 8, 3)
        self.conv2 = SparseConv3d(out_channels, out_channels, 3)
        self.updown = SparseSpatial2Channel(2)

    def forward(self, x):
        h = x.replace(F.silu(self.norm1(x.feats)))
        h = self.conv1(h)
        h = self.updown(h)
        x = self.updown(x)
        h = h.replace(F.silu(self.norm2(h.feats)))
        h = self.conv2(h)
        skip = x.feats.reshape(x.feats.shape[0], self.out_channels, self.channels * 8 // self.out_channels).mean(dim=-1)
        return h.replace(h.feats + skip)


class FlexiDualGridVaeEncoder(nn.Module):
    """Mirror of the TRELLIS.2 encoder: model_channels [64,128,256,512,1024], num_blocks [0,4,8,16,4]."""
    def __init__(self, model_channels=(64, 128, 256, 512, 1024), latent_channels=32, num_blocks=(0, 4, 8, 16, 4)):
        super().__init__()
        self.input_layer = nn.Linear(6, model_channels[0])
        self.to_latent = nn.Linear(model_channels[-1], 2 * latent_channels)
        self.blocks = nn.ModuleList()
        for i, nb in enumerate(num_blocks):
            stage = nn.ModuleList([SparseConvNeXtBlock3d(model_channels[i]) for _ in range(nb)])
            if i < len(num_blocks) - 1:
                stage.append(SparseResBlockS2C3d(model_channels[i], model_channels[i + 1]))
            self.blocks.append(stage)

    def forward(self, x, dtype):
        h = x.replace(self.input_layer(x.feats.float()).to(dtype))
        for stage in self.blocks:
            for blk in stage:
                h = blk(h)
        f = F.layer_norm(h.feats.float(), h.feats.shape[-1:])
        f = self.to_latent(f)
        mean, _logvar = f.chunk(2, dim=-1)
        return h.replace(mean)


def _load_encoder(name, device, dtype):
    key = (name, str(device), dtype)
    if key in _ENCODER_CACHE:
        return _ENCODER_CACHE[key]
    path = folder_paths.get_full_path_or_raise("vae", name)
    sd = comfy.utils.load_torch_file(path)
    enc = FlexiDualGridVaeEncoder()
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Trellis2EncodeMesh: checkpoint mismatch. missing={missing[:8]} unexpected={unexpected[:8]}")
    enc.eval()
    # linear in/out layers + LayerNorms stay fp32 (as upstream); the sparse conv torso runs in `dtype`
    enc.blocks.to(device=device, dtype=dtype)
    for m in enc.blocks.modules():
        if isinstance(m, _LN32):   # only our fp32-norm wrappers; ComfyUI's ConvNeXt norms follow the torso dtype
            m.float()
    enc.input_layer.to(device=device, dtype=torch.float32)
    enc.to_latent.to(device=device, dtype=torch.float32)
    _ENCODER_CACHE.clear()
    _ENCODER_CACHE[key] = enc
    return enc


def _first_item(x):
    return x[0] if isinstance(x, list) else x[0]


class Trellis2EncodeMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        vaes = [v for v in folder_paths.get_filename_list("vae") if "enc" in v.lower()] or folder_paths.get_filename_list("vae")
        return IO.Schema(
            node_id="Trellis2EncodeMesh",
            display_name="Trellis2 Encode Mesh (texture an external mesh)",
            category="model/latent/trellis",
            description=("Encode any mesh (Y-up) into a TRELLIS.2 shape latent so Trellis2TextureStage can generate PBR "
                         "texture directly on it. Outputs the mesh normalized into the TRELLIS [-0.5,0.5] cube (bake onto "
                         "this one) and the transform to put it back to the original size/pose."),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Combo.Input("encoder_name", options=vaes, tooltip="TRELLIS.2 shape encoder (shape_enc_next_dc_f16c32_fp16)."),
                IO.Combo.Input("resolution", options=["1024", "1536", "512"], default="1024",
                               tooltip="Dual-grid resolution. 1536 = finer detail (~2.25x latent tokens, slower texture stage)."),
                IO.Float.Input("boundary_weight", default=0.2, min=0.0, max=10.0, step=0.05, advanced=True),
                IO.Float.Input("regularization_weight", default=0.01, min=0.0, max=1.0, step=0.001, advanced=True),
            ],
            outputs=[IO.Latent.Output(display_name="shape_latent"), IO.Mesh.Output(display_name="normalized_mesh"),
                     MeshTransform.Output(display_name="transform"), IO.String.Output(display_name="info")],
        )

    @classmethod
    def execute(cls, mesh, encoder_name, resolution, boundary_weight, regularization_weight) -> IO.NodeOutput:
        res = int(resolution)
        t0 = time.time()
        v = _first_item(mesh.vertices).detach().double().cpu()
        f = _first_item(mesh.faces).detach().long().cpu()
        if f.numel():
            used = torch.unique(f.reshape(-1))
            vu = v[used]
        else:
            vu = v
        lo, hi = vu.amin(0), vu.amax(0)
        center = (lo + hi) / 2
        scale = 0.99999 / (hi - lo).max()
        vn = (v - center) * scale                                   # Y-up, inside [-0.5, 0.5]
        vz = torch.stack([vn[:, 0], -vn[:, 2], vn[:, 1]], 1)          # Y-up -> TRELLIS Z-up (as Trellis2TexturingPipeline)
        logs = []
        idx, dual, inter = mesh_to_flexible_dual_grid((vz + 0.5) * res, f, res, 1.0, boundary_weight, regularization_weight,
                                                      log=logs.append)
        t1 = time.time()

        device = comfy.model_management.get_torch_device()
        # the encoder is not a managed ModelPatcher: make room by unloading models from earlier stages (e.g. Hunyuan)
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        dtype = torch.float16 if comfy.model_management.should_use_fp16(device) else torch.float32
        enc = _load_encoder(encoder_name, device, dtype)
        feats = torch.cat([(dual - idx.double()).float() - 0.5, inter.float() - 0.5], 1)
        coords = torch.cat([torch.zeros(idx.shape[0], 1, dtype=torch.int32), idx.int()], 1)
        x = SparseTensor(feats=feats.to(device), coords=coords.to(device))
        with torch.no_grad():
            z = enc(x, dtype)
        slat = z.feats.float()
        zc = z.coords.int()
        latent_feats = comfy.latent_formats.Trellis2ShapeSLAT().process_in(slat)
        g = res // 16
        zl = zc[:, 1:].long()
        order = torch.argsort((zl[:, 0] * g + zl[:, 1]) * g + zl[:, 2])     # no integer matmul (not supported on ROCm)
        latent_feats, zc = latent_feats[order], zc[order]
        out_dev = comfy.model_management.intermediate_device()
        latent = {
            "samples": latent_feats.T.contiguous()[None, :, :, None].to(out_dev),
            "type": "trellis2",
            "coords": zc.to(out_dev),
            "coord_counts": torch.tensor([zc.shape[0]]),
            "coord_resolution": res // 16,
            "model_frame": "z_up",
        }
        t2 = time.time()
        info = (f"{logs[0] if logs else ''}; latent tokens {zc.shape[0]} at {res // 16}^3; "
                f"dual grid {t1 - t0:.1f}s, encode {t2 - t1:.1f}s; latent mean|std {latent_feats.mean():.3f}|{latent_feats.std():.3f}")
        logging.info("[Trellis2EncodeMesh] %s", info)

        out_mesh = copy.copy(mesh)
        verts = [vn.to(dtype=_first_item(mesh.vertices).dtype)]
        out_mesh.vertices = verts if isinstance(mesh.vertices, list) else torch.stack(verts)
        out_mesh.faces = [f.to(_first_item(mesh.faces).dtype)] if isinstance(mesh.faces, list) else _first_item(mesh.faces)[None]
        for attr in ("normals", "tangents"):
            if getattr(out_mesh, attr, None) is not None:
                setattr(out_mesh, attr, None)
        A = (scale * torch.eye(3, dtype=torch.float64))
        b = -scale * center
        return IO.NodeOutput(latent, out_mesh, [{"A": A.tolist(), "b": b.tolist()}], info)
