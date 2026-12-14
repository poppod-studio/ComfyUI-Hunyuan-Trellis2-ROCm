"""Build the example workflows (UI .json for the ComfyUI editor + API .json for /prompt) from node schemas.

usage:
  python tools/build_workflows.py --object-info http://127.0.0.1:8188     # read schemas from a running ComfyUI
  python tools/build_workflows.py                                          # use tools/object_info_slim.json

Writes example_workflows/<name>.json (UI) and example_workflows/api/<name>.json (API) for each preset.
Building from schemas (instead of hand-editing JSON) keeps widget order and defaults in step with ComfyUI.
"""
import argparse
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLIM = os.path.join(HERE, "object_info_slim.json")

PRESETS = {
    # name: (encode resolution, decimate target, description)
    "hunyuan21_trellis2_texture_fast": ("1024", 150000, "1024 dual grid, INT8 attention, GPU UV unwrap"),
    "hunyuan21_trellis2_texture_quality": ("1536", 150000, "1536 dual grid (sharper texture), INT8 attention, GPU UV unwrap"),
}


def build(oi, res, faces, image="example_input.png"):
    G, N = [], []

    def n(k, c, pos, lit=None, lk=None):
        N.append((k, c, pos, lit or {}, lk or {}))

    G.append(("1. Input image (background removed)", -40, -40, 1380, 560, "#3f789e"))
    n("load", "LoadImage", [0, 0], {"image": image})
    n("bgm", "LoadBackgroundRemovalModel", [0, 380], {"bg_removal_name": "birefnet.safetensors"})
    n("bg", "RemoveBackground", [360, 380], {}, {"bg_removal_model": ("bgm", 0), "image": ("load", 0)})
    n("crop", "ImageCropToMask", [700, 0], {"width": 1024, "height": 1024, "pad_factor": 1.1, "grow_mask": 0, "background": "#000000"},
      {"images": ("load", 0), "masks": ("bg", 0)})
    n("crop_prev", "PreviewImage", [1040, 0], {}, {"images": ("crop", 0)})

    G.append(("2. Hunyuan3D 2.1 - shape (smooth geometry)", -40, 600, 2540, 520, "#8a5a9e"))
    n("hy_ckpt", "ImageOnlyCheckpointLoader", [0, 660], {"ckpt_name": "hunyuan_3d_v2.1.safetensors"})
    n("hy_ms", "ModelSamplingAuraFlow", [360, 660], {"shift": 1.0}, {"model": ("hy_ckpt", 0)})
    n("hy_cve", "CLIPVisionEncode", [360, 820], {"crop": "center"}, {"clip_vision": ("hy_ckpt", 1), "image": ("crop", 0)})
    n("hy_cond", "Hunyuan3Dv2Conditioning", [700, 820], {}, {"clip_vision_output": ("hy_cve", 0)})
    n("hy_lat", "EmptyLatentHunyuan3Dv2", [700, 960], {"resolution": 4096, "batch_size": 1})
    n("hy_ks", "KSampler", [1040, 660], {"seed": 42, "steps": 30, "cfg": 5.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0},
      {"model": ("hy_ms", 0), "positive": ("hy_cond", 0), "negative": ("hy_cond", 1), "latent_image": ("hy_lat", 0)})
    n("hy_vae", "VAEDecodeHunyuan3D", [1400, 660], {"num_chunks": 8000, "octree_resolution": 384}, {"samples": ("hy_ks", 0), "vae": ("hy_ckpt", 2)})
    n("hy_v2m", "VoxelToMesh", [1760, 660], {"algorithm": "surface net", "threshold": 0.6}, {"voxel": ("hy_vae", 0)})
    n("hy_dec", "DecimateMesh", [2120, 660], {"target_face_count": faces, "placement_mode": "midpoint"}, {"mesh": ("hy_v2m", 0)})

    G.append(("3. Encode the Hunyuan mesh into a TRELLIS.2 shape latent (this pack)", -40, 1160, 2540, 480, "#3f9e9e"))
    n("t_svae", "VAELoader", [0, 1220], {"vae_name": "trellis_2_shape_vae_bf16.safetensors"})
    n("enc", "Trellis2EncodeMesh", [360, 1220], {"encoder_name": "shape_enc_next_dc_f16c32_fp16.safetensors", "resolution": res,
                                                 "boundary_weight": 0.2, "regularization_weight": 0.01}, {"mesh": ("hy_dec", 0)})
    n("enc_info", "PreviewAny", [360, 1460], {}, {"source": ("enc", 3)})
    n("recon", "VaeDecodeShapeTrellis", [760, 1220], {}, {"samples": ("enc", 0), "vae": ("t_svae", 0)})

    G.append(("4. TRELLIS.2 texture - painted directly on the encoded Hunyuan shape", -40, 1680, 2540, 520, "#9e7a3f"))
    n("t_unet", "UNETLoader", [0, 1740], {"unet_name": "trellis_2_int8_convrot.safetensors", "weight_dtype": "default"})
    n("t_attn", "ModelAttentionBackend", [360, 1740], {"attention": "comfy kitchen attention"}, {"model": ("t_unet", 0)})
    n("t_clip", "CLIPVisionLoader", [0, 1880], {"clip_name": "dino_v3_L_naf_fp32.safetensors"})
    n("t_tvae", "VAELoader", [0, 2020], {"vae_name": "trellis_2_texture_vae_bf16.safetensors"})
    n("t_cond", "Trellis2Conditioning", [360, 1880], {}, {"clip_vision_model": ("t_clip", 0), "image": ("crop", 0)})
    n("t_tex", "Trellis2TextureStage", [700, 1880], {}, {"positive": ("t_cond", 0), "negative": ("t_cond", 1), "shape_latent": ("enc", 0)})
    n("t_ks", "KSampler", [1040, 1740], {"seed": 43, "steps": 12, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0},
      {"model": ("t_attn", 0), "positive": ("t_tex", 0), "negative": ("t_tex", 1), "latent_image": ("t_tex", 2)})
    n("t_dtex", "VaeDecodeTextureTrellis", [1400, 1740], {}, {"samples": ("t_ks", 0), "vae": ("t_tvae", 0), "shape_subdivides": ("recon", 1)})

    G.append(("5. UV unwrap (GPU), bake texture, restore original size/pose, save", -40, 2240, 2540, 520, "#3f9e5a"))
    n("sn1", "MeshSmoothNormals", [0, 2300], {"crease_angle": 180.0}, {"mesh": ("enc", 1)})
    n("uv", "UnwrapMesh", [360, 2300], {"segmenter": "pec", "resolution": 2048, "padding": 1, "weld_distance": 0.0001}, {"mesh": ("sn1", 0)})
    n("bake", "BakeTextureFromVoxel", [720, 2300], {"texture_size": 2048},
      {"mesh": ("uv", 0), "voxel_colors": ("t_dtex", 0), "reference_mesh": ("recon", 0)})
    n("bake_prev", "PreviewImage", [720, 2480], {}, {"images": ("bake", 0)})
    n("apply", "ApplyTextureToMesh", [1080, 2300], {}, {"mesh": ("uv", 0), "base_color": ("bake", 0), "metallic": ("bake", 1), "roughness": ("bake", 2)})
    n("undo", "ApplyMeshTransform", [1440, 2300], {"invert": True}, {"mesh": ("apply", 0), "transform": ("enc", 2)})
    n("sn2", "MeshSmoothNormals", [1800, 2300], {"crease_angle": 180.0}, {"mesh": ("undo", 0)})
    n("save", "SaveGLB", [2160, 2300], {"filename_prefix": "3d/hunyuan21_trellis2"}, {"mesh": ("sn2", 0)})
    return G, N


WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR"}


def is_widget(spec):
    t = spec[0]
    return isinstance(t, list) or t in WIDGET_TYPES or (isinstance(t, str) and t.startswith("COMFY_DYNAMICCOMBO"))


def to_json(oi, G, N):
    ids = {k: i + 1 for i, (k, *_) in enumerate(N)}
    ui_nodes, links, api = {}, [], {}
    for k, c, pos, lit, lk in N:
        sp = oi[c]
        io = sp.get("input_order", {})
        inp = {**(sp["input"].get("required") or {}), **(sp["input"].get("optional") or {})}
        names = (io.get("required") or []) + (io.get("optional") or [])
        inputs, wv, ain = [], [], {}
        for nm in names:
            s = inp[nm]
            meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            if is_widget(s) and nm not in lk:
                opts = s[0] if isinstance(s[0], list) else meta.get("options")
                if nm in lit:
                    val = lit[nm]
                elif "default" in meta:
                    val = meta["default"]
                elif opts and not isinstance(opts[0], dict):
                    val = opts[0]
                else:
                    raise SystemExit(f"{k}.{nm}: no value and no default")
                wv.append(val)
                ain[nm] = val
                if meta.get("control_after_generate"):
                    wv.append("fixed")
                if meta.get("image_upload"):
                    wv.append("image")
            elif nm in lk:
                src, slot = lk[nm]
                ain[nm] = [str(ids[src]), slot]
                inputs.append({"name": nm, "type": s[0] if isinstance(s[0], str) else "COMBO", "link": None})
            else:
                if nm in (io.get("required") or []):
                    raise SystemExit(f"unlinked required input {k}.{nm}")
                inputs.append({"name": nm, "type": s[0] if isinstance(s[0], str) else "COMBO", "link": None})
        outs = [{"name": nm, "type": t, "links": [], "slot_index": i}
                for i, (t, nm) in enumerate(zip(sp["output"], sp.get("output_name", sp["output"])))]
        ui_nodes[k] = {"id": ids[k], "type": c, "pos": pos, "size": [320, max(70, 56 + 26 * len(wv) + 22 * len(inputs))],
                       "flags": {}, "order": ids[k], "mode": 0, "inputs": inputs, "outputs": outs,
                       "properties": {"Node name for S&R": c}, "widgets_values": wv}
        api[str(ids[k])] = {"class_type": c, "inputs": ain, "_meta": {"title": c}}
    lid = 1
    for k, c, pos, lit, lk in N:
        dst = ui_nodes[k]
        for nm, (src, slot) in lk.items():
            s = ui_nodes[src]
            di = next(i for i, x in enumerate(dst["inputs"]) if x["name"] == nm)
            dst["inputs"][di]["link"] = lid
            s["outputs"][slot]["links"].append(lid)
            links.append([lid, s["id"], slot, dst["id"], di, s["outputs"][slot]["type"]])
            lid += 1
    wf = {"last_node_id": len(N), "last_link_id": lid - 1, "nodes": list(ui_nodes.values()), "links": links,
          "groups": [{"id": i + 1, "title": t, "bounding": [x, y, w, h], "color": col, "font_size": 24, "flags": {}}
                     for i, (t, x, y, w, h, col) in enumerate(G)],
          "config": {}, "extra": {"ds": {"scale": 0.45, "offset": [200, 150]}}, "version": 0.4}
    return wf, api


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-info", help="ComfyUI base URL or object_info .json file (default: tools/object_info_slim.json)")
    a = ap.parse_args()
    src = a.object_info or SLIM
    if src.startswith("http"):
        oi = json.load(urllib.request.urlopen(src.rstrip("/") + "/object_info", timeout=60))
    else:
        oi = json.load(open(src))
    used = set()
    os.makedirs(os.path.join(ROOT, "example_workflows", "api"), exist_ok=True)
    for name, (res, faces, desc) in PRESETS.items():
        G, N = build(oi, res, faces)
        used |= {c for _, c, *_ in N}
        wf, api = to_json(oi, G, N)
        wf["extra"]["info"] = desc
        json.dump(wf, open(os.path.join(ROOT, "example_workflows", name + ".json"), "w"), indent=1)
        json.dump(api, open(os.path.join(ROOT, "example_workflows", "api", name + ".json"), "w"), indent=1)
        print(f"{name}: {len(N)} nodes ({desc})")
    if src != SLIM:  # keep a small schema snapshot so the workflows can be rebuilt offline
        json.dump({c: oi[c] for c in sorted(used)}, open(SLIM, "w"), indent=1)
        print("wrote", SLIM)


if __name__ == "__main__":
    main()
