"""ComfyUI-Hunyuan-Trellis2-ROCm: paint TRELLIS.2 PBR textures onto any mesh (e.g. a Hunyuan3D 2.1 shape),
using only ComfyUI's native TRELLIS.2 nodes. No compiled CUDA/C++ extensions, so it also runs on AMD ROCm."""
import os

try:
    from comfy_api.latest import ComfyExtension, IO
except ImportError:  # imported outside ComfyUI (e.g. by pytest): nothing to register
    ComfyExtension = None

if ComfyExtension is not None:
    from typing_extensions import override

    from . import rocm_linalg_fallback

    if os.environ.get("HT2_ROCM_LINALG_FALLBACK", "1") != "0":
        rocm_linalg_fallback.install()

    from .nodes.encode_mesh import Trellis2EncodeMesh
    from .nodes.mesh_transform import AlignMeshToReference, ApplyMeshTransform

    class HunyuanTrellis2RocmExtension(ComfyExtension):
        @override
        async def get_node_list(self) -> list[type[IO.ComfyNode]]:
            return [Trellis2EncodeMesh, AlignMeshToReference, ApplyMeshTransform]

    async def comfy_entrypoint() -> HunyuanTrellis2RocmExtension:
        return HunyuanTrellis2RocmExtension()
