"""ROCm workaround: some torch.linalg ops fail on HIP builds of PyTorch.

* hipBLAS batched LU (hipblasDgetrfBatched) can fail with HIPBLAS_STATUS_ALLOC_FAILED inside
  torch.linalg.solve (e.g. UnwrapMesh / LSCM).
* Windows ROCm wheels are built without MAGMA, so torch.linalg.cholesky(_ex) etc. raise
  "requires compiling PyTorch with MAGMA" (e.g. comfy-kitchen spark-attn in BlockSparseAttention).

On HIP builds only, the wrapped ops are retried on CPU and the results moved back to the original
device. After the first failure an op goes straight to CPU. Nothing changes on CUDA/CPU builds.
Set HT2_ROCM_LINALG_FALLBACK=0 to disable.
"""
import logging
import torch

_OPS = ("solve", "solve_ex", "cholesky", "cholesky_ex", "inv", "inv_ex", "eigh", "eigvalsh", "lu_factor", "lu_factor_ex")
_cpu_ops = set()


def _is_fallback_error(e):
    s = str(e)
    return any(k in s for k in ("HIPBLAS", "hipblas", "HIP error", "hipError", "MAGMA", "hipsolver", "HIPSOLVER"))


def _to(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev)
    if isinstance(x, tuple):  # torch.return_types.* named tuples
        vals = [_to(v, dev) for v in x]
        if type(x) is tuple:
            return tuple(vals)
        if hasattr(x, "_fields"):  # collections.namedtuple
            return type(x)(*vals)
        return type(x)(vals)  # torch.return_types structseq takes one sequence
    return x


def _wrap(name, orig):
    def fn(A, *args, **kwargs):
        on_gpu = isinstance(A, torch.Tensor) and A.device.type == "cuda"
        if not (on_gpu and name in _cpu_ops):
            try:
                return orig(A, *args, **kwargs)
            except RuntimeError as e:
                if not on_gpu or not _is_fallback_error(e):
                    raise
                logging.warning("[rocm_linalg_fallback] GPU linalg.%s failed (%s); using CPU for it from now on",
                                name, str(e).splitlines()[0][:160])
                _cpu_ops.add(name)
        dev = A.device
        args = [_to(a, "cpu") for a in args]
        kwargs = {k: _to(v, "cpu") for k, v in kwargs.items()}
        return _to(orig(A.cpu(), *args, **kwargs), dev)
    fn.__name__ = name
    fn.__doc__ = orig.__doc__
    return fn


def install():
    if not getattr(torch.version, "hip", None):
        return False
    for _n in _OPS:
        _orig = getattr(torch.linalg, _n, None)
        if _orig is not None and not getattr(_orig, "_rocm_fallback", False):
            _w = _wrap(_n, _orig)
            _w._rocm_fallback = True
            setattr(torch.linalg, _n, _w)
    logging.info("[rocm_linalg_fallback] active (HIP %s): %s", torch.version.hip, ", ".join(_OPS))
    return True
