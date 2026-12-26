"""BF16 tensor-core products with FP32 output even on PyTorch 2.7."""
import ctypes as ct
import functools

import torch


@functools.lru_cache(maxsize=1)
def _cublas():
    # Use the CUDA library already loaded by torch, and its current stream/handle.
    gemm = ct.CDLL("libcublas.so.12").cublasGemmEx
    ptr, num = ct.c_void_p, ct.c_int
    gemm.argtypes = [ptr, num, num, num, num, num, ptr, ptr, num, num,
                     ptr, num, num, ptr, ptr, num, num, num, num]
    gemm.restype = num
    return gemm


def product(x, w, *, transpose=False):
    """x @ w[.T] for the no-grad loss path. All matrices are row-major."""
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        if x.dtype in (torch.float16, torch.bfloat16):
            x, w = x.float(), w.float()
        return x @ (w.T if transpose else w)
    if w.device != x.device or w.dtype != x.dtype or w.ndim != 2 or x.ndim != 2:
        raise ValueError("Expected two BF16 matrices on the same CUDA device")
    n, k = x.shape
    m, k2 = w.shape if transpose else w.T.shape
    if k != k2 or min(n, k, m) < 1 or max(n, k, m) >= 2**31:
        raise ValueError("Invalid GEMM dimensions")
    if x.device.index != torch.cuda.current_device():
        raise ValueError("Select the tensor's device before running GEMM")
    x, w = x.contiguous(), w.contiguous()
    if hasattr(torch.ops.aten.mm, "dtype"):
        return torch.mm(x, w.T if transpose else w, out_dtype=torch.float32)
    out = torch.empty((n, m), dtype=torch.float32, device=x.device)
    one, zero = ct.c_float(1.), ct.c_float(0.)
    # Column-major C^T = op(W^T) @ X^T. CUDA_R_16BF=14, CUDA_R_32F=0,
    # CUBLAS_COMPUTE_32F=68, CUBLAS_GEMM_DEFAULT=-1 (CUDA 12 headers).
    status = _cublas()(torch.cuda.current_blas_handle(), int(transpose), 0, m, n, k,
                       ct.byref(one), w.data_ptr(), 14, w.shape[1], x.data_ptr(),
                       14, k, ct.byref(zero), out.data_ptr(), 0, m, 68, -1)
    if status:
        raise RuntimeError(f"cublasGemmEx returned {status}")
    return out
