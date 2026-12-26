"""Small NVRTC/driver bridge for header-free kernels and pinned CPU mappings.

All launches use the current PyTorch CUDA context and stream. Only tensor
pointers and signed 32-bit dimensions are accepted by the launch helper.
"""

from __future__ import annotations

import ctypes as C
import os
from functools import cache, lru_cache
from pathlib import Path

import torch

P = C.c_void_p


@lru_cache(maxsize=1)
def driver():
    return C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")


def check(status, action):
    if status:
        detail = C.c_char_p()
        driver().cuGetErrorString(status, C.byref(detail))
        raise RuntimeError(f"{action}: CUDA driver {status}: {detail.value!r}")


def _nvrtc():
    if not torch.version.cuda:
        raise RuntimeError("A CUDA build of PyTorch is needed for the custom kernels")
    major, minor = torch.version.cuda.split(".")[:2]
    if os.name == "nt":
        names = [f"nvrtc64_{major}{suffix}_0.dll" for suffix in ("0", minor)]
    else:
        names = [f"libnvrtc.so.{major}", "libnvrtc.so"]
    site = Path(torch.__file__).resolve().parent.parent
    roots = (site / "torch/lib", site / "nvidia/cuda_nvrtc/lib", site / f"nvidia/cu{major}/lib")
    paths = [folder / name for folder in roots for name in names]
    for name in [str(path) for path in paths if path.is_file()] + names:
        try:
            return C.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("Cannot load NVRTC. Install the matching CUDA runtime compiler.")


def compile_cubin(sm: int) -> bytes:
    """Build a native cubin. Cross-compilation is useful on a non-GB300 host."""
    rtc = _nvrtc()
    rtc.nvrtcGetErrorString.restype = C.c_char_p

    def ok(status):
        if status:
            raise RuntimeError(f"NVRTC: {rtc.nvrtcGetErrorString(status)!r}")

    code = Path(__file__).with_name("kernels.cu").read_bytes()
    prog = P()
    ok(rtc.nvrtcCreateProgram(C.byref(prog), code, b"kernels.cu", 0, None, None))
    try:
        opts = (C.c_char_p * 3)(
            b"--std=c++17", f"--gpu-architecture=sm_{sm}".encode(), b"--generate-line-info"
        )
        rc = rtc.nvrtcCompileProgram(prog, len(opts), opts)
        size = C.c_size_t()
        if rc:
            ok(rtc.nvrtcGetProgramLogSize(prog, C.byref(size)))
            log = C.create_string_buffer(size.value)
            ok(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(f"NVRTC for sm_{sm}: {log.value.decode(errors='replace')}")
        ok(rtc.nvrtcGetCUBINSize(prog, C.byref(size)))
        buf = C.create_string_buffer(size.value)
        ok(rtc.nvrtcGetCUBIN(prog, buf))
        return buf.raw
    finally:
        rtc.nvrtcDestroyProgram(C.byref(prog))


class _ArrayView:
    def __init__(self, source, pointer):
        self.owner = source
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": tuple(source.shape),
            "strides": None,
            "typestr": "|u1",
            "data": (pointer, False),
        }


def mapped_view(cpu: torch.Tensor) -> torch.Tensor:
    """Expose contiguous bytes through UVA. Never silently copy to HBM."""
    if not (cpu.is_cpu and cpu.is_contiguous() and cpu.dtype == torch.uint8):
        raise ValueError("Expected a contiguous torch.uint8 CPU tensor")
    device = torch.cuda.current_device()
    torch.cuda.current_stream()  # Make the primary context current before driver calls.
    if not cpu.is_pinned():
        # Only opt into this mode explicitly on a coherent-memory platform.
        # CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, not just unified addressing.
        supported = C.c_int()
        check(driver().cuDeviceGetAttribute(C.byref(supported), 88, device), "pageable access")
        if not supported.value:
            raise RuntimeError("This GPU cannot access pageable host memory. Select pinned.")
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        alias = get_accelerator_view_from_cpu_tensor(cpu)
        if (
            not alias.is_cuda
            or alias.get_device() != device
            or alias.data_ptr() != cpu.data_ptr()
            or alias.shape != cpu.shape
            or alias.dtype != cpu.dtype
            or not alias.is_contiguous()
        ):
            raise RuntimeError("Expected a same-address UVA view of pageable CPU data")
        return alias
    ptr = P()
    check(
        driver().cuMemHostGetDevicePointer_v2(C.byref(ptr), P(cpu.data_ptr()), 0),
        "cuMemHostGetDevicePointer",
    )
    alias = torch.as_tensor(_ArrayView(cpu, ptr.value), device=torch.device("cuda", device))
    if alias.data_ptr() != ptr.value or alias.shape != cpu.shape or alias.dtype != cpu.dtype:
        raise RuntimeError("Failed to create a zero-copy host alias")
    return alias


@cache
def _functions(device_index):
    cap = torch.cuda.get_device_capability(device_index)
    binary = compile_cubin(cap[0] * 10 + cap[1])
    module = P()
    check(driver().cuModuleLoadData(C.byref(module), binary), "cuModuleLoadData")
    kernels = {}
    for name in ("mark_experts", "stage_w13_scalar", "stage_w13", "scan_w13"):
        handle = P()
        check(driver().cuModuleGetFunction(C.byref(handle), module, name.encode()), name)
        kernels[name] = handle
    # One module per CUDA primary context. Keep it alive for async launches and graphs.
    return kernels


def launch(name, grid_x, grid_y, *args):
    stream = torch.cuda.current_stream()
    func = _functions(stream.device_index)[name]
    params = []
    for value in args:
        if isinstance(value, torch.Tensor):
            if value.device != stream.device or not value.is_contiguous():
                raise ValueError("Expected contiguous tensors on the current GPU")
            params.append(P(value.data_ptr()))
        elif isinstance(value, int) and 0 <= value < 2**31:
            params.append(C.c_int(value))
        else:
            raise ValueError(f"Unsupported {name} parameter")
    args_ptr = (P * len(params))(*(C.addressof(p) for p in params))
    check(
        driver().cuLaunchKernel(
            func, grid_x, grid_y, 1, 256, 1, 1, 0, P(stream.cuda_stream), args_ptr, None
        ),
        name,
    )
