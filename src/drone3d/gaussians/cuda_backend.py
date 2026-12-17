"""CUDA front-to-back alpha compositor for the local Windows torch build."""

import ctypes as ct
from pathlib import Path

import torch

from .. import backend

P = ct.c_void_p
Int32 = ct.c_int
code = Path(__file__).with_name("raster.cu").read_bytes()


def check(n):
    if n:
        raise RuntimeError("CUDA status " + str(n))


if not hasattr(ct, "WinDLL") or not torch.cuda.is_available():
    raise RuntimeError(
        "The optional CUDA backend requires Windows and a CUDA-enabled PyTorch installation"
    )
torch.cuda.init()
torch.empty(1, device="cuda")
driver = ct.WinDLL("nvcuda.dll")
rtc = ct.WinDLL(str(Path(torch.__file__).parent / "lib/nvrtc64_120_0.dll"))
prog = P()
check(rtc.nvrtcCreateProgram(ct.byref(prog), code, b"draw.cu", 0, None, None))
opts = (ct.c_char_p * 2)(b"-arch=compute_75", b"--use_fast_math")
status = rtc.nvrtcCompileProgram(prog, 2, opts)
size = ct.c_size_t()
if status:
    rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
    log = ct.create_string_buffer(size.value)
    rtc.nvrtcGetProgramLog(prog, log)
    raise RuntimeError(log.value)
check(rtc.nvrtcGetPTXSize(prog, ct.byref(size)))
ptx = ct.create_string_buffer(size.value)
check(rtc.nvrtcGetPTX(prog, ptx))
rtc.nvrtcDestroyProgram(ct.byref(prog))
module = P()
kernel = P()
check(driver.cuModuleLoadData(ct.byref(module), ptx))
check(driver.cuModuleGetFunction(ct.byref(kernel), module, b"draw"))


bounds = P()
check(driver.cuModuleGetFunction(ct.byref(bounds), module, b"bounds"))


def tile_bounds(params, radius, nx, ny):
    n = len(params)
    if not backend.enabled or not n:
        x, y = params[:, :2].T
        left = ((x - radius) // 8).int().clamp(0, nx)
        r = (((x + radius) // 8).int() + 1).clamp(0, nx)
        t = ((y - radius) // 8).int().clamp(0, ny)
        b = (((y + radius) // 8).int() + 1).clamp(0, ny)
        cnt = ((r - left) * (b - t)).long()
        return left, t, r - left, cnt
    if not (
        params.is_cuda
        and params.device == radius.device
        and params.device.index == torch.cuda.current_device()
        and params.shape == (n, 9)
        and radius.shape == (n,)
        and params.dtype == radius.dtype == torch.float32
        and params.is_contiguous()
    ):
        raise ValueError("Invalid CUDA tile inputs")
    radius = radius.contiguous()
    out = params.new_empty((3, n), dtype=torch.int32)
    cnt = params.new_empty(n, dtype=torch.int64)
    args = [Int32(n), Int32(nx), Int32(ny)] + [P(v.data_ptr()) for v in (params, radius, out, cnt)]
    buf = (P * len(args))(*(ct.addressof(a) for a in args))
    check(
        driver.cuLaunchKernel(
            bounds,
            (n + 255) // 256,
            1,
            1,
            256,
            1,
            1,
            0,
            P(torch.cuda.current_stream().cuda_stream),
            buf,
            None,
        )
    )
    return (*out.unbind(), cnt)


def launch(offset, ids, params, image, gradient=None, dp=None):
    h, w, _ = image.shape
    args = [Int32(w), Int32(h), Int32(gradient is not None)] + [
        P(t.data_ptr()) if t is not None else P()
        for t in (offset, ids, params, image, gradient, dp)
    ]
    buf = (P * len(args))(*(ct.addressof(a) for a in args))
    check(
        driver.cuLaunchKernel(
            kernel,
            (w + 7) // 8,
            (h + 7) // 8,
            1,
            8,
            8,
            1,
            0,
            P(torch.cuda.current_stream().cuda_stream),
            buf,
            None,
        )
    )


class Draw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params, depth, radius, h, w):
        assert (
            params.is_cuda
            and params.dtype == torch.float32
            and params.is_contiguous()
            and params.shape[1] == 9
        )
        nx, ny = (w + 7) // 8, (h + 7) // 8
        left, t, widths, cnt = tile_bounds(params, radius, nx, ny)
        idx = torch.repeat_interleave(cnt)
        pos = torch.arange(len(idx), device="cuda") - (cnt.cumsum(0) - cnt)[idx]
        width = widths[idx]
        tile = left[idx] + pos % width + (t[idx] + pos // width) * nx
        key = (tile.long() << 32) + depth.contiguous().view(torch.int32)[idx].long()
        order = torch.argsort(key)
        ids = idx[order].int()
        offsets = torch.searchsorted(tile[order], torch.arange(nx * ny + 1, device="cuda")).int()
        image = params.new_empty(h, w, 3)
        launch(offsets, ids, params, image)
        ctx.save_for_backward(offsets, ids, params, image)
        return image

    @staticmethod
    def backward(ctx, grad):
        offsets, ids, params, image = ctx.saved_tensors
        dp = torch.zeros_like(params)
        launch(offsets, ids, params, image, grad.contiguous(), dp)
        return dp, None, None, None, None


if __name__ == "__main__":
    p = torch.tensor(
        [
            [4.1, 4.2, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.0],
            [4.0, 4.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0],
        ],
        device="cuda",
        requires_grad=True,
    )
    z = p.new_tensor([1, 2])

    def run():
        return Draw.apply(p, z, z * 6, 12, 12)[4, 4].sum()

    a = run()
    a.backward()
    with torch.no_grad():
        for j in range(9):
            p[0, j] += 0.001
            up = run()
            p[0, j] -= 0.002
            dn = run()
            p[0, j] += 0.001
            assert abs((up - dn) / 0.002 - p.grad[0, j]) < 0.001
    print("gradient check passed", a.item())
