"""Equal averaging for registered model buffers, independent of client weights."""

import torch


def buffer_zeros_like(buffer: torch.Tensor) -> torch.Tensor:
    # Two client counters can already overflow a byte before division.
    dtype = buffer.dtype
    if dtype in (torch.uint8, torch.int8, torch.int16, torch.int32):
        dtype = torch.int64
    elif dtype == torch.float16:
        # A finite BatchNorm variance can overflow when summed across clients.
        dtype = torch.float32
    return torch.zeros_like(buffer, dtype=dtype)


def buffer_mean(total: torch.Tensor, count: int, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.bool:
        # Addition on boolean masks already gives the logical OR.
        return total
    if total.dtype == torch.int64:
        return total.div_(count, rounding_mode="trunc").to(dtype)
    return total.div_(count).to(dtype)
