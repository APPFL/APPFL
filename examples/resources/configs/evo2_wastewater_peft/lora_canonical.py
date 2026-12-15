"""Canonical adapter keys `attn{slot}.{component}.{lora_A|lora_B|ia3_scale}`."""

import re

import torch

from peft_finetune import ATTN_LAYER_IDXS

EVO2_COMPONENTS = {
    "inner_mha_cls.Wqkv": "wqkv",
    "inner_mha_cls.out_proj": "out_proj",
    "mlp.l1": "mlp1",
    "mlp.l2": "mlp2",
    "mlp.l3": "mlp3",
}
_TENSORS = {"lora_A.weight": "lora_A", "lora_B.weight": "lora_B", "scale": "ia3_scale"}
_PARAM_RE = re.compile(r"^blocks\.(\d+)\.(.+)\.(lora_A\.weight|lora_B\.weight|scale)$")
# vortex reorders Wqkv rows (head,qkv,d) -> (qkv,head,d); canonical is (head,qkv,d)
_WQKV_OUT_TENSORS = ("wqkv.lora_B", "wqkv.ia3_scale")


def evo2_to_canonical(param_name: str) -> str:
    """`blocks.3.inner_mha_cls.Wqkv.lora_A.weight` -> `attn0.wqkv.lora_A`"""
    m = _PARAM_RE.match(param_name)
    if not m or m.group(2) not in EVO2_COMPONENTS:
        raise KeyError(f"not an Evo2 adapter parameter: {param_name}")
    layer = int(m.group(1))
    if layer not in ATTN_LAYER_IDXS:
        raise KeyError(f"layer {layer} is not an attention layer {ATTN_LAYER_IDXS}")
    slot = ATTN_LAYER_IDXS.index(layer)
    return f"attn{slot}.{EVO2_COMPONENTS[m.group(2)]}.{_TENSORS[m.group(3)]}"


def _reorder(key, t, num_heads, column_split, to_canonical):
    if not column_split or key.split(".", 1)[1] not in _WQKV_OUT_TENSORS:
        return t
    a, b = (3, num_heads) if to_canonical else (num_heads, 3)
    shape = (a, b, t.shape[0] // (3 * num_heads), *t.shape[1:])
    return t.reshape(shape).transpose(0, 1).reshape(t.shape)


def vortex_to_canonical(key, t, num_heads, column_split=True):
    return _reorder(key, t, num_heads, column_split, to_canonical=True)


def canonical_to_vortex(key, t, num_heads, column_split=True):
    return _reorder(key, t, num_heads, column_split, to_canonical=False)
