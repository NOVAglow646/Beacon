# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from typing import Callable

_index_first_axis, _pad_input, _rearrange, _unpad_input = None, None, None, None
logger = logging.getLogger(__name__)


class _FallbackIndexFirstAxis:
    @staticmethod
    def apply(input, indices):
        assert input.ndim >= 2
        flat_input = input.reshape(input.shape[0], -1)
        output = flat_input.index_select(0, indices)
        return output.reshape(indices.shape[0], *input.shape[1:])


class _FallbackIndexPutFirstAxis:
    @staticmethod
    def apply(values, indices, first_axis_dim):
        assert indices.ndim == 1
        assert values.ndim >= 2
        output = values.new_zeros((first_axis_dim, *values.shape[1:]))
        output[indices] = values
        return output


def _fallback_rearrange(input, pattern: str, **axes_lengths):
    if pattern == "b s ... -> (b s) ...":
        return input.reshape(input.shape[0] * input.shape[1], *input.shape[2:])
    if pattern == "c b s ... -> (b s) c ...":
        dims = [1, 2, 0, *range(3, input.ndim)]
        transposed = input.permute(*dims)
        return transposed.reshape(input.shape[1] * input.shape[2], input.shape[0], *input.shape[3:])
    if pattern == "(b s) ... -> b s ...":
        batch = axes_lengths["b"]
        first_dim = input.shape[0]
        assert first_dim % batch == 0, f"Cannot reshape first dim {first_dim} into batch {batch}"
        seqlen = first_dim // batch
        return input.reshape(batch, seqlen, *input.shape[1:])
    if pattern == "b ... -> b (...)":
        return input.reshape(input.shape[0], -1)
    raise NotImplementedError(f"Fallback rearrange does not support pattern: {pattern}")


def _fallback_index_first_axis(input, indices):
    return _FallbackIndexFirstAxis.apply(input, indices)


def _fallback_pad_input(hidden_states, indices, batch, seqlen):
    output = _FallbackIndexPutFirstAxis.apply(hidden_states, indices, batch * seqlen)
    return _fallback_rearrange(output, "(b s) ... -> b s ...", b=batch)


def _fallback_unpad_input(hidden_states, attention_mask, unused_mask=None):
    import torch
    import torch.nn.functional as F

    all_masks = (attention_mask + unused_mask) if unused_mask is not None else attention_mask
    seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        _fallback_index_first_axis(_fallback_rearrange(hidden_states, "b s ... -> (b s) ..."), indices),
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


def _set_attention_functions(index_first_axis, pad_input, rearrange, unpad_input):
    global _index_first_axis, _pad_input, _rearrange, _unpad_input
    _index_first_axis, _pad_input, _rearrange, _unpad_input = index_first_axis, pad_input, rearrange, unpad_input
    return _index_first_axis, _pad_input, _rearrange, _unpad_input


def _get_fallback_attention_functions() -> tuple[Callable, Callable, Callable, Callable]:
    return _set_attention_functions(
        _fallback_index_first_axis,
        _fallback_pad_input,
        _fallback_rearrange,
        _fallback_unpad_input,
    )


def _get_attention_functions() -> tuple[Callable, Callable, Callable, Callable]:
    """Dynamically import attention functions based on available hardware."""

    from verl.utils.device import is_torch_npu_available

    global _index_first_axis, _pad_input, _rearrange, _unpad_input

    if all(func is not None for func in (_index_first_axis, _pad_input, _rearrange, _unpad_input)):
        return _index_first_axis, _pad_input, _rearrange, _unpad_input

    if is_torch_npu_available(check_device=False):
        from verl.utils.npu_flash_attn_utils import index_first_axis, pad_input, rearrange, unpad_input
    else:
        try:
            from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
        except Exception as exc:
            logger.warning("Falling back to pure PyTorch pad/unpad ops because flash_attn is unavailable: %r", exc)
            return _get_fallback_attention_functions()

    return _set_attention_functions(index_first_axis, pad_input, rearrange, unpad_input)


def index_first_axis(*args, **kwargs):
    """
    Unified entry point for `index_first_axis` across CUDA and NPU backends.

    Dynamically dispatches to the appropriate device-specific implementation:
      - On CUDA: `flash_attn.bert_padding.index_first_axis`
      - On NPU: `transformers.integrations.npu_flash_attention.index_first_axis`
        (falls back to `transformers.modeling_flash_attention_utils._index_first_axis`
        in newer versions of transformers).

    Users can call this function directly without worrying about the underlying device.
    """
    func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def pad_input(*args, **kwargs):
    """
    Unified entry point for `pad_input` across CUDA and NPU backends.

    Dynamically dispatches to the appropriate device-specific implementation:
      - On CUDA: `flash_attn.bert_padding.pad_input`
      - On NPU: `transformers.integrations.npu_flash_attention.pad_input`
        (falls back to `transformers.modeling_flash_attention_utils._pad_input`
        in newer versions of transformers).

    Users can call this function directly without worrying about the underlying device.
    """
    _, func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def rearrange(*args, **kwargs):
    """
    Unified entry point for `rearrange` across CUDA and NPU backends.

    Dynamically dispatches to the appropriate device-specific implementation:
      - On CUDA: `flash_attn.bert_padding.rearrange`
      - On NPU: `transformers.integrations.npu_flash_attention.rearrange`
        (falls back to `einops.rearrange` if no dedicated NPU implementation exists).

    Users can call this function directly without worrying about the underlying device.
    """
    *_, func, _ = _get_attention_functions()
    return func(*args, **kwargs)


def unpad_input(*args, **kwargs):
    """
    Unified entry point for `unpad_input` across CUDA and NPU backends.

    Dynamically dispatches to the appropriate device-specific implementation:
      - On CUDA: `flash_attn.bert_padding.unpad_input`
      - On NPU: `transformers.integrations.npu_flash_attention.unpad_input`
        (falls back to `transformers.modeling_flash_attention_utils._unpad_input`
        in newer versions of transformers).

    Users can call this function directly without worrying about the underlying device.
    """
    *_, func = _get_attention_functions()
    return func(*args, **kwargs)


__all__ = ["index_first_axis", "pad_input", "rearrange", "unpad_input"]
