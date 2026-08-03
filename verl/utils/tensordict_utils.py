# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import os
from typing import Any, Iterable

import numpy as np
import tensordict
import torch
from packaging.version import parse as parse_version
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

_DEBUG_MROPE_POSITION_IDS_ENABLED = os.getenv("VERL_DEBUG_POSITION_IDS", "0") != "0"
_DEBUG_MROPE_POSITION_IDS_MAX_LOGS = int(os.getenv("VERL_DEBUG_POSITION_IDS_MAX_LOGS", "6"))
_DEBUG_MROPE_POSITION_IDS_LOG_COUNT = 0


def _maybe_log_mrope_position_ids_debug(stage: str, **payload) -> None:
    global _DEBUG_MROPE_POSITION_IDS_LOG_COUNT
    if (
        not _DEBUG_MROPE_POSITION_IDS_ENABLED
        or _DEBUG_MROPE_POSITION_IDS_LOG_COUNT >= _DEBUG_MROPE_POSITION_IDS_MAX_LOGS
    ):
        return
    _DEBUG_MROPE_POSITION_IDS_LOG_COUNT += 1
    parts = [f"{key}={value}" for key, value in payload.items()]
    print(f"[position_ids_debug][mrope][pid={os.getpid()}][{stage}] " + ", ".join(parts), flush=True)


def _nested_tensor_debug_payload(tensor: torch.Tensor, *, max_items: int = 8) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "nested": tensor.is_nested,
        "shape": tuple(tensor.shape),
        "ragged_idx": getattr(tensor, "_ragged_idx", None),
    }
    if tensor.is_nested:
        try:
            payload["offsets"] = tensor.offsets().detach().cpu().tolist()[: max_items + 1]
            payload["lengths"] = tensor.offsets().diff().detach().cpu().tolist()[:max_items]
        except Exception as exc:
            payload["offsets"] = f"<unavailable:{exc}>"
        try:
            payload["values_shape"] = tuple(tensor.values().shape)
        except Exception as exc:
            payload["values_shape"] = f"<unavailable:{exc}>"
        try:
            payload["padded_shape"] = tuple(torch.nested.to_padded_tensor(tensor, 0).shape)
        except Exception as exc:
            payload["padded_shape"] = f"<unavailable:{exc}>"
    return payload


def assign_non_tensor_data(tensor_dict: TensorDict, key, val):
    """Assign a single non-tensor value to a TensorDict.

    Wraps the value in NonTensorData so it can be stored alongside tensors
    in the TensorDict. Use this for scalar metadata or simple non-tensor values.

    Args:
        tensor_dict: The TensorDict to assign to.
        key: The key under which to store the value.
        val: Any non-tensor value to store (e.g., string, int, dict).

    Raises:
        AssertionError: If tensor_dict is not a TensorDict.

    Example:
        >>> td = TensorDict({"obs": torch.randn(3, 4)}, batch_size=[3])
        >>> assign_non_tensor_data(td, "experiment_name", "run_001")
    """
    assert isinstance(tensor_dict, TensorDict), "input dict must be a TensorDict"
    tensor_dict[key] = NonTensorData(val)


def assign_non_tensor_stack(tensor_dict: TensorDict, key, val: list):
    """Assign a list with potentially nested structures (lists, dicts, etc.) to TensorDict.

    This function handles complex nested data structures like:
    - Lists of lists: [[], [0.5, 0.8], [0.9]]
    - Lists of dicts: [{"acc": 1.0}, {"acc": 0.0}]
    - Lists of lists of dicts: [[{"content": "...", "role": "user"}]]

    These structures are wrapped in NonTensorStack so TensorDict can handle them correctly.

    Args:
        tensor_dict: The TensorDict to assign to
        key: The key to assign the value under
        val: A list containing potentially nested structures

    Example:
        >>> td = TensorDict({}, batch_size=[])
        >>> turn_scores = [[], [0.5, 0.8], [0.9]]
        >>> assign_non_tensor_stack(td, "turn_scores", turn_scores)
        >>> # Now td["turn_scores"] contains the nested data
    """
    # Convert list to NonTensorStack to handle nested structures
    # This wraps each item in NonTensorData to preserve complex objects
    # TODO(petersh6): can convert back to val directly if we are not accessing .data from the NonTensorStack
    assert isinstance(tensor_dict, TensorDict), "input dict must be a TensorDict"
    tensor_dict[key] = NonTensorStack.from_list([NonTensorData(item) for item in val])


def assign_non_tensor(tensor_dict: TensorDict, **kwargs):
    """Assign non-tensor data to a TensorDict.

    Automatically detects if the value is a list with nested structures and uses
    the appropriate assignment method (NonTensorData for simple values,
    NonTensorStack for lists with nested structures).

    Args:
        tensor_dict: The TensorDict to assign to
        **kwargs: Key-value pairs where values can be:
            - Simple values (stored as NonTensorData)
            - Lists with nested structures (stored as NonTensorStack)

    Example:
        >>> td = TensorDict({"obs": torch.randn(3, 4)}, batch_size=[3])
        >>> assign_non_tensor(
        ...     tensor_dict=td,
        ...     metadata="experiment_1",  # Simple value
        ...     turn_scores=[[], [0.5, 0.8], [0.9]]  # Nested list
        ... )
    """
    assert isinstance(tensor_dict, TensorDict), "input dict must be a TensorDict"
    for key, val in kwargs.items():
        if isinstance(val, (NonTensorData | NonTensorStack)):
            tensor_dict[key] = val
        elif isinstance(val, list):
            # For lists, use NonTensorStack
            assign_non_tensor_stack(tensor_dict=tensor_dict, key=key, val=val)
        else:
            # For non-list values, use NonTensorData
            assign_non_tensor_data(tensor_dict=tensor_dict, key=key, val=val)
    return tensor_dict


def unwrap_non_tensor_data(data):
    """Unwrap a NonTensorData object to get the underlying value.

    If the input is a NonTensorData wrapper, extracts and returns the
    underlying data. Otherwise, returns the input unchanged.

    Args:
        data: Either a NonTensorData object or any other value.

    Returns:
        The unwrapped data if input was NonTensorData, otherwise the
        original input unchanged.

    Example:
        >>> wrapped = NonTensorData("hello")
        >>> unwrap_non_tensor_data(wrapped)
        'hello'
        >>> unwrap_non_tensor_data(42)  # Non-wrapped value
        42
    """
    if isinstance(data, NonTensorData):
        return data.data
    return data


def get_non_tensor_data(data: TensorDict, key: str, default):
    """Retrieve and unwrap non-tensor data from a TensorDict.

    Fetches the value for the given key from the TensorDict and automatically
    unwraps it if it's stored as NonTensorData.

    Args:
        data: The TensorDict to retrieve from.
        key: The key to look up.
        default: Value to return if the key is not found.

    Returns:
        The unwrapped value if the key exists and was wrapped in NonTensorData,
        the raw value if it wasn't wrapped, or the default if key not found.

    Example:
        >>> td = TensorDict({}, batch_size=[])
        >>> assign_non_tensor_data(td, "config", {"lr": 0.01})
        >>> get_non_tensor_data(td, "config", None)
        {'lr': 0.01}
        >>> get_non_tensor_data(td, "missing", "default_value")
        'default_value'
    """
    output = data.get(key, default)
    return unwrap_non_tensor_data(output)


def concat_nested_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate multiple nested tensors along the batch dimension.

    Takes a list of nested tensors with jagged layout and concatenates them
    into a single nested tensor. Each input tensor must have 2 or more dimensions and be contiguous.

    Args:
        tensors: List of nested tensors to concatenate. All tensors must
            be nested, contiguous, and have 2 or more dimensions.

    Returns:
        A new nested tensor with jagged layout containing all rows from
        the input tensors concatenated along dimension 0.

    Raises:
        AssertionError: If any tensor is not nested, not contiguous, or
            doesn't have 2 or more dimensions.

    Example:
        >>> t1 = torch.nested.as_nested_tensor([torch.randn(3), torch.randn(5)], layout=torch.jagged)
        >>> t2 = torch.nested.as_nested_tensor([torch.randn(2), torch.randn(4)], layout=torch.jagged)
        >>> result = concat_nested_tensors([t1, t2])
        >>> # result contains 4 rows: lengths [3, 5, 2, 4]
    """
    for tensor in tensors:
        assert tensor.is_nested and tensor.is_contiguous()
    unbind_tensors = []
    for tensor in tensors:
        assert len(tensor.shape) >= 2, f"nested tensor must have 2 or more dimensions. Got {tensor.shape}"
        unbind_tensor = tensor.unbind(0)
        unbind_tensors.extend(list(unbind_tensor))

    tensor = torch.nested.as_nested_tensor(unbind_tensors, layout=torch.jagged)
    return tensor


def concat_tensordict_with_none_bsz(data: list[TensorDict]):
    """Handle concatenation of TensorDicts with empty batch size.

    For TensorDicts that contain only metadata (NonTensorData) with no batch
    dimension, returns the first TensorDict as the concatenation result.

    Args:
        data: List of TensorDicts, each with empty batch_size (batch_size=[]).

    Returns:
        The first TensorDict from the list, as metadata concatenation
        simply preserves the first instance.

    Raises:
        AssertionError: If any TensorDict has a non-empty batch_size.

    Note:
        This is used internally by concat_tensordict when handling
        TensorDicts that contain only non-tensor metadata.
    """
    for d in data:
        assert len(d.batch_size) == 0
    # directly return the first meta info
    return data[0]


def concat_tensordict(data: list[TensorDict]) -> TensorDict:
    """Concatenate multiple TensorDicts along dimension zero.

    Combines a list of TensorDicts into a single TensorDict by concatenating
    all tensors along the batch dimension (dim=0). Handles nested tensors
    specially by unbinding and rebinding them.

    Args:
        data: List of TensorDicts to concatenate. All TensorDicts must have
            the same keys and the same set of nested tensor keys.

    Returns:
        A new TensorDict containing concatenated tensors from all inputs.

    Raises:
        AssertionError: If data is empty or if TensorDicts have inconsistent
            nested tensor keys.

    Note:
        - For TensorDicts with empty batch_size, returns the first one
        - Nested tensors are handled specially via concat_nested_tensors
        - Regular tensors use TensorDict.cat for efficient concatenation
    """
    assert len(data) > 0, "Must have at least one tensordict"

    # Find nested tensor keys from the first tensordict
    nested_tensor_keys = {key for key, value in data[0].items() if isinstance(value, torch.Tensor) and value.is_nested}

    if not nested_tensor_keys:
        if len(data[0].batch_size) == 0:
            return concat_tensordict_with_none_bsz(data)
        # if batch size is None (only contain NonTensorData)
        return TensorDict.cat(data, dim=0)

    # Create a list of tensordicts containing only non-nested tensors for concatenation
    regular_tds = []
    for td in data:
        current_nested_keys = {k for k, v in td.items() if isinstance(v, torch.Tensor) and v.is_nested}
        assert current_nested_keys == nested_tensor_keys, "All tensordicts must have the same set of nested tensors."

        # Create a new TensorDict with non-nested items without modifying the original
        regular_items = {k: v for k, v in td.items() if k not in nested_tensor_keys}
        regular_tds.append(TensorDict(regular_items, batch_size=td.batch_size, device=td.device))

    # Concatenate the regular tensordicts
    output = TensorDict.cat(regular_tds, dim=0)

    # Concatenate and add nested tensors to the output
    for key in nested_tensor_keys:
        nested_tensors_to_concat = [td[key] for td in data]
        output[key] = concat_nested_tensors(nested_tensors_to_concat)

    return output


def chunk_tensordict(td: TensorDict, chunks: int) -> list[TensorDict]:
    """Split a TensorDict into equal-sized chunks with special nested tensor handling.

    Divides a TensorDict into the specified number of chunks along the batch
    dimension. Handles NestedTensors specially since TensorDict.chunk() doesn't
    support jagged tensors.

    Args:
        td: The TensorDict to split.
        chunks: Number of chunks to create. Must evenly divide len(td).

    Returns:
        List of TensorDicts, each containing a portion of the original data.

    Raises:
        AssertionError: If td is not a TensorDict or if its length is not
            evenly divisible by chunks.

    Note:
        PyTorch ``unbind(dim=0)`` on 3D+ jagged NestedTensors has a bug where
        ``split_with_sizes`` is applied to the wrong dimension of the internal
        ``_values`` tensor.  For example, mRoPE ``position_ids`` with per-sample
        shape ``(4, seq_len)`` becomes a 3D jagged NestedTensor
        ``[B, *(ragged=4), seq_len]``; ``_values`` is ``[B*4, seq_len]`` and
        ``unbind`` erroneously splits dimension 1 (``seq_len``) instead of
        dimension 0, causing::

            RuntimeError: split_with_sizes expects split_sizes to sum exactly
            to <seq_len>, but got split_sizes=[4, 4, ...]

        2D jagged NestedTensors (e.g. ``input_ids``, ``loss_mask``) are
        unaffected — ``unbind(dim=0)`` works correctly for them.

        The workaround: try ``unbind`` first (fast path for 2D); on failure,
        fall back to ``to_padded_tensor`` → ``chunk`` → reconstruct per-chunk
        NestedTensors using the original ragged lengths from ``offsets``.

        See https://github.com/pytorch/pytorch/issues/153238
    """
    assert isinstance(td, TensorDict) and len(td) % chunks == 0, (
        f"expecting td with length divisible by chunks, but got {len(td)} and {chunks}"
    )
    chunk_size = len(td) // chunks
    nested_keys = {key for key, val in td.items() if isinstance(val, torch.Tensor) and val.is_nested}
    new_td = TensorDict(
        {k: v for k, v in td.items() if k not in nested_keys}, batch_size=td.batch_size, device=td.device
    )

    tds = new_td.chunk(chunks=chunks)
    for key in nested_keys:
        nt = td[key]
        ragged_idx = getattr(nt, "_ragged_idx", 1)
        ragged_dim = ragged_idx - 1
        if key == "position_ids":
            _maybe_log_mrope_position_ids_debug(
                "chunk_input",
                chunks=chunks,
                chunk_size=chunk_size,
                **_nested_tensor_debug_payload(nt),
            )
        try:
            tensors = nt.unbind(dim=0)
        except RuntimeError:
            padded = nt.to_padded_tensor(0)
            padded_chunks = padded.chunk(chunks, dim=0)
            offsets = nt.offsets()
            lengths = offsets.diff().tolist()
            if key == "position_ids":
                _maybe_log_mrope_position_ids_debug(
                    "chunk_fallback_to_padded",
                    padded_shape=tuple(padded.shape),
                    lengths=lengths[:8],
                    ragged_idx=ragged_idx,
                    error="unbind RuntimeError",
                )
            for i, chunk_td in enumerate(tds):
                chunk_lengths = lengths[i * chunk_size : (i + 1) * chunk_size]
                chunk_tensors = []
                for j, seq_len in enumerate(chunk_lengths):
                    padded_row = padded_chunks[i][j]
                    slices = [slice(None)] * padded_row.ndim
                    slices[ragged_dim] = slice(0, seq_len)
                    tensor = padded_row[tuple(slices)]
                    if ragged_idx != 1 and _is_mrope_position_ids_row(tensor):
                        tensor = _mrope_position_ids_row_for_jagged_storage(tensor, seq_len=seq_len)
                    chunk_tensors.append(tensor)
                if ragged_idx != 1 and len(chunk_tensors) == 1 and _is_mrope_position_ids_row(chunk_tensors[0]):
                    chunk_td[key] = normalize_single_mrope_position_ids(chunk_tensors[0]).unsqueeze(0).contiguous()
                    if key == "position_ids":
                        _maybe_log_mrope_position_ids_debug(
                            "chunk_output_dense_single",
                            chunk=i,
                            shape=tuple(chunk_td[key].shape),
                            chunk_lengths=chunk_lengths,
                        )
                    continue
                nested = torch.nested.as_nested_tensor(chunk_tensors, layout=torch.jagged)
                if ragged_idx != 1 and not all(_is_mrope_position_ids_row(tensor) for tensor in chunk_tensors):
                    nested._ragged_idx = ragged_idx
                chunk_td[key] = nested
                if key == "position_ids":
                    _maybe_log_mrope_position_ids_debug(
                        "chunk_output_nested",
                        chunk=i,
                        chunk_lengths=chunk_lengths,
                        row_shapes=[tuple(tensor.shape) for tensor in chunk_tensors[:4]],
                        **_nested_tensor_debug_payload(nested),
                    )
            continue

        for i, chunk_td in enumerate(tds):
            chunk_tensors = list(tensors[i * chunk_size : (i + 1) * chunk_size])
            if key == "position_ids":
                _maybe_log_mrope_position_ids_debug(
                    "chunk_unbind_rows",
                    chunk=i,
                    row_shapes=[tuple(tensor.shape) for tensor in chunk_tensors[:4]],
                )
            if ragged_idx != 1:
                normalized_chunk_tensors = []
                for tensor in chunk_tensors:
                    if _is_mrope_position_ids_row(tensor):
                        tensor = _mrope_position_ids_row_for_jagged_storage(tensor)
                    normalized_chunk_tensors.append(tensor)
                chunk_tensors = normalized_chunk_tensors
                if len(chunk_tensors) == 1 and _is_mrope_position_ids_row(chunk_tensors[0]):
                    chunk_td[key] = normalize_single_mrope_position_ids(chunk_tensors[0]).unsqueeze(0).contiguous()
                    if key == "position_ids":
                        _maybe_log_mrope_position_ids_debug(
                            "chunk_output_dense_single",
                            chunk=i,
                            shape=tuple(chunk_td[key].shape),
                        )
                    continue
            nested = torch.nested.as_nested_tensor(chunk_tensors, layout=torch.jagged)
            if ragged_idx != 1 and not all(_is_mrope_position_ids_row(tensor) for tensor in chunk_tensors):
                nested._ragged_idx = ragged_idx
            chunk_td[key] = nested
            if key == "position_ids":
                _maybe_log_mrope_position_ids_debug(
                    "chunk_output_nested",
                    chunk=i,
                    row_shapes=[tuple(tensor.shape) for tensor in chunk_tensors[:4]],
                    **_nested_tensor_debug_payload(nested),
                )

    return tds


def get_tensordict(tensor_dict: dict[str, torch.Tensor | list], non_tensor_dict: dict = None) -> TensorDict:
    """Create a TensorDict from tensors and non-tensor data.

    Automatically handles nested structures in lists by converting them to NonTensorStack.
    This enables support for:
    - Lists of lists: [[], [0.5, 0.8], [0.9]]
    - Lists of dicts: [{"acc": 1.0}, {"acc": 0.0}]
    - Lists of lists of dicts: [[{"content": "...", "role": "user"}]]

    Args:
        tensor_dict: Dictionary of tensors and lists to include in the TensorDict
        non_tensor_dict: Dictionary of metadata to store as NonTensorData

    Returns:
        TensorDict with proper handling of nested structures

    Example:
        >>> td = get_tensordict(
        ...     tensor_dict={
        ...         "obs": torch.randn(3, 4),
        ...         "turn_scores": [[], [0.5, 0.8], [0.9]]  # Nested list
        ...     },
        ...     non_tensor_dict={"experiment": "test"}
        ... )
    """
    tensor_dict = tensor_dict.copy()
    if non_tensor_dict is None:
        non_tensor_dict = {}

    batch_size = None

    for key, val in tensor_dict.items():
        if isinstance(val, torch.Tensor) and val.is_nested:
            assert val.is_contiguous(), "Nested tensors must be contiguous. Try setting layout=torch.jagged"
            assert val.layout == torch.jagged, "Nested tensors must be jagged."

        # Skip validation for NonTensorStack as it's already properly formatted
        if isinstance(val, NonTensorStack):
            if batch_size is None:
                batch_size = len(val)
            else:
                assert len(val) == batch_size, (
                    f"Batch size of NonTensorStack {key} is not consistent with other tensors. "
                    f"Expected {batch_size}, got {len(val)}"
                )
            continue

        if isinstance(val, list | np.ndarray):
            for v in val:
                assert not isinstance(v, torch.Tensor), (
                    "Passing a list makes the data NonTensorStack, "
                    "which doesn't support torch.Tensor. Please convert to numpy first"
                )
            # Convert to NonTensorStack to handle nested structures
            tensor_dict[key] = NonTensorStack.from_list([NonTensorData(item) for item in val])

        assert isinstance(val, torch.Tensor | list | np.ndarray), (
            f"{key} -> {type(val)} isn't of 'torch.Tensor | list | np.ndarray' type"
        )

        if batch_size is None:
            batch_size = val.size(0) if isinstance(val, torch.Tensor) else len(val)
        else:
            val_batch_size = val.size(0) if isinstance(val, torch.Tensor) else len(val)
            assert val_batch_size == batch_size, (
                f"Batch size of tensor {key} is not consistent with other tensors. "
                f"Expected {batch_size}, got {val_batch_size}"
            )

    if batch_size is None:
        batch_size = []
    else:
        batch_size = [batch_size]

    for key, val in non_tensor_dict.items():
        assert key not in tensor_dict
        tensor_dict[key] = NonTensorData(val)

    return TensorDict(source=tensor_dict, batch_size=batch_size)


def index_select_tensor_dict(batch: TensorDict, indices: torch.Tensor | list[int]) -> TensorDict:
    """Select rows from a TensorDict using indices.

    Creates a new TensorDict containing only the rows specified by indices.
    Handles regular tensors, nested tensors, NonTensorStack, and NonTensorData
    appropriately.

    Args:
        batch: The TensorDict to index into. Can be None.
        indices: 1D tensor or list of integers specifying which rows to select.

    Returns:
        A new TensorDict containing only the selected rows, or None if
        batch was None.

    Raises:
        AssertionError: If indices is not 1-dimensional.

    Note:
        - Regular tensors are indexed directly
        - Nested tensors are unbound, indexed, and rebound
        - NonTensorStack is indexed by batch dimension
        - NonTensorData (scalar metadata) is preserved unchanged
    """
    if isinstance(indices, list):
        indices = torch.tensor(indices)

    assert indices.dim() == 1, "indices must be a 1D tensor"

    data_dict = {}
    batch_size = indices.shape[0]
    indices_list = [int(idx) for idx in indices.tolist()]

    def _rebuild_nested_tensor(selected_tensors: list[torch.Tensor], ragged_idx: int) -> torch.Tensor:
        if ragged_idx == 1 and selected_tensors[0].dim() == 1:
            return torch.nested.as_nested_tensor(selected_tensors, layout=torch.jagged)
        if ragged_idx != 1:
            if all(_is_mrope_position_ids_row(tensor) for tensor in selected_tensors):
                storage_tensors = [
                    _mrope_position_ids_row_for_jagged_storage(tensor) for tensor in selected_tensors
                ]
                if len(storage_tensors) == 1:
                    return normalize_single_mrope_position_ids(storage_tensors[0]).unsqueeze(0).contiguous()
                return torch.nested.as_nested_tensor(storage_tensors, layout=torch.jagged)

            normalized_tensors = []
            for tensor in selected_tensors:
                normalized_tensors.append(tensor)
            nested_tensor = torch.nested.as_nested_tensor(normalized_tensors, layout=torch.jagged)
            nested_tensor._ragged_idx = ragged_idx
            return nested_tensor

        values = torch.cat(selected_tensors, dim=ragged_idx - 1)
        lengths = torch.tensor(
            [tensor.shape[ragged_idx - 1] for tensor in selected_tensors],
            dtype=torch.long,
            device=values.device,
        )
        offsets = torch.zeros(len(selected_tensors) + 1, dtype=torch.long, device=values.device)
        torch.cumsum(lengths, dim=0, out=offsets[1:])
        nested_tensor = torch.nested.nested_tensor_from_jagged(values, offsets=offsets)
        if ragged_idx != 1:
            nested_tensor._ragged_idx = ragged_idx
        return nested_tensor

    def _index_select_nested_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 3:
            _maybe_log_mrope_position_ids_debug(
                "index_select_input",
                indices=indices_list[:8],
                **_nested_tensor_debug_payload(tensor),
            )
        if tensor.dim() <= 2:
            tensor_lst = tensor.unbind(dim=0)  # fast path for 2D jagged nested tensors
            return torch.nested.as_nested_tensor([tensor_lst[idx] for idx in indices_list], layout=torch.jagged)

        padded = tensor.to_padded_tensor(0)
        lengths = tensor.offsets().diff().tolist()
        ragged_idx = getattr(tensor, "_ragged_idx", 1)
        ragged_dim = ragged_idx - 1
        selected_tensors = []
        for idx in indices_list:
            padded_row = padded[idx]
            slices = [slice(None)] * padded_row.ndim
            slices[ragged_dim] = slice(0, lengths[idx])
            selected_tensors.append(padded_row[tuple(slices)])
        rebuilt = _rebuild_nested_tensor(selected_tensors, ragged_idx=ragged_idx)
        if tensor.dim() == 3:
            rebuilt_payload = _nested_tensor_debug_payload(rebuilt) if rebuilt.is_nested else {}
            _maybe_log_mrope_position_ids_debug(
                "index_select_output",
                selected_row_shapes=[tuple(tensor.shape) for tensor in selected_tensors[:4]],
                rebuilt_dense_shape=tuple(rebuilt.shape) if not rebuilt.is_nested else None,
                **rebuilt_payload,
            )
        return rebuilt

    if batch is not None:
        for key, tensor in batch.items():
            if isinstance(tensor, torch.Tensor) and not tensor.is_nested:
                data_dict[key] = tensor[indices]
            elif isinstance(tensor, torch.Tensor) and tensor.is_nested:
                data_dict[key] = _index_select_nested_tensor(tensor)
            else:
                # This handles NonTensorStack (indexable by batch dim) and NonTensorData (scalar metadata).
                if tensor.shape:
                    data_dict[key] = tensor[indices]
                else:
                    data_dict[key] = tensor
        selected_batch = TensorDict(source=data_dict, batch_size=batch_size)
    else:
        selected_batch = None

    return selected_batch


def union_tensor_dict(tensor_dict1: TensorDict, tensor_dict2: TensorDict) -> TensorDict:
    """Merge two TensorDicts, adding keys from the second to the first.

    Performs an in-place union of two TensorDicts. Keys from tensor_dict2
    that don't exist in tensor_dict1 are added. Keys that exist in both
    must have identical values.

    Args:
        tensor_dict1: The base TensorDict to merge into (modified in-place).
        tensor_dict2: The TensorDict whose keys will be added to tensor_dict1.

    Returns:
        The modified tensor_dict1 containing the union of both TensorDicts.

    Raises:
        AssertionError: If batch sizes don't match, or if a key exists in
            both TensorDicts with different values.

    Example:
        >>> td1 = TensorDict({"a": torch.tensor([1, 2])}, batch_size=[2])
        >>> td2 = TensorDict({"b": torch.tensor([3, 4])}, batch_size=[2])
        >>> result = union_tensor_dict(td1, td2)
        >>> list(result.keys())
        ['a', 'b']
    """
    assert tensor_dict1.batch_size == tensor_dict2.batch_size, (
        f"Two tensor dict must have identical batch size. Got {tensor_dict1.batch_size} and {tensor_dict2.batch_size}"
    )
    for key in tensor_dict2.keys():
        if key not in tensor_dict1.keys():
            # Note that there is a difference between tensor_dict2[key] and tensor_dict2.get(key)
            tensor_dict1[key] = tensor_dict2.get(key)
        else:
            if isinstance(tensor_dict2[key], torch.Tensor):
                assert tensor_dict1[key].equal(tensor_dict2[key]), (
                    f"{key} in tensor_dict1 and tensor_dict2 are not the same object"
                )
            else:
                # non-tensor
                assert tensor_dict1[key] == tensor_dict2[key], (
                    f"{key} in tensor_dict1 and tensor_dict2 are not the same object"
                )

    return tensor_dict1


def make_iterator(tensordict: TensorDict, mini_batch_size, epochs, seed=None, dataloader_kwargs=None):
    """Create an iterator that yields mini-batches from a TensorDict.

    Wraps a TensorDict in a DataLoader-style iterator that yields mini-batches
    for the specified number of epochs. Useful for training loops.

    Args:
        tensordict: The TensorDict to iterate over.
        mini_batch_size: Size of each mini-batch. Must evenly divide the
            TensorDict's batch size.
        epochs: Number of times to iterate through the entire dataset.
        seed: Optional random seed for reproducible shuffling.
        dataloader_kwargs: Optional dict of additional kwargs to pass to
            the underlying DataLoader (e.g., shuffle=True, num_workers=4).

    Returns:
        An iterator that yields TensorDict mini-batches.

    Raises:
        AssertionError: If batch size is not divisible by mini_batch_size.

    Example:
        >>> td = TensorDict({"obs": torch.randn(100, 4)}, batch_size=[100])
        >>> for batch in make_iterator(td, mini_batch_size=10, epochs=2):
        ...     # batch is a TensorDict with batch_size=[10]
        ...     pass
    """
    from torch.utils.data import DataLoader

    assert tensordict.batch_size[0] % mini_batch_size == 0, f"{tensordict.batch_size[0]} % {mini_batch_size} != 0"
    # we can directly create a dataloader from TensorDict
    if dataloader_kwargs is None:
        dataloader_kwargs = {}

    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    else:
        generator = None

    assert isinstance(dataloader_kwargs, dict)

    idx_lst = torch.arange(tensordict.shape[0])

    train_dataloader = DataLoader(
        dataset=idx_lst, batch_size=mini_batch_size, collate_fn=lambda x: x, generator=generator, **dataloader_kwargs
    )

    def get_data():
        for _ in range(epochs):
            for idx in train_dataloader:
                yield index_select_tensor_dict(tensordict, idx)

    return iter(get_data())


def assert_tensordict_eq(tensordict1: TensorDict, tensordict2: TensorDict):
    """Assert that two TensorDicts are equal.

    Performs a deep equality check between two TensorDicts, verifying that
    they have the same keys with identical values. Handles nested tensors
    by comparing their unbound components.

    Args:
        tensordict1: First TensorDict to compare.
        tensordict2: Second TensorDict to compare.

    Raises:
        AssertionError: If the TensorDicts differ in keys, value types, or
            value contents. The error message indicates what differs.

    Note:
        - Regular tensors are compared element-wise
        - Nested tensors are unbound and compared component by component
        - Non-tensor values are compared with standard equality
    """
    tensordict1_key_set = set(tensordict1.keys())
    tensordict2_key_set = set(tensordict2.keys())
    assert tensordict1_key_set == tensordict2_key_set, (
        f"key set diffs. Got {tensordict2_key_set=} vs {tensordict1_key_set=}"
    )

    for key in tensordict1.keys():
        val = tensordict1[key]
        val2 = tensordict2[key]

        assert type(val) is type(val2), f"The type of {key} must be the same. Got {type(val)} vs {type(val2)}"

        if isinstance(val, torch.Tensor):
            if val.is_nested:
                assert val.is_nested and val2.is_nested, (
                    f"Both tensors must be nested tensors. {val.is_nested=}, {val2.is_nested=}"
                )
                t1, t2 = val.unbind(), val2.unbind()
                assert len(t1) == len(t2), f"Nested tensor should have the same lengths. {len(t1)=} vs {len(t2)=}"
                for c1, c2 in zip(t1, t2, strict=True):
                    assert torch.equal(c1, c2), f"Nested tensor components have different values. {c1=} vs {c2=}"
            else:
                assert torch.all(torch.eq(val, val2)).item()
        else:
            assert val == val2


def get(tensordict: TensorDict, key: str, default=None) -> Any:
    """Get a value from a TensorDict with automatic unwrapping.

    Retrieves a value from the TensorDict and automatically converts it
    to a Python-native format:
    - Tensors are returned as-is
    - NonTensorStack is converted to a Python list
    - NonTensorData is unwrapped to its underlying value

    Args:
        tensordict: The TensorDict to retrieve from.
        key: The key to look up.
        default: Value to return if the key doesn't exist. Defaults to None.

    Returns:
        The value for the key in its native format, or default if not found.

    Example:
        >>> td = get_tensordict({"obs": torch.randn(3, 4), "labels": ["a", "b", "c"]})
        >>> get(td, "obs")  # Returns torch.Tensor
        >>> get(td, "labels")  # Returns ["a", "b", "c"] as a list
        >>> get(td, "missing", "default")  # Returns "default"
    """
    if key not in tensordict:
        return default

    output = tensordict.get(key)
    if isinstance(output, torch.Tensor):
        return output
    elif isinstance(output, NonTensorStack):
        return output.tolist()
    else:
        assert isinstance(output, NonTensorData)
        return output.data


def get_keys(tensordict: TensorDict, keys: Iterable[str]) -> TensorDict:
    """Extract a subset of keys from a TensorDict into a new TensorDict.

    Creates a new TensorDict containing only the specified keys. Values
    are properly categorized as tensor or non-tensor data.

    Args:
        tensordict: The source TensorDict.
        keys: Iterable of key names to extract.

    Returns:
        A new TensorDict containing only the specified keys with their values.

    Raises:
        KeyError: If any key in keys doesn't exist in the tensordict.

    Example:
        >>> td = get_tensordict({"a": torch.randn(3), "b": torch.randn(3), "c": torch.randn(3)})
        >>> subset = get_keys(td, ["a", "c"])
        >>> list(subset.keys())
        ['a', 'c']
    """
    tensor_output = {}
    non_tensor_output = {}
    for key in keys:
        if key not in tensordict.keys():
            raise KeyError(f"key {key} not in tensordict")
        output = tensordict.get(key)
        if isinstance(output, torch.Tensor):
            tensor_output[key] = output
        elif isinstance(output, NonTensorStack):
            tensor_output[key] = output.tolist()
        else:
            assert isinstance(output, NonTensorData)
            non_tensor_output[key] = output.data

    return get_tensordict(tensor_output, non_tensor_output)


def pop(tensordict: TensorDict, key: str, default=None) -> Any:
    """Remove and return a value from a TensorDict with automatic unwrapping.

    Removes the specified key from the TensorDict and returns its value,
    automatically converting to Python-native format (same as get()).

    Args:
        tensordict: The TensorDict to pop from.
        key: The key to remove and return.
        default: Value to return if the key doesn't exist. Defaults to None.

    Returns:
        The value for the key in its native format, or default if not found.
        The key is removed from the TensorDict.

    Example:
        >>> td = get_tensordict({"obs": torch.randn(3, 4), "labels": ["a", "b", "c"]})
        >>> labels = pop(td, "labels")  # Returns ["a", "b", "c"], removes from td
        >>> "labels" in td.keys()
        False
    """
    _sentinel = object()
    output = tensordict.pop(key, _sentinel)
    if output is _sentinel:
        return default

    if isinstance(output, torch.Tensor):
        return output
    elif isinstance(output, NonTensorStack):
        return output.tolist()
    else:
        assert isinstance(output, NonTensorData)
        return output.data


def pop_keys(tensordict: TensorDict, keys: Iterable[str]) -> TensorDict:
    """Remove multiple keys from a TensorDict and return them as a new TensorDict.

    Removes the specified keys from the source TensorDict and creates a new
    TensorDict containing those keys and their values.

    Args:
        tensordict: The source TensorDict to pop from (modified in-place).
        keys: Iterable of key names to remove and return.

    Returns:
        A new TensorDict containing the popped keys and their values.

    Raises:
        KeyError: If any key in keys doesn't exist in the tensordict.

    Example:
        >>> td = get_tensordict({"a": torch.randn(3), "b": torch.randn(3), "c": torch.randn(3)})
        >>> popped = pop_keys(td, ["a", "c"])
        >>> list(td.keys())  # Only 'b' remains
        ['b']
        >>> list(popped.keys())
        ['a', 'c']
    """
    tensor_output = {}
    non_tensor_output = {}
    for key in keys:
        if key not in tensordict.keys():
            raise KeyError(f"key {key} not in tensordict")
        output = tensordict.get(key)
        if isinstance(output, torch.Tensor):
            tensor_output[key] = tensordict.pop(key)
        elif isinstance(output, NonTensorStack):
            tensor_output[key] = tensordict.pop(key).tolist()
        else:
            assert isinstance(output, NonTensorData)
            non_tensor_output[key] = tensordict.pop(key)

    return get_tensordict(tensor_output, non_tensor_output)


def pad_to_divisor(data: TensorDict, size_divisor: int):
    """Pad a TensorDict's batch dimension to be divisible by a given divisor.

    If the TensorDict's length is not evenly divisible by size_divisor,
    pads the batch dimension by repeating elements from the beginning.
    Useful for ensuring even distribution across workers in distributed training.

    Args:
        data: The TensorDict to pad.
        size_divisor: The divisor that the padded length must be divisible by.

    Returns:
        tuple: A tuple containing:
            - data (TensorDict): The padded TensorDict (or original if no padding needed)
            - pad_size (int): Number of elements added as padding (0 if none)

    Raises:
        AssertionError: If data is not a TensorDict.

    Example:
        >>> td = TensorDict({"obs": torch.randn(10, 4)}, batch_size=[10])
        >>> padded, pad_size = pad_to_divisor(td, 4)
        >>> len(padded)  # 12 (next multiple of 4 after 10)
        12
        >>> pad_size
        2
    """
    assert isinstance(data, TensorDict), "data must be a TensorDict"
    if len(data) % size_divisor != 0:
        pad_size = size_divisor - len(data) % size_divisor
        padding_protos = []
        remaining_pad = pad_size
        while remaining_pad > 0:
            take_size = min(remaining_pad, len(data))
            padding_protos.append(data[:take_size])
            remaining_pad -= take_size
        data_padded = torch.cat([data] + padding_protos)
    else:
        if len(data) == 0:
            logging.warning("padding a DataProto with no item, no changed made")
        pad_size = 0
        data_padded = data
    return data_padded, pad_size


def unpad(data: TensorDict, pad_size):
    """Remove padding from a TensorDict.

    Reverses the effect of pad_to_divisor by removing the specified number
    of elements from the end of the TensorDict.

    Args:
        data: The padded TensorDict.
        pad_size: Number of padding elements to remove. If 0, returns
            data unchanged.

    Returns:
        The TensorDict with padding removed, equivalent to data[:-pad_size].

    Example:
        >>> td = TensorDict({"obs": torch.randn(12, 4)}, batch_size=[12])
        >>> unpadded = unpad(td, pad_size=2)
        >>> len(unpadded)
        10
    """
    if pad_size != 0:
        data = data[:-pad_size]
    return data


def contiguous(data: TensorDict) -> TensorDict:
    """Call contiguous on a tensor dict. The contiguous function of tensordict lib will make NonTensorStack.
    This function will always return a new tensordict

    Args:
        data: The input tensordict

    Returns:
        a tensordict that is contiguous

    """
    tensor_dict = {}
    non_tensor_dict = {}

    for key in data.keys():
        val = data.get(key)
        if isinstance(val, NonTensorData):
            non_tensor_dict[key] = val
        elif isinstance(val, NonTensorStack):
            tensor_dict[key] = val
        else:
            assert isinstance(val, torch.Tensor), f"Expect val to be a torch.Tensor. Got {type(val)}"
            tensor_dict[key] = val.contiguous()

    return get_tensordict(tensor_dict=tensor_dict, non_tensor_dict=non_tensor_dict)


def maybe_fix_3d_position_ids(data: TensorDict):
    # note for tensordict with pickle/unpickle. nested tensor in tensordict after consolidate and pickle/unpickle
    # will incur indexing error for ragged tensor. This only happens when using 3D position ids in VLMs.
    # This is likely a bug in tensordict. As a workaround, we manually set _ragged_index.
    if "position_ids" in data.keys() and data["position_ids"].dim() == 3 and data["position_ids"].is_nested:
        if data["position_ids"].shape[-1] in (3, 4):
            return
        data["position_ids"]._ragged_idx = 2


def normalize_single_mrope_position_ids(
    position_ids: torch.Tensor,
    *,
    seq_len: int | None = None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Normalize per-sample mRoPE position ids to ``(rope_dim, seq_len)``."""
    if position_ids.ndim != 2:
        raise ValueError(f"Expected 2D per-sample mRoPE position ids, got shape {tuple(position_ids.shape)}")

    valid_rope_dims = tuple(valid_rope_dims)
    candidates = (position_ids, position_ids.transpose(0, 1))
    for candidate in candidates:
        if candidate.shape[0] not in valid_rope_dims:
            continue
        if seq_len is not None and candidate.shape[1] != seq_len:
            continue
        return candidate.contiguous()

    raise ValueError(
        "Unable to normalize 2D mRoPE position ids to (rope_dim, seq_len): "
        f"input_shape={tuple(position_ids.shape)}, expected_seq={seq_len}, valid_rope_dims={valid_rope_dims}"
    )


def _mrope_position_ids_row_for_jagged_storage(
    position_ids: torch.Tensor,
    *,
    seq_len: int | None = None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Return a per-sample mRoPE row as ``(seq_len, rope_dim)`` for jagged storage."""
    canonical = normalize_single_mrope_position_ids(
        position_ids,
        seq_len=seq_len,
        valid_rope_dims=valid_rope_dims,
    )
    return canonical.transpose(0, 1).contiguous()


def normalize_dense_mrope_position_ids(
    position_ids: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Normalize dense 3D mRoPE position ids to ``(rope_dim, batch, seq_len)``."""
    if position_ids.ndim != 3:
        raise ValueError(f"Expected 3D mRoPE position ids, got shape {tuple(position_ids.shape)}")

    valid_rope_dims = tuple(valid_rope_dims)
    candidate_permutations = (
        (0, 1, 2),
        (1, 0, 2),
        (2, 0, 1),
        (0, 2, 1),
        (1, 2, 0),
        (2, 1, 0),
    )
    for perm in candidate_permutations:
        candidate = position_ids.permute(perm)
        if (
            candidate.shape[0] in valid_rope_dims
            and candidate.shape[1] == batch_size
            and candidate.shape[2] == seq_len
        ):
            return candidate.contiguous()

    _maybe_log_mrope_position_ids_debug(
        "normalize_dense_error",
        input_shape=tuple(position_ids.shape),
        expected_batch=batch_size,
        expected_seq=seq_len,
        valid_rope_dims=valid_rope_dims,
        candidate_shapes=[tuple(position_ids.permute(perm).shape) for perm in candidate_permutations],
    )
    raise ValueError(
        "Unable to normalize 3D mRoPE position ids to (rope_dim, batch, seq_len): "
        f"input_shape={tuple(position_ids.shape)}, expected_batch={batch_size}, expected_seq={seq_len}, "
        f"valid_rope_dims={valid_rope_dims}"
    )


def _is_mrope_position_ids_row(
    tensor: torch.Tensor,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> bool:
    valid_rope_dims = tuple(valid_rope_dims)
    return tensor.ndim == 2 and (tensor.shape[0] in valid_rope_dims or tensor.shape[1] in valid_rope_dims)


def _slice_and_normalize_mrope_position_ids_row(
    row: torch.Tensor,
    *,
    seq_len: int | None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    if seq_len is None:
        return normalize_single_mrope_position_ids(row, valid_rope_dims=valid_rope_dims)

    errors = []
    for dim in range(row.ndim):
        if row.shape[dim] < seq_len:
            continue
        slices = [slice(None)] * row.ndim
        slices[dim] = slice(0, seq_len)
        candidate = row[tuple(slices)]
        try:
            return normalize_single_mrope_position_ids(
                candidate,
                seq_len=seq_len,
                valid_rope_dims=valid_rope_dims,
            )
        except ValueError as exc:
            errors.append(str(exc))

    try:
        return normalize_single_mrope_position_ids(row, seq_len=seq_len, valid_rope_dims=valid_rope_dims)
    except ValueError as exc:
        errors.append(str(exc))

    raise ValueError(
        "Unable to slice nested mRoPE row to the expected sequence length: "
        f"row_shape={tuple(row.shape)}, expected_seq={seq_len}, errors={errors[:3]}"
    )


def _nested_mrope_position_ids_rows(
    position_ids: torch.Tensor,
    *,
    seq_lens: Iterable[int] | None = None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> list[torch.Tensor]:
    assert position_ids.is_nested and position_ids.dim() == 3, "Expected a 3D nested tensor for mRoPE position ids"

    lengths = [int(length) for length in seq_lens] if seq_lens is not None else None
    try:
        rows = list(position_ids.unbind(0))
        source = "unbind"
    except Exception:
        padded = torch.nested.to_padded_tensor(position_ids, 0)
        rows = [padded[idx] for idx in range(padded.shape[0])]
        source = "padded"

    if lengths is not None and len(rows) != len(lengths):
        raise ValueError(
            f"mRoPE nested rows and seq_lens disagree: rows={len(rows)}, seq_lens={len(lengths)}, "
            f"nested_shape={tuple(position_ids.shape)}"
        )

    try:
        offsets_preview = position_ids.offsets().diff().detach().cpu().tolist()[:8]
    except Exception as exc:
        offsets_preview = f"<unavailable:{exc}>"
    try:
        values_shape = tuple(position_ids.values().shape)
    except Exception as exc:
        values_shape = f"<unavailable:{exc}>"
    _maybe_log_mrope_position_ids_debug(
        "nested_rows",
        source=source,
        nested_shape=tuple(position_ids.shape),
        row_shapes=[tuple(row.shape) for row in rows[:4]],
        seq_lens=lengths[:8] if lengths is not None else None,
        offsets=offsets_preview,
        values_shape=values_shape,
        ragged_idx=getattr(position_ids, "_ragged_idx", None),
    )

    normalized_rows = []
    for idx, row in enumerate(rows):
        seq_len = lengths[idx] if lengths is not None else None
        normalized_rows.append(
            _slice_and_normalize_mrope_position_ids_row(
                row,
                seq_len=seq_len,
                valid_rope_dims=valid_rope_dims,
            )
        )
    return normalized_rows


def nested_mrope_position_ids_to_padded(
    position_ids: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    padding: int = 0,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Convert nested 3D mRoPE position ids to canonical padded ``(rope_dim, batch, seq_len)``."""
    if not position_ids.is_nested or position_ids.ndim != 3:
        raise ValueError(
            f"Expected a 3D nested tensor for mRoPE position ids, got nested={position_ids.is_nested}, "
            f"shape={tuple(position_ids.shape)}"
        )

    try:
        row_lengths = [int(length) for length in position_ids.offsets().diff().detach().cpu().tolist()]
    except Exception:
        row_lengths = [seq_len] * batch_size
    if len(row_lengths) != batch_size or max(row_lengths, default=0) > seq_len:
        row_lengths = [seq_len] * batch_size

    rows = _nested_mrope_position_ids_rows(
        position_ids,
        seq_lens=row_lengths,
        valid_rope_dims=valid_rope_dims,
    )
    if len(rows) != batch_size:
        raise ValueError(f"Expected {batch_size} mRoPE rows, got {len(rows)}")
    rope_dim = rows[0].shape[0] if rows else 3
    padded = rows[0].new_full((rope_dim, batch_size, seq_len), padding)
    for idx, row in enumerate(rows):
        if row.shape[0] != rope_dim:
            raise ValueError(f"Inconsistent mRoPE rope dims: first={rope_dim}, row{idx}={row.shape[0]}")
        if row.shape[1] > seq_len:
            raise ValueError(f"mRoPE row {idx} length {row.shape[1]} exceeds target seq_len {seq_len}")
        padded[:, idx, : row.shape[1]] = row
    return padded


def mrope_position_ids_to_padded(
    position_ids: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    padding: int = 0,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Convert nested or dense mRoPE position ids to canonical ``(rope_dim, batch, seq_len)``."""
    if position_ids.is_nested:
        return nested_mrope_position_ids_to_padded(
            position_ids,
            batch_size=batch_size,
            seq_len=seq_len,
            padding=padding,
            valid_rope_dims=valid_rope_dims,
        )
    return normalize_dense_mrope_position_ids(
        position_ids,
        batch_size=batch_size,
        seq_len=seq_len,
        valid_rope_dims=valid_rope_dims,
    )


def mrope_position_ids_values(
    position_ids: torch.Tensor,
    *,
    seq_lens: Iterable[int] | torch.Tensor | None = None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Return mRoPE position ids as ``(rope_dim, total_nnz)`` from nested or dense layouts."""
    if seq_lens is not None:
        if isinstance(seq_lens, torch.Tensor):
            lengths = [int(length) for length in seq_lens.detach().cpu().tolist()]
        else:
            lengths = [int(length) for length in seq_lens]
    else:
        lengths = None

    if position_ids.is_nested:
        if lengths is None:
            return nested_mrope_position_ids_values(position_ids)
        try:
            return nested_mrope_position_ids_values(
                position_ids,
                seq_lens=lengths,
                valid_rope_dims=valid_rope_dims,
            )
        except Exception as exc:
            try:
                padded_shape = tuple(torch.nested.to_padded_tensor(position_ids, 0).shape)
            except Exception as padded_exc:
                padded_shape = f"<unavailable:{padded_exc}>"
            try:
                offsets = position_ids.offsets().diff().detach().cpu().tolist()[:8]
            except Exception as offsets_exc:
                offsets = f"<unavailable:{offsets_exc}>"
            try:
                values_shape = tuple(position_ids.values().shape)
            except Exception as values_exc:
                values_shape = f"<unavailable:{values_exc}>"
            _maybe_log_mrope_position_ids_debug(
                "values_error",
                error=repr(exc),
                nested_shape=tuple(position_ids.shape),
                padded_shape=padded_shape,
                seq_lens=lengths[:8],
                offsets=offsets,
                values_shape=values_shape,
                ragged_idx=getattr(position_ids, "_ragged_idx", None),
            )
            raise
    else:
        if position_ids.ndim != 3:
            raise ValueError(f"Expected dense 3D mRoPE position ids, got shape {tuple(position_ids.shape)}")
        if lengths is None:
            raise ValueError("seq_lens is required for dense mRoPE position ids")
        padded = normalize_dense_mrope_position_ids(
            position_ids,
            batch_size=len(lengths),
            seq_len=max(lengths, default=0),
            valid_rope_dims=valid_rope_dims,
        )

        flattened = [padded[:, idx, :length] for idx, length in enumerate(lengths)]
        if not flattened:
            return padded.new_empty((padded.shape[0], 0))
        return torch.cat(flattened, dim=-1).contiguous()


def nested_mrope_position_ids_values(
    position_ids: torch.Tensor,
    *,
    seq_lens: Iterable[int] | None = None,
    valid_rope_dims: Iterable[int] = (3, 4),
) -> torch.Tensor:
    """Return nested 3D mRoPE position ids as a contiguous ``(rope_dim, total_nnz)`` tensor.

    Different PyTorch jagged tensor implementations may expose 3D nested tensor storage in
    different internal layouts. Instead of relying on ``values()``, rebuild the flattened
    tensor from the padded logical view so downstream VLM code always receives a stable
    ``(rope_dim, total_nnz)`` layout before reshaping to ``(rope_dim, 1, total_nnz)``.
    """
    rows = _nested_mrope_position_ids_rows(
        position_ids,
        seq_lens=seq_lens,
        valid_rope_dims=valid_rope_dims,
    )
    flattened = rows
    if not flattened:
        try:
            return position_ids.values().new_empty((3, 0))
        except Exception:
            return torch.empty((3, 0))
    return torch.cat(flattened, dim=-1).contiguous()


def list_of_dict_to_tensordict(list_of_dicts: list[dict[str, Any]]) -> TensorDict:
    """
    Create a TensorDict from a list of dict of tensors and non_tensors.
    Note that this requires tensordict version at least 0.10
    """
    assert parse_version(tensordict.__version__) >= parse_version("0.10"), (
        "Storing non-tensor data in TensorDict at least requires tensordict version 0.10"
    )

    assert len(list_of_dicts) > 0

    keys = list_of_dicts[0].keys()
    dict_of_lists = {key: [d[key] for d in list_of_dicts] for key in keys}
    batch_size = len(list_of_dicts)

    final_data = {
        key: (
            torch.stack(val_list)
            if val_list
            and all(isinstance(item, torch.Tensor) for item in val_list)
            and all(item.shape == val_list[0].shape for item in val_list)
            else (
                torch.nested.as_nested_tensor(val_list, layout=torch.jagged)
                if val_list and all(isinstance(item, torch.Tensor) for item in val_list)
                else NonTensorStack(*val_list)
            )
        )
        for key, val_list in dict_of_lists.items()
    }

    td = TensorDict(final_data, batch_size=[batch_size])

    return td
