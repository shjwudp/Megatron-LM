# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Logical expert views over MFSDP's dense grouped-parameter storage."""

import torch
from torch import nn
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.grouped_parameter import (
    ExpertShardSlice,
    GroupedParameterLayout,
)


def test_grouped_parameter_rebind_and_partial_expert_mapping(distributed_setup):
    """Gather rebinding preserves the leaf, replaces cached views, and maps partial experts."""
    original = torch.arange(24, device=distributed_setup.device, dtype=torch.float32)
    parameter = nn.Parameter(
        GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=3, tensor_shape=(4, 2), rowwise_data=original
        )
    )
    layout = GroupedParameterLayout.from_parameter(parameter)
    assert layout.storage_shape == (12, 2)
    assert layout.storage_view(parameter).data_ptr() == original.data_ptr()
    torch.testing.assert_close(layout.expert_view(original, 1), original[8:16].view(4, 2))
    assert layout.shard_slices(6, 6) == (
        ExpertShardSlice(expert_index=0, expert_offset=6, shard_offset=0, numel=2),
        ExpertShardSlice(expert_index=1, expert_offset=0, shard_offset=2, numel=4),
    )
    assert layout.shard_slices(24, 0) == ()

    parameter.quantized_tensors = parameter.split_into_quantized_tensors()
    replacement = original.clone().add_(100)
    identity = id(parameter)
    layout.bind(parameter, replacement)
    assert id(parameter) == identity and parameter.is_leaf and parameter.requires_grad
    assert parameter.quantized_tensors is None
    assert layout.storage_view(parameter).data_ptr() == replacement.data_ptr()
    members = parameter.split_into_quantized_tensors()
    for index, member in enumerate(members):
        torch.testing.assert_close(member, replacement.view(3, 4, 2)[index])
        assert member.data_ptr() == replacement[index * 8 :].data_ptr()
