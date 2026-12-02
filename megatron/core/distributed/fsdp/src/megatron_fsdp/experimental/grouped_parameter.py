# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Map a high-precision TE grouped parameter onto ordinary FSDP row storage.

The optimizer owns one dense matrix. TE keeps its original grouped Parameter
and expert metadata, rebound to gathered storage before each compute phase.
Quantized primary parameters need a separate scale-plane contract and are
deliberately rejected by this initial adapter.
"""

from dataclasses import dataclass

import torch

try:
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
except ImportError:
    # Ordinary parameters must keep working with TE versions predating GroupedTensor.
    GroupedTensor = ()


@dataclass(frozen=True)
class ExpertShardSlice:
    """One expert's intersection with a rank-local slice of the packed parameter."""

    expert_index: int
    expert_offset: int
    shard_offset: int
    numel: int


@dataclass(frozen=True)
class GroupedParameterLayout:
    """Logical expert matrices sharing one contiguous, row-shardable parameter."""

    num_experts: int
    expert_shape: tuple[int, int]

    @classmethod
    def from_parameter(cls, parameter: torch.Tensor) -> "GroupedParameterLayout | None":
        if not isinstance(parameter, GroupedTensor):
            return None
        if parameter.quantizer is not None:
            raise ValueError("MFSDP grouped parameters currently require high-precision storage.")
        shapes = parameter.tensor_shapes
        if (
            not shapes
            or len(shapes) != parameter.num_tensors
            or len(shapes[0]) != 2
            or any(shape != shapes[0] for shape in shapes)
            or min(shapes[0]) <= 0
        ):
            raise ValueError("MFSDP grouped parameters require equal, nonempty expert matrices.")
        if parameter.is_meta:
            raise ValueError("Materialize grouped parameters before applying MFSDP.")
        if parameter.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"Unsupported grouped parameter dtype: {parameter.dtype}.")
        if parameter.rowwise_data is None or not parameter.rowwise_data.is_contiguous():
            raise ValueError("MFSDP grouped parameters require contiguous rowwise storage.")
        return cls(parameter.num_tensors, tuple(shapes[0]))

    @property
    def storage_shape(self) -> torch.Size:
        """Flatten expert and output-row axes so a shard may split an expert."""
        rows, columns = self.expert_shape
        return torch.Size((self.num_experts * rows, columns))

    def storage_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """Expose packed weights or gradients without stacking or copying experts."""
        if isinstance(tensor, GroupedTensor):
            tensor = tensor.rowwise_data
        if tensor is None or not tensor.is_contiguous():
            raise ValueError("Grouped parameter storage must be contiguous.")
        return tensor.view(self.storage_shape)

    def bind(self, parameter: torch.Tensor, storage: torch.Tensor) -> None:
        """Preserve the autograd leaf and rebind its expert views after a gather."""
        parameter.rowwise_data = self.storage_view(storage).view(-1)
        # Member views cache the previous gather allocation. Rebuild them lazily.
        parameter.quantized_tensors = None

    def expert_view(self, full_storage: torch.Tensor, expert_index: int) -> torch.Tensor:
        """Return a zero-copy view for one logical expert in gathered dense storage."""
        if not 0 <= expert_index < self.num_experts:
            raise IndexError(expert_index)
        return self.storage_view(full_storage).view(self.num_experts, *self.expert_shape)[
            expert_index
        ]

    def shard_slices(self, start: int, numel: int) -> tuple[ExpertShardSlice, ...]:
        """Describe partial experts even when rank boundaries bisect their matrices."""
        expert_numel = self.expert_shape[0] * self.expert_shape[1]
        if start < 0 or numel < 0 or start + numel > self.storage_shape.numel():
            raise ValueError("Shard interval lies outside the grouped parameter.")
        result = []
        for index in range(self.num_experts):
            left = max(start, index * expert_numel)
            right = min(start + numel, (index + 1) * expert_numel)
            if left < right:
                result.append(
                    ExpertShardSlice(index, left - index * expert_numel, left - start, right - left)
                )
        return tuple(result)


def parameter_storage_shape(parameter: torch.Tensor) -> torch.Size:
    """Return FSDP's physical matrix shape, preserving logical experts separately."""
    layout = GroupedParameterLayout.from_parameter(parameter)
    return parameter.shape if layout is None else layout.storage_shape


def parameter_storage_view(parameter: torch.Tensor) -> torch.Tensor:
    """Get initialization data without invoking GroupedTensor shape dispatch."""
    layout = GroupedParameterLayout.from_parameter(parameter)
    return parameter if layout is None else layout.storage_view(parameter)
