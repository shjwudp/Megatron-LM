"""Torch FSDP2-shaped entry points backed by Megatron-FSDP v2.

The shim maps VeOmni's per-module ``fully_shard`` calls to the composable
``megatron_fsdp.experimental.fully_shard`` API. When the backend is unavailable,
the recorded contract remains available for inspection and CPU-only tests.
"""

from .checkpoint import fsdp_shard_dim, whole_expert_shard0
from .expert_view import ExpertWeightShim
from .fully_shard import finalize, fully_shard, fully_shard_spec, megatron_fully_shard_kwargs
from .module import FSDPModule
from .policy import MixedPrecisionPolicy

__all__ = [
    "ExpertWeightShim",
    "FSDPModule",
    "MixedPrecisionPolicy",
    "finalize",
    "fsdp_shard_dim",
    "fully_shard",
    "fully_shard_spec",
    "megatron_fully_shard_kwargs",
    "whole_expert_shard0",
]
