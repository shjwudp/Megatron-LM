"""Logical shard metadata for VeOmni's EP-local parameters.

The recorded dimension describes the original placement request. A requested
``Shard(1)`` can map to a backend ``Shard(0)`` over contiguous rows of a flat
tensor. Reconstructing packed weights requires the original shape and the
backend's row ordering.
"""

from __future__ import annotations

from typing import Any

from .fully_shard import fully_shard_spec


def fsdp_shard_dim(module: Any) -> int | None:
    """Uniform requested FSDP shard dimension, or ``None`` when it varies."""

    return fully_shard_spec(module).uniform_shard_dim


def whole_expert_shard0(module: Any) -> bool:
    """True when every owned parameter was explicitly placed on ``Shard(0)``.

    For an EP-local expert tensor, this placement requests whole-expert shards
    along axis zero.
    """

    spec = fully_shard_spec(module)
    return bool(spec.param_shards) and all(
        item.dim == 0 and not item.defaulted for item in spec.param_shards
    )
