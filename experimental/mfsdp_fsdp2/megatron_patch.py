"""Detect native ``reshard_after_forward`` support on Megatron's schedule policy.

The validated backend lacks this field. For a request to keep parameters
unsharded, the shim's fallback gathers them in a post-forward hook and keeps
the backend's backward reduce-scatter in place.
"""

from __future__ import annotations

from typing import Any


def schedule_policy_supports_reshard(schedule_cls: Any) -> bool:
    fields = getattr(schedule_cls, "__dataclass_fields__", None)
    if not isinstance(fields, dict):
        return False
    return "reshard_after_forward" in fields
