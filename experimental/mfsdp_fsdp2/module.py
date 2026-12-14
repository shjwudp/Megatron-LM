"""Marker mixin so ``isinstance(module, FSDPModule)`` matches VeOmni's checks."""

from __future__ import annotations

from typing import Any


class FSDPModule:
    """Marker and post-wrap methods for modules wrapped by this shim.

    Swap the marker import along with ``fully_shard`` so VeOmni can detect
    already-wrapped modules. Gradient division is mapped to the backend's
    gradient scale. Explicit prefetch lists are recorded for inspection.
    """

    def set_modules_to_forward_prefetch(self, modules: Any) -> None:
        from .fully_shard import record_prefetch

        record_prefetch(self, modules, "forward")

    def set_modules_to_backward_prefetch(self, modules: Any) -> None:
        from .fully_shard import record_prefetch

        record_prefetch(self, modules, "backward")

    def set_gradient_divide_factor(self, factor: float) -> None:
        from .fully_shard import apply_gradient_divide_factor

        apply_gradient_divide_factor(self, factor)

    def set_reduce_scatter_divide_factor(self, factor: float) -> None:
        """Torch 2.7 name for the same EP divide as ``set_gradient_divide_factor``."""

        self.set_gradient_divide_factor(factor)

    def set_force_sum_reduction_for_comms(self, enable: bool = True) -> None:
        from .fully_shard import apply_force_sum

        apply_force_sum(self, enable)
