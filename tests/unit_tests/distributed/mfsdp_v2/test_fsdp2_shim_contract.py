"""CPU-only contract checks for mesh and shard_placement_fn plumbing.

No process group, no DeviceMesh, and no Megatron install. Parameters are
plain objects: the shim must not ask them for an EP DTensor.
"""

from __future__ import annotations

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

# The shim lives beside the Megatron package, under experimental/.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experimental"))

from mfsdp_fsdp2 import (  # noqa: E402
    FSDPModule,
    MixedPrecisionPolicy,
    backend,
    finalize,
    fsdp_shard_dim,
    fully_shard,
    fully_shard_spec,
    whole_expert_shard0,
)
from mfsdp_fsdp2.emulation import apply_emulated_last_axis
from mfsdp_fsdp2.fully_shard import _restore_shard1_flats, reset_state


class Shard:
    def __init__(self, dim: int) -> None:
        self.dim = dim


class LocalTensor:
    """Stand-in for a parameter VeOmni already sliced by dropping the EP mesh."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape

    def __getattr__(self, name: str):
        if name in {"device_mesh", "placements", "to_local"}:
            raise AssertionError(f"shim touched {name} on a local tensor")
        raise AttributeError(name)


class Mesh:
    def __init__(self, names: tuple[str, ...], numel: int | None = None) -> None:
        self.mesh_dim_names = names
        self.ndim = len(names)
        self._numel = numel

    def size(self) -> int:
        if self._numel is None:
            raise TypeError("mesh size is unknown")
        return self._numel


class Castable:
    """Floating parameter or activation whose ``.to`` records the compute dtype."""

    def __init__(self, dtype: str, floating: bool = True) -> None:
        self.dtype = dtype
        self._floating = floating

    def is_floating_point(self) -> bool:
        return self._floating

    def to(self, dtype: str) -> "Castable":
        if self._floating:
            self.dtype = dtype
        return self


class Node:
    def __init__(
        self, params: dict[str, LocalTensor], children: dict[str, Node] | None = None
    ) -> None:
        self._params = params
        self._children = children or {}

    def children(self):
        return list(self._children.values())

    def modules(self):
        yield self
        for child in self.children():
            yield from child.modules()

    def named_parameters(self, prefix: str = ""):
        for name, param in self._params.items():
            yield prefix + name, param
        for child_name, child in self._children.items():
            yield from child.named_parameters(f"{prefix}{child_name}.")


def _mock_parameter_placements(_backend, *, dp_axes, parameter, **_unused):
    return dp_axes, parameter


class ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        reset_state()
        self.addCleanup(reset_state)
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(backend, "_CACHED", backend._MISSING))
        patches.enter_context(patch.object(backend, "_import_first", return_value=None))

    def test_backend_symbol_is_absent_without_megatron(self) -> None:
        self.assertIsNone(backend.load_backend())

    def test_expert_shard1_on_ep_fsdp_uses_the_local_parameter(self) -> None:
        weight = LocalTensor((32, 128))
        seen: list[LocalTensor] = []

        def place(param: LocalTensor) -> Shard:
            seen.append(param)
            return Shard(1)

        experts = Node({"weight": weight})
        mesh = Mesh(("ep_fsdp",), numel=4)
        fully_shard(experts, mesh=mesh, reshard_after_forward=True, shard_placement_fn=place)

        spec = fully_shard_spec(experts)
        self.assertIs(seen[0], weight)
        self.assertNotIn("device_mesh", vars(weight))
        self.assertEqual(weight.shape, (32, 128))
        self.assertIs(spec.mesh, mesh)
        self.assertEqual(spec.parameter_shard_dims, {"weight": 1})
        self.assertFalse(spec.param_shards[0].defaulted)
        self.assertEqual(spec.uniform_shard_dim, 1)
        self.assertEqual(spec.axis_placements[0].name, "ep_fsdp")
        self.assertEqual(spec.axis_placements[0].kind, "shard")
        self.assertEqual(spec.axis_placements[0].dim, 1)
        self.assertEqual(spec.gaps, ())
        self.assertEqual(spec.backend, "stub")
        self.assertFalse(spec.dispatched)
        self.assertIn("shard1_flattened", spec.notes)
        self.assertEqual(spec.shard1_flats[0].original_shape, (32, 128))
        self.assertEqual(spec.shard1_flats[0].flat_shape, (32 * 128,))
        self.assertIsInstance(experts, FSDPModule)
        kwargs = spec.megatron_kwargs
        self.assertIsNotNone(kwargs)
        assert kwargs is not None
        self.assertIs(kwargs["mesh"], mesh)
        self.assertEqual(kwargs["placements"]["dp_axes"], ("ep_fsdp",))
        self.assertEqual(kwargs["placements"]["parameter"], (("shard", 0),))
        self.assertEqual(kwargs["placements"]["gradient"], (("shard", 0),))
        self.assertEqual(kwargs["placements"]["optimizer"], (("shard", 0),))
        self.assertEqual(kwargs["mixed_precision_policy"], {})

    def test_none_placement_defaults_to_shard0_and_skips_child_params(self) -> None:
        expert_weight = LocalTensor((32, 128))
        attn = LocalTensor((128, 128))
        experts = Node({"weight": expert_weight})
        layer = Node({"attn": attn}, {"experts": experts})
        ep_mesh = Mesh(("ep_fsdp",), numel=4)
        fsdp_mesh = Mesh(("dp_shard",))

        fully_shard(
            experts,
            mesh=ep_mesh,
            reshard_after_forward=True,
            shard_placement_fn=lambda param: Shard(1),
        )

        def place_layer(param: LocalTensor):
            if param is expert_weight:
                raise AssertionError("parent placement saw an expert-owned local tensor")
            return None

        fully_shard(
            layer,
            mesh=fsdp_mesh,
            reshard_after_forward=True,
            mp_policy=MixedPrecisionPolicy(reduce_dtype="float32"),
            shard_placement_fn=place_layer,
        )

        layer_spec = fully_shard_spec(layer)
        self.assertEqual(layer_spec.parameter_shard_dims, {"attn": 0})
        self.assertTrue(layer_spec.param_shards[0].defaulted)
        self.assertEqual(layer_spec.gaps, ())
        self.assertEqual(
            layer_spec.megatron_kwargs["mixed_precision_policy"],
            {"main_grads_dtype": "float32", "grad_comm_dtype": "float32"},
        )

    def test_root_omit_does_not_reshard_and_does_not_reclaim_children(self) -> None:
        expert_weight = LocalTensor((32, 128))
        attn = LocalTensor((128, 128))
        embed = LocalTensor((10, 128))
        experts = Node({"weight": expert_weight})
        layer = Node({"attn": attn}, {"experts": experts})
        root = Node({"embed": embed}, {"layer": layer})
        ep_mesh = Mesh(("ep_fsdp",), numel=4)
        fsdp_mesh = Mesh(("dp_shard",))

        fully_shard(
            experts, mesh=ep_mesh, reshard_after_forward=True, shard_placement_fn=lambda p: Shard(1)
        )
        fully_shard(
            layer, mesh=fsdp_mesh, reshard_after_forward=True, shard_placement_fn=lambda p: None
        )
        fully_shard(root, mesh=fsdp_mesh, shard_placement_fn=lambda p: None)

        root_spec = fully_shard_spec(root)
        self.assertIsNone(root_spec.reshard_after_forward)
        self.assertIs(root_spec.effective_reshard_after_forward, False)
        self.assertEqual(root_spec.parameter_shard_dims, {"embed": 0})
        self.assertNotIn("reshard_after_forward", root_spec.gaps)
        self.assertEqual(root_spec.gaps, ())
        self.assertIsNotNone(root_spec.megatron_kwargs)
        self.assertTrue(root_spec.keep_unsharded_between)
        self.assertTrue(root_spec.reduce_scatter)
        self.assertEqual(root_spec.reshard_emulation, "unshard_after_forward")
        self.assertTrue(root_spec.finalize_reached)
        self.assertFalse(root_spec.dispatched)
        expert_spec = fully_shard_spec(experts)
        layer_spec = fully_shard_spec(layer)
        self.assertIs(expert_spec.effective_reshard_after_forward, True)
        self.assertIs(layer_spec.effective_reshard_after_forward, True)
        self.assertFalse(expert_spec.keep_unsharded_between)
        self.assertTrue(expert_spec.reduce_scatter)
        self.assertIsNotNone(expert_spec.megatron_kwargs)
        self.assertTrue(expert_spec.finalize_reached)

    def test_explicit_false_keeps_params_and_still_reduce_scatters(self) -> None:
        class Hold(Node):
            def __init__(self, params: dict[str, LocalTensor]) -> None:
                super().__init__(params)
                self.unshard_calls = 0
                self.reshard_calls = 0
                self.hooks: list[object] = []

            def unshard(self) -> None:
                self.unshard_calls += 1

            def reshard(self) -> None:
                self.reshard_calls += 1

            def register_forward_hook(self, hook: object) -> None:
                self.hooks.append(hook)

        first = Hold({"w": LocalTensor((4, 4))})
        second = Node({"w": LocalTensor((4, 4))})
        mesh = Mesh(("dp_shard",))
        fully_shard(first, mesh=mesh, reshard_after_forward=False)
        spec = fully_shard_spec(first)
        self.assertNotIn("reshard_after_forward", spec.gaps)
        self.assertIsNotNone(spec.megatron_kwargs)
        self.assertTrue(spec.keep_unsharded_between)
        self.assertTrue(spec.reduce_scatter)
        self.assertNotIn(spec.unshard_hook, first.hooks)
        self.assertEqual(spec.unshard_hook(first, (), "out"), "out")
        self.assertEqual(first.unshard_calls, 1)
        self.assertEqual(first.reshard_calls, 0)
        self.assertTrue(spec.held_unsharded_after_forward)
        fully_shard(Node({"e": LocalTensor((2, 2))}), mesh=mesh)
        self.assertIs(first.hooks[-1], spec.unshard_hook)
        fully_shard(second, mesh=mesh, reshard_after_forward=True)
        self.assertEqual(fully_shard_spec(second).gaps, ())
        self.assertFalse(fully_shard_spec(second).keep_unsharded_between)

    def test_mixed_shard_dims_send_shard0_and_reject_the_rest(self) -> None:
        import importlib

        import mfsdp_fsdp2.backend as backend_mod

        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        hidden = LocalTensor((8, 8))
        bias = LocalTensor((4, 8))
        hidden.kind = "hidden"
        bias.kind = "bias"

        class ParameterModule:
            def __init__(self, params: dict[str, LocalTensor]) -> None:
                self._parameters = dict(params)

            def named_parameters(self, prefix: str = ""):
                for name, param in self._parameters.items():
                    yield prefix + name, param

            def children(self):
                return []

            def modules(self):
                yield self

        def place(param: LocalTensor) -> Shard:
            return Shard(1 if param.kind == "hidden" else 0)

        module = ParameterModule({"hidden": hidden, "bias": bias})
        fully_shard(
            module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True, shard_placement_fn=place
        )
        spec = fully_shard_spec(module)
        self.assertEqual(spec.parameter_shard_dims, {"hidden": 1, "bias": 0})
        self.assertIsNone(spec.uniform_shard_dim)
        self.assertEqual(spec.withheld_param_ids, frozenset({id(hidden)}))
        self.assertEqual(spec.megatron_kwargs["placements"]["parameter"], (("shard", 0),))
        self.assertNotIn("per_parameter_shard_dim", spec.gaps)

        class NullContext:
            def __enter__(self) -> "NullContext":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        class FakeBackend:
            def __init__(self) -> None:
                self.seen: list[tuple[str, ...]] = []

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, wrapped: ParameterModule, **_kwargs: object) -> None:
                self.seen.append(tuple(wrapped._parameters))

        backend = FakeBackend()
        old_cached = backend_mod._CACHED
        old_build = fully_shard_mod._dispatch_placements
        backend_mod._CACHED = backend
        fully_shard_mod._dispatch_placements = _mock_parameter_placements
        try:
            with self.assertRaises(ValueError) as caught:
                finalize()
        finally:
            backend_mod._CACHED = old_cached
            fully_shard_mod._dispatch_placements = old_build
        self.assertIn("shard dim 1", str(caught.exception))
        self.assertIn("left unsharded", str(caught.exception))
        self.assertEqual(spec.gaps, ("shard_dim_unsupported",))
        self.assertTrue(spec.dispatched)
        self.assertEqual(backend.seen, [("bias",)])
        self.assertIn("hidden", module._parameters)
        self.assertIs(module._parameters["hidden"], hidden)

    def test_mixed_nonzero_dims_are_not_sent_as_shard0(self) -> None:
        hidden = LocalTensor((8, 8))
        other = LocalTensor((4, 8))
        hidden.kind = "hidden"
        other.kind = "other"
        module = Node({"hidden": hidden, "other": other})

        def place(param: LocalTensor) -> Shard:
            return Shard(1 if param.kind == "hidden" else 2)

        fully_shard(
            module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True, shard_placement_fn=place
        )
        spec = fully_shard_spec(module)
        self.assertIsNone(spec.megatron_kwargs)
        self.assertEqual(spec.gaps, ("shard_dim_unsupported",))
        self.assertIn("no_shard0_subset", spec.notes)
        with self.assertRaises(ValueError) as caught:
            finalize()
        self.assertIn("shard dim 1, 2", str(caught.exception))
        self.assertFalse(spec.dispatched)
        self.assertEqual(hidden.shape, (8, 8))
        self.assertEqual(other.shape, (4, 8))

    def test_shard1_flattens_for_megatron_and_restores_rank(self) -> None:
        import importlib

        import mfsdp_fsdp2.backend as backend_mod

        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        weight = LocalTensor((1, 8))
        extra = LocalTensor((2, 4, 8))

        class NullContext:
            def __enter__(self) -> "NullContext":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        class FakeBackend:
            def __init__(self) -> None:
                self.seen: list[tuple[str, tuple[int, ...]]] = []
                self.placements: list[object] = []

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, wrapped: Node, **kwargs: object) -> None:
                placements = kwargs["placements"]
                assert isinstance(placements, tuple)
                self.placements.append(placements[1])
                for name, param in wrapped.named_parameters():
                    self.seen.append((name, tuple(param.shape)))
                    packed = (param.shape[0] // self.group,) + tuple(param.shape[1:])
                    param.shape = packed

        single = Node({"weight": weight})
        fully_shard(
            single,
            mesh=Mesh(("ep_fsdp",), numel=4),
            reshard_after_forward=True,
            shard_placement_fn=lambda _param: Shard(1),
        )
        spec = fully_shard_spec(single)
        self.assertEqual(spec.uniform_shard_dim, 1)
        self.assertEqual(spec.megatron_kwargs["placements"]["parameter"], (("shard", 0),))
        self.assertEqual(spec.shard1_flats[0].flat_shape, (8,))
        self.assertEqual(weight.shape, (1, 8))

        ranked = Node({"weight": extra})
        fully_shard(
            ranked,
            mesh=Mesh(("ep_fsdp",), numel=2),
            reshard_after_forward=True,
            shard_placement_fn=lambda _param: Shard(1),
        )
        self.assertEqual(fully_shard_spec(ranked).shard1_flats[0].flat_shape, (8, 8))
        self.assertEqual(fully_shard_spec(ranked).uniform_shard_dim, 1)

        backend = FakeBackend()
        backend.group = 4
        old_cached = backend_mod._CACHED
        old_build = fully_shard_mod._dispatch_placements
        backend_mod._CACHED = backend
        fully_shard_mod._dispatch_placements = _mock_parameter_placements
        try:
            finalize()
        finally:
            backend_mod._CACHED = old_cached
            fully_shard_mod._dispatch_placements = old_build
        self.assertEqual(backend.seen, [("weight", (8,)), ("weight", (8, 8))])
        self.assertEqual(backend.placements[0], (("shard", 0),))
        self.assertEqual(weight.shape, (1, 2))
        self.assertTrue(spec.dispatched)
        self.assertEqual(spec.gaps, ())
        self.assertFalse(whole_expert_shard0(single))
        self.assertEqual(fsdp_shard_dim(single), 1)

        reset_state()
        extra = LocalTensor((2, 4, 8))
        ranked = Node({"weight": extra})
        fully_shard(
            ranked,
            mesh=Mesh(("ep_fsdp",), numel=2),
            reshard_after_forward=True,
            shard_placement_fn=lambda _param: Shard(1),
        )
        backend = FakeBackend()
        backend.group = 2
        backend_mod._CACHED = backend
        fully_shard_mod._dispatch_placements = _mock_parameter_placements
        try:
            finalize()
        finally:
            backend_mod._CACHED = old_cached
            fully_shard_mod._dispatch_placements = old_build
        self.assertEqual(backend.seen, [("weight", (8, 8))])
        self.assertEqual(extra.shape, (2, 2, 8))

    def test_shard1_restore_leaves_rebound_optimizer_weight_flat(self) -> None:
        # For one expert, the packed shape can be viewed as 3D, but the
        # backend assigns a 2D DTensor gradient to this optimizer parameter.
        original = LocalTensor((1, 16, 8))
        wrapped = Node({"weight": original})
        fully_shard(
            wrapped,
            mesh=Mesh(("ep_fsdp",), numel=2),
            reshard_after_forward=True,
            shard_placement_fn=lambda _param: Shard(1),
        )
        spec = fully_shard_spec(wrapped)
        self.assertEqual(spec.shard1_flats[0].flat_shape, (16, 8))
        # The same name is rebound by the backend; the adapter no longer owns
        # the new object. A generic shape-bearing replacement must suffice.
        replacement = LocalTensor((16, 8))
        wrapped._params["weight"] = replacement
        _restore_shard1_flats(wrapped, spec)
        self.assertIs(wrapped._params["weight"], replacement)
        self.assertEqual(replacement.shape, (16, 8))

    def test_unflattenable_shard1_is_not_packed_on_dim0(self) -> None:
        import importlib

        import mfsdp_fsdp2.backend as backend_mod

        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        vector = LocalTensor((16,))
        uneven = LocalTensor((8, 6))
        bias = LocalTensor((4, 8))
        vector.kind = "vector"
        uneven.kind = "uneven"
        bias.kind = "bias"

        class ParameterModule:
            def __init__(self, params: dict[str, LocalTensor]) -> None:
                self._parameters = dict(params)

            def named_parameters(self, prefix: str = ""):
                for name, param in self._parameters.items():
                    yield prefix + name, param

            def children(self):
                return []

            def modules(self):
                yield self

        class NullContext:
            def __enter__(self) -> "NullContext":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        class FakeBackend:
            def __init__(self) -> None:
                self.seen: list[tuple[tuple[str, tuple[int, ...]], ...]] = []

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, wrapped: ParameterModule, **_kwargs: object) -> None:
                self.seen.append(
                    tuple((name, tuple(param.shape)) for name, param in wrapped._parameters.items())
                )

        def place(param: LocalTensor) -> Shard:
            if param.kind == "bias":
                return Shard(0)
            return Shard(1)

        module = ParameterModule({"vector": vector, "uneven": uneven, "bias": bias})
        fully_shard(
            module,
            mesh=Mesh(("dp_shard",), numel=4),
            reshard_after_forward=True,
            shard_placement_fn=place,
        )
        spec = fully_shard_spec(module)
        self.assertEqual(spec.withheld_param_ids, frozenset({id(vector), id(uneven)}))
        self.assertEqual(spec.shard1_flats, ())
        self.assertIn("shard1_not_flattenable", spec.notes)
        self.assertEqual(spec.megatron_kwargs["placements"]["parameter"], (("shard", 0),))

        backend = FakeBackend()
        old_cached = backend_mod._CACHED
        old_build = fully_shard_mod._dispatch_placements
        backend_mod._CACHED = backend
        fully_shard_mod._dispatch_placements = _mock_parameter_placements
        try:
            with self.assertRaises(ValueError) as caught:
                finalize()
        finally:
            backend_mod._CACHED = old_cached
            fully_shard_mod._dispatch_placements = old_build
        self.assertIn("left unsharded", str(caught.exception))
        self.assertEqual(backend.seen, [(("bias", (4, 8)),)])
        self.assertEqual(vector.shape, (16,))
        self.assertEqual(uneven.shape, (8, 6))
        self.assertIs(module._parameters["vector"], vector)
        self.assertIs(module._parameters["uneven"], uneven)
        self.assertEqual(spec.gaps, ("shard_dim_unsupported",))

        reset_state()
        alone = Node({"weight": LocalTensor((8, 8))})
        fully_shard(
            alone,
            mesh=Mesh(("ep_fsdp",)),
            reshard_after_forward=True,
            shard_placement_fn=lambda _param: Shard(1),
        )
        alone_spec = fully_shard_spec(alone)
        self.assertIsNone(alone_spec.megatron_kwargs)
        self.assertEqual(alone_spec.uniform_shard_dim, 1)
        self.assertEqual(alone_spec.gaps, ("shard_dim_unsupported",))
        with self.assertRaises(ValueError) as unknown:
            finalize()
        self.assertIn("shard dim 1", str(unknown.exception))
        self.assertFalse(alone_spec.dispatched)

    def test_mixed_shard0_and_flattenable_shard1_share_one_call(self) -> None:
        import importlib

        import mfsdp_fsdp2.backend as backend_mod

        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        hidden = LocalTensor((8, 8))
        bias = LocalTensor((4, 8))
        hidden.kind = "hidden"
        bias.kind = "bias"

        class ParameterModule:
            def __init__(self, params: dict[str, LocalTensor]) -> None:
                self._parameters = dict(params)

            def named_parameters(self, prefix: str = ""):
                for name, param in self._parameters.items():
                    yield prefix + name, param

            def children(self):
                return []

            def modules(self):
                yield self

        class NullContext:
            def __enter__(self) -> "NullContext":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        class FakeBackend:
            def __init__(self) -> None:
                self.seen: list[tuple[tuple[str, tuple[int, ...]], ...]] = []

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, wrapped: ParameterModule, **kwargs: object) -> None:
                placements = kwargs["placements"]
                assert isinstance(placements, tuple)
                self.seen.append(
                    tuple((name, tuple(param.shape)) for name, param in wrapped._parameters.items())
                    + (("placements", placements[1]),)
                )

        def place(param: LocalTensor) -> Shard:
            return Shard(1 if param.kind == "hidden" else 0)

        module = ParameterModule({"hidden": hidden, "bias": bias})
        fully_shard(
            module,
            mesh=Mesh(("dp_shard",), numel=4),
            reshard_after_forward=True,
            shard_placement_fn=place,
        )
        spec = fully_shard_spec(module)
        self.assertEqual(spec.withheld_param_ids, frozenset())
        self.assertIsNone(spec.uniform_shard_dim)
        self.assertEqual(spec.parameter_shard_dims, {"hidden": 1, "bias": 0})
        self.assertEqual(spec.shard1_flats[0].original_shape, (8, 8))
        self.assertEqual(spec.shard1_flats[0].flat_shape, (64,))
        self.assertEqual(spec.megatron_kwargs["placements"]["parameter"], (("shard", 0),))

        backend = FakeBackend()
        old_cached = backend_mod._CACHED
        old_build = fully_shard_mod._dispatch_placements
        backend_mod._CACHED = backend
        fully_shard_mod._dispatch_placements = _mock_parameter_placements
        try:
            finalize()
        finally:
            backend_mod._CACHED = old_cached
            fully_shard_mod._dispatch_placements = old_build
        self.assertEqual(
            backend.seen, [(("hidden", (64,)), ("bias", (4, 8)), ("placements", (("shard", 0),)))]
        )
        self.assertEqual(hidden.shape, (8, 8))
        self.assertEqual(bias.shape, (4, 8))
        self.assertEqual(spec.gaps, ())
        self.assertTrue(spec.dispatched)
        self.assertEqual(fsdp_shard_dim(module), None)

    def test_hsdp_mesh_records_replicate_then_shard(self) -> None:
        module = Node({"w": LocalTensor((8, 8))})
        mesh = Mesh(("dp_replicate", "dp_shard"))
        fully_shard(
            module, mesh=mesh, reshard_after_forward=True, shard_placement_fn=lambda p: None
        )
        spec = fully_shard_spec(module)
        self.assertEqual([item.kind for item in spec.axis_placements], ["replicate", "shard"])
        self.assertEqual([item.name for item in spec.axis_placements], ["dp_replicate", "dp_shard"])
        self.assertEqual(spec.axis_placements[1].dim, 0)
        self.assertEqual(spec.gaps, ())
        self.assertEqual(spec.mesh_plan, "replicate_then_shard")
        kwargs = spec.megatron_kwargs
        self.assertIsNotNone(kwargs)
        assert kwargs is not None
        expected = (("replicate", None), ("shard", 0))
        self.assertEqual(kwargs["placements"]["dp_axes"], ("dp_replicate", "dp_shard"))
        self.assertEqual(kwargs["placements"]["parameter"], expected)
        self.assertEqual(kwargs["placements"]["gradient"], (("partial", "avg"), ("shard", 0)))
        self.assertEqual(kwargs["placements"]["optimizer"], expected)

    def test_ep_replicate_then_fsdp_shards_the_last_axis(self) -> None:
        class LastAxis(Mesh):
            def size(self, axis: str | None = None) -> int:
                if axis is None:
                    raise TypeError("full mesh size is not the shard group")
                return {"ep_replicate": 2, "ep_fsdp": 8}[axis]

        module = Node({"weight": LocalTensor((32, 128))})
        mesh = LastAxis(("ep_replicate", "ep_fsdp"))
        fully_shard(
            module, mesh=mesh, reshard_after_forward=True, shard_placement_fn=lambda p: Shard(1)
        )
        spec = fully_shard_spec(module)
        self.assertEqual(spec.gaps, ())
        self.assertEqual(spec.axis_placements[1].dim, 1)
        self.assertEqual(spec.uniform_shard_dim, 1)
        self.assertEqual(spec.shard1_flats[0].flat_shape, (32 * 128,))
        self.assertEqual(
            spec.megatron_kwargs["placements"]["parameter"], (("replicate", None), ("shard", 0))
        )
        self.assertEqual(spec.megatron_kwargs["placements"]["dp_axes"], ("ep_replicate", "ep_fsdp"))
        self.assertEqual(spec.mesh_plan, "replicate_then_shard")
        self.assertEqual(spec.replicate_allreduce_groups, ())

    def test_emulated_last_axis_averages_grads_on_each_replicate_group(self) -> None:
        class GradValue:
            def __init__(self, value: float) -> None:
                self.value = value

        class SumGroup:
            def __init__(self, peers: tuple[float, ...]) -> None:
                self.peers = peers
                self.calls = 0

            def allreduce_(self, tensor: GradValue, op: str = "sum") -> None:
                if op != "sum":
                    raise AssertionError(op)
                self.calls += 1
                tensor.value = tensor.value + sum(self.peers)

        class GroupMesh(Mesh):
            def __init__(
                self, names: tuple[str, ...], groups: dict[str, SumGroup], sizes: dict[str, int]
            ) -> None:
                super().__init__(names)
                self._groups = groups
                self._sizes = sizes

            def get_group(self, axis: str) -> SumGroup:
                return self._groups[axis]

            def size(self, axis: str) -> int:
                return self._sizes[axis]

        dp_replicate = SumGroup((1.0,))
        ep_replicate = SumGroup((1.0,))
        shard = SumGroup((100.0,))
        mesh = GroupMesh(
            ("dp_replicate", "ep_replicate", "dp_shard"),
            {"dp_replicate": dp_replicate, "ep_replicate": ep_replicate, "dp_shard": shard},
            {"dp_replicate": 2, "ep_replicate": 2, "dp_shard": 4},
        )
        weight = LocalTensor((8, 8))
        weight.grad = GradValue(1.0)
        ignored = LocalTensor((8,))
        ignored.grad = GradValue(7.0)
        module = Node({"w": weight, "frozen": ignored})
        fully_shard(
            module,
            mesh=mesh,
            reshard_after_forward=True,
            shard_placement_fn=lambda param: None,
            ignored_params=[ignored],
        )
        apply_emulated_last_axis(module, fully_shard_spec(module))
        spec = fully_shard_spec(module)
        self.assertEqual(spec.mesh_plan, "emulated_last_axis")
        self.assertEqual(
            tuple(item.axis for item in spec.replicate_allreduce_groups),
            ("dp_replicate", "ep_replicate"),
        )
        self.assertEqual(tuple(item.size for item in spec.replicate_allreduce_groups), (2, 2))
        self.assertIs(spec.replicate_allreduce_groups[0].group, dp_replicate)
        self.assertIs(spec.replicate_allreduce_groups[1].group, ep_replicate)
        self.assertEqual(spec.optimizer_state, "deferred")
        self.assertEqual(spec.grad_scale, 1.0)
        spec.replicate_allreduce_hook(module)
        self.assertEqual(weight.grad.value, 1.0)
        self.assertNotEqual(weight.grad.value, 2.0)
        self.assertEqual(ignored.grad.value, 7.0)
        self.assertEqual(dp_replicate.calls, 1)
        self.assertEqual(ep_replicate.calls, 1)
        self.assertEqual(shard.calls, 0)

        expert = LocalTensor((4, 8))
        expert.grad = GradValue(1.0)
        ep_group = SumGroup((1.0,))
        ep_shard = SumGroup((9.0,))
        ep_mesh = GroupMesh(
            ("ep_replicate", "ep_fsdp"),
            {"ep_replicate": ep_group, "ep_fsdp": ep_shard},
            {"ep_replicate": 2, "ep_fsdp": 4},
        )
        experts = Node({"weight": expert})
        fully_shard(
            experts, mesh=ep_mesh, reshard_after_forward=True, shard_placement_fn=lambda p: Shard(1)
        )
        apply_emulated_last_axis(experts, fully_shard_spec(experts))
        expert_spec = fully_shard_spec(experts)
        self.assertEqual(
            tuple(item.axis for item in expert_spec.replicate_allreduce_groups), ("ep_replicate",)
        )
        self.assertEqual(expert_spec.replicate_allreduce_groups[0].size, 2)
        self.assertEqual(expert_spec.optimizer_state, "deferred")
        expert_spec.replicate_allreduce_hook(experts)
        self.assertEqual(expert.grad.value, 1.0)
        self.assertEqual(ep_shard.calls, 0)

    def test_dispatch_uses_distinct_native_hsdp_and_fallback_placements(self) -> None:
        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        import mfsdp_fsdp2.backend as backend_mod

        class Partial:
            def __init__(self, reduce_op: str) -> None:
                self.reduce_op = reduce_op

        class Replicate:
            pass

        # Exercise the real adapter conversion without importing PyTorch.
        tensor_mod = ModuleType("torch.distributed.tensor")
        tensor_mod.Partial = Partial
        tensor_mod.Replicate = Replicate
        tensor_mod.Shard = Shard

        def placement_plan(placements):
            def encode(placement):
                if isinstance(placement, Partial):
                    return "partial", placement.reduce_op
                if isinstance(placement, Replicate):
                    return "replicate", None
                self.assertIsInstance(placement, Shard)
                return "shard", placement.dim

            return {
                "dp_axes": placements.dp_axes,
                **{
                    plane: tuple(encode(placement) for placement in getattr(placements, plane))
                    for plane in ("parameter", "gradient", "optimizer")
                },
            }

        class NullContext:
            def __enter__(self) -> "NullContext":
                return self

            def __exit__(self, *_args: object) -> bool:
                return False

        class AxisMesh(Mesh):
            def get_group(self, _axis: str) -> object:
                return object()

            def size(self, _axis: str) -> int:
                return 2

            def __getitem__(self, name: str) -> "AxisMesh":
                return AxisMesh((name,))

        class FakeBackend:
            placements_cls = SimpleNamespace

            def __init__(self) -> None:
                self.calls: list[tuple[int, dict]] = []
                self.mode = "ok"

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, _module: object, **kwargs: object) -> None:
                mesh = kwargs["mesh"]
                ndim = mesh.ndim
                self.calls.append((ndim, placement_plan(kwargs["placements"])))
                if self.mode == "dim0" and ndim >= 1:
                    raise NotImplementedError(
                        "MFSDP currently supports only dim-0 Shard placements, got Shard(dim=1)."
                    )
                if self.mode == "reject2d" and ndim > 1:
                    raise NotImplementedError("placement ndim must be 1")

        backend = FakeBackend()
        self.addCleanup(reset_state)
        with (
            patch.object(backend_mod, "_CACHED", backend),
            patch.dict(sys.modules, {tensor_mod.__name__: tensor_mod}),
        ):
            hsdp = Node({"w": LocalTensor((4, 4))})
            fully_shard(hsdp, mesh=Mesh(("dp_replicate", "dp_shard")), reshard_after_forward=True)
            finalize()
            hsdp_spec = fully_shard_spec(hsdp)
            self.assertEqual(hsdp_spec.mesh_plan, "replicate_then_shard")
            self.assertEqual(hsdp_spec.replicate_allreduce_groups, ())
            self.assertIsNone(hsdp_spec.replicate_allreduce_hook)
            self.assertTrue(hsdp_spec.dispatched)
            self.assertEqual(backend.calls, [(2, hsdp_spec.megatron_kwargs["placements"])])
            self.assertEqual(backend.calls[0][1]["gradient"], (("partial", "avg"), ("shard", 0)))

            reset_state()
            backend.calls.clear()
            backend.mode = "dim0"
            hidden_weight = LocalTensor((8, 8))
            hidden = Node({"weight": hidden_weight})
            fully_shard(
                hidden,
                mesh=Mesh(("ep_replicate", "ep_fsdp")),
                reshard_after_forward=True,
                shard_placement_fn=lambda _param: Shard(1),
            )
            with self.assertRaises(ValueError) as caught:
                finalize()
            self.assertIn("shard dim 1", str(caught.exception))
            hidden_spec = fully_shard_spec(hidden)
            self.assertEqual(hidden_spec.gaps, ("shard_dim_unsupported",))
            self.assertFalse(hidden_spec.dispatched)
            self.assertEqual(backend.calls, [])
            self.assertEqual(hidden_weight.shape, (8, 8))
            self.assertEqual(hidden_spec.shard1_flats, ())
            self.assertEqual(hidden_spec.mesh_plan, "replicate_then_shard")

            reset_state()
            backend.calls.clear()
            backend.mode = "reject2d"
            other_weight = LocalTensor((8, 8))
            other = Node({"weight": other_weight})
            fully_shard(
                other,
                mesh=AxisMesh(("ep_replicate", "ep_fsdp")),
                reshard_after_forward=True,
                shard_placement_fn=lambda _param: Shard(1),
            )
            finalize()
            other_spec = fully_shard_spec(other)
            self.assertEqual(other_weight.shape, (8, 8))
            self.assertEqual(
                other_spec.megatron_kwargs["placements"]["parameter"][-1], ("shard", 0)
            )
            self.assertEqual(other_spec.mesh_plan, "emulated_last_axis")
            self.assertEqual(
                tuple(item.axis for item in other_spec.replicate_allreduce_groups),
                ("ep_replicate",),
            )
            self.assertEqual(other_spec.replicate_allreduce_groups[0].size, 2)
            self.assertIsNotNone(other_spec.replicate_allreduce_hook)
            self.assertTrue(other_spec.dispatched)
            shard_only = (("shard", 0),)
            retry_plan = {
                "dp_axes": ("ep_fsdp",),
                "parameter": shard_only,
                "gradient": shard_only,
                "optimizer": shard_only,
            }
            self.assertEqual(
                backend.calls, [(2, other_spec.megatron_kwargs["placements"]), (1, retry_plan)]
            )

    def test_param_dtype_is_not_mapped_onto_main_params_dtype(self) -> None:
        policy = MixedPrecisionPolicy(
            param_dtype="bfloat16",
            reduce_dtype="float32",
            output_dtype=None,
            cast_forward_inputs=True,
        )
        self.assertEqual(
            policy.megatron_fields(), {"main_grads_dtype": "float32", "grad_comm_dtype": "float32"}
        )
        self.assertNotIn("main_params_dtype", policy.megatron_fields())
        weight = Castable("float32")
        module = Node({"w": weight})
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True, mp_policy=policy)
        spec = fully_shard_spec(module)
        self.assertEqual(spec.gaps, ())
        self.assertIsNotNone(spec.megatron_kwargs)
        self.assertNotIn("main_params_dtype", spec.megatron_kwargs["mixed_precision_policy"])
        self.assertEqual(weight.dtype, "bfloat16")
        activation = Castable("float32")
        integer = Castable("int64", floating=False)
        cast_args = spec.pre_forward((activation, integer))
        self.assertEqual(cast_args[0].dtype, "bfloat16")
        self.assertEqual(cast_args[1].dtype, "int64")

        class Replacing:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype
                self.data = self

            def is_floating_point(self) -> bool:
                return True

            def to(self, dtype: str) -> "Replacing":
                return Replacing(dtype)

        replaced = Replacing("float32")
        owner = Node({"w": replaced})
        fully_shard(
            owner,
            mesh=Mesh(("dp_shard",)),
            reshard_after_forward=True,
            mp_policy=MixedPrecisionPolicy(param_dtype="bfloat16"),
        )
        self.assertEqual(replaced.data.dtype, "bfloat16")

    def test_root_casts_parameters_before_backend_dispatch(self) -> None:
        import importlib

        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        weight = Castable("float32")
        root = Node({"weight": weight})
        seen = []
        with patch.object(
            fully_shard_mod, "_dispatch", side_effect=lambda _mod, _spec: seen.append(weight.dtype)
        ):
            fully_shard(
                root,
                mesh=Mesh(("dp_shard",), 2),
                mp_policy=MixedPrecisionPolicy(param_dtype="bfloat16"),
            )

        self.assertEqual(seen, ["bfloat16"])

    def test_output_dtype_casts_and_disabled_input_cast_does_not(self) -> None:
        weight = Castable("float32")
        module = Node({"w": weight})
        policy = MixedPrecisionPolicy(
            param_dtype="bfloat16", output_dtype="float32", cast_forward_inputs=False
        )
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True, mp_policy=policy)
        spec = fully_shard_spec(module)
        self.assertEqual(spec.gaps, ())
        self.assertIsNotNone(spec.megatron_kwargs)
        self.assertEqual(weight.dtype, "bfloat16")
        activation = Castable("float32")
        self.assertIs(spec.pre_forward((activation,))[0], activation)
        self.assertEqual(activation.dtype, "float32")
        output = Castable("bfloat16")
        self.assertEqual(spec.post_forward((), output).dtype, "float32")

        plain = Node({"w": Castable("float32")})
        fully_shard(
            plain,
            mesh=Mesh(("dp_shard",)),
            reshard_after_forward=True,
            mp_policy=MixedPrecisionPolicy(
                param_dtype="bfloat16", output_dtype=None, cast_forward_inputs=True
            ),
        )
        untouched = Castable("bfloat16")
        self.assertIs(fully_shard_spec(plain).post_forward((), untouched), untouched)

    def test_unnamed_1d_mesh_uses_axis_index(self) -> None:
        module = Node({"w": LocalTensor((4, 4))})

        class BareMesh:
            ndim = 1

        fully_shard(module, mesh=BareMesh(), reshard_after_forward=True)
        self.assertEqual(fully_shard_spec(module).megatron_kwargs["placements"]["dp_axes"], (0,))

    def test_ignored_params_stay_unsharded_and_offload_trains_in_place(self) -> None:
        managed = LocalTensor((8, 8))
        ignored = LocalTensor((8,))
        seen: list[LocalTensor] = []

        def place(param: LocalTensor) -> Shard:
            seen.append(param)
            return Shard(1)

        module = Node({"w": managed, "frozen": ignored})
        mesh = Mesh(("dp_shard",), numel=4)

        class CPUOffloadPolicy:
            pin_memory = False

        fully_shard(
            module,
            mesh=mesh,
            reshard_after_forward=True,
            shard_placement_fn=place,
            ignored_params=[ignored],
            offload_policy=CPUOffloadPolicy(),
        )
        spec = fully_shard_spec(module)
        self.assertEqual(seen, [managed])
        self.assertEqual(spec.parameter_shard_dims, {"w": 1})
        self.assertNotIn(id(ignored), spec.managed_param_ids)
        self.assertTrue(spec.ignored_unsharded)
        self.assertEqual(spec.offload_mode, "train_in_place")
        self.assertIs(spec.offload_pin_memory, False)
        self.assertIn("offload_train_in_place", spec.notes)
        self.assertIn("offload_api_cannot_move_weights", spec.notes)
        self.assertIsNotNone(spec.megatron_kwargs)
        self.assertEqual(ignored.shape, (8,))
        with self.assertRaises(TypeError):
            fully_shard(Node({"w": LocalTensor((4, 4))}), mesh=None)

    def test_prefetch_is_recorded_without_rewriting_schedule(self) -> None:
        module = Node({"w": LocalTensor((4, 4))})
        other = Node({"w": LocalTensor((4, 4))})
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
        fully_shard(other, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
        module.set_modules_to_forward_prefetch([other])
        module.set_modules_to_backward_prefetch([other])
        spec = fully_shard_spec(module)
        self.assertEqual(spec.prefetch, "noop_order_not_preserved")
        self.assertEqual(spec.forward_prefetch_modules, (other,))
        self.assertEqual(spec.backward_prefetch_modules, (other,))
        self.assertIn("prefetch_overlap_left_on_the_table", spec.notes)
        self.assertNotIn("schedule_policy", spec.megatron_kwargs)

    def test_gradient_divide_factor_becomes_grad_scale(self) -> None:
        module = Node({"w": LocalTensor((4, 4))})
        mesh = Mesh(("ep_fsdp",), numel=4)
        fully_shard(
            module, mesh=mesh, reshard_after_forward=True, shard_placement_fn=lambda p: Shard(1)
        )
        module.set_gradient_divide_factor(8)
        spec = fully_shard_spec(module)
        self.assertEqual(spec.grad_scale, 0.5)
        self.assertEqual(spec.grad_scale_rule, "mesh_over_factor")
        self.assertEqual(spec.megatron_kwargs["grad_scale"], 0.5)
        self.assertTrue(spec.matches_sum_then_divide)
        module.set_force_sum_reduction_for_comms(True)
        self.assertTrue(spec.force_sum_reduction)
        self.assertEqual(spec.grad_scale, 0.5)
        self.assertTrue(spec.matches_sum_then_divide)

        class NamedMesh:
            mesh_dim_names = ("ep_replicate", "ep_fsdp")
            ndim = 2

            def size(self, axis: str) -> int:
                return {"ep_replicate": 2, "ep_fsdp": 4}[axis]

        named = Node({"w": LocalTensor((4, 4))})
        fully_shard(named, mesh=NamedMesh(), reshard_after_forward=True)
        named.set_gradient_divide_factor(16)
        named_spec = fully_shard_spec(named)
        self.assertEqual(named_spec.grad_scale, 0.5)
        self.assertEqual(named_spec.grad_scale_rule, "mesh_over_factor")
        self.assertEqual(named_spec.megatron_kwargs["grad_scale"], 0.5)

        unsized = Node({"w": LocalTensor((4, 4))})
        fully_shard(unsized, mesh=Mesh(("ep_fsdp",)), reshard_after_forward=True)
        with self.assertRaises(ValueError) as caught:
            unsized.set_reduce_scatter_divide_factor(4)
        self.assertIn("mesh size", str(caught.exception))
        unsized_spec = fully_shard_spec(unsized)
        self.assertEqual(unsized_spec.grad_scale, 1.0)
        self.assertEqual(unsized_spec.grad_scale_rule, "mesh_size_required")
        self.assertEqual(unsized_spec.gradient_divide_factor, 4.0)
        self.assertIsNone(unsized_spec.megatron_kwargs)
        self.assertEqual(unsized_spec.gaps, ("grad_scale_mesh_size_unknown",))
        self.assertFalse(unsized_spec.matches_sum_then_divide)

    def test_whole_expert_shard0_is_only_an_explicit_dim(self) -> None:
        explicit = Node({"weight": LocalTensor((32, 128))})
        fully_shard(
            explicit,
            mesh=Mesh(("ep_fsdp",)),
            reshard_after_forward=True,
            shard_placement_fn=lambda p: Shard(0),
        )
        self.assertTrue(whole_expert_shard0(explicit))
        self.assertEqual(fsdp_shard_dim(explicit), 0)

        defaulted = Node({"attn": LocalTensor((128, 128))})
        fully_shard(
            defaulted,
            mesh=Mesh(("dp_shard",)),
            reshard_after_forward=True,
            shard_placement_fn=lambda p: None,
        )
        self.assertFalse(whole_expert_shard0(defaulted))
        self.assertEqual(fsdp_shard_dim(defaulted), 0)

        hidden_weight = LocalTensor((32, 128))
        hidden = Node({"weight": hidden_weight})
        fully_shard(
            hidden,
            mesh=Mesh(("ep_fsdp",), numel=4),
            reshard_after_forward=True,
            shard_placement_fn=lambda p: Shard(1),
        )
        self.assertFalse(whole_expert_shard0(hidden))
        self.assertEqual(fsdp_shard_dim(hidden), 1)
        self.assertEqual(
            fully_shard_spec(hidden).megatron_kwargs["placements"]["parameter"], (("shard", 0),)
        )
        self.assertEqual(hidden_weight.shape, (32, 128))

    def test_second_wrap_raises(self) -> None:
        module = Node({"w": LocalTensor((4, 4))})
        mesh = Mesh(("dp_shard",))
        fully_shard(module, mesh=mesh, reshard_after_forward=True)
        with self.assertRaises(ValueError):
            fully_shard(module, mesh=mesh, reshard_after_forward=True)


if __name__ == "__main__":
    unittest.main()
