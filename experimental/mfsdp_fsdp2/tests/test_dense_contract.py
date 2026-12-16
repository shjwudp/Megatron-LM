# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""CPU-only contract checks for the dense + HSDP subset of the shim.

No process group, no DeviceMesh, and no Megatron install: parameters are plain
objects and the backend is a recorder.
"""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from mfsdp_fsdp2 import (
    FSDPModule,
    MixedPrecisionPolicy,
    backend,
    finalize,
    fully_shard,
    fully_shard_spec,
)
from mfsdp_fsdp2.fully_shard import reset_state


class Shard:
    def __init__(self, dim: int) -> None:
        self.dim = dim


class LocalTensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class Mesh:
    def __init__(self, names: tuple[str, ...]) -> None:
        self.mesh_dim_names = names
        self.ndim = len(names)


class Castable:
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
        self, params: dict[str, object], children: dict[str, "Node"] | None = None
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


class Hold(Node):
    """Node with the unshard / hook methods the reshard emulation calls."""

    def __init__(self, params: dict[str, object]) -> None:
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


class DenseContractTest(unittest.TestCase):
    def setUp(self) -> None:
        reset_state()
        self.addCleanup(reset_state)
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(backend, "_CACHED", backend._MISSING))
        patches.enter_context(patch.object(backend, "_import_first", return_value=None))

    # ------------------------------------------------------------------ basics

    def test_without_backend_the_contract_is_recorded_but_not_dispatched(self) -> None:
        module = Node({"w": LocalTensor((8, 8))})
        self.assertIsNone(backend.load_backend())
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
        finalize()
        spec = fully_shard_spec(module)
        self.assertIsInstance(module, FSDPModule)
        self.assertTrue(spec.finalize_reached)
        self.assertFalse(spec.dispatched)
        self.assertEqual(spec.backend, "stub")
        self.assertEqual(spec.gaps, ())
        self.assertIsNotNone(spec.megatron_kwargs)

    def test_dense_defaults_to_shard0_and_parent_skips_child_params(self) -> None:
        child_param = LocalTensor((4, 4))
        parent_param = LocalTensor((8, 8))
        child = Node({"w": child_param})
        parent = Node({"a": parent_param}, {"child": child})
        mesh = Mesh(("dp_shard",))
        fully_shard(child, mesh=mesh, reshard_after_forward=True)
        fully_shard(parent, mesh=mesh, reshard_after_forward=True)
        child_spec = fully_shard_spec(child)
        parent_spec = fully_shard_spec(parent)
        self.assertEqual(child_spec.parameter_shard_dims, {"w": 0})
        self.assertEqual(parent_spec.parameter_shard_dims, {"a": 0})
        self.assertTrue(child_spec.param_shards[0].defaulted)
        self.assertEqual(parent_spec.uniform_shard_dim, 0)
        kwargs = parent_spec.megatron_kwargs
        self.assertEqual(kwargs["placements"]["dp_axes"], ("dp_shard",))
        self.assertEqual(kwargs["placements"]["parameter"], (("shard", 0),))
        self.assertEqual(kwargs["placements"]["gradient"], (("shard", 0),))
        self.assertEqual(kwargs["placements"]["optimizer"], (("shard", 0),))
        self.assertEqual(kwargs["mesh"], mesh)
        self.assertEqual(kwargs["grad_scale"], 1.0)
        self.assertNotIn("schedule_policy", kwargs)

    def test_root_omitted_reshard_triggers_finalize_and_resolves_false(self) -> None:
        layer = Node({"attn": LocalTensor((8, 8))})
        root = Node({"embed": LocalTensor((10, 8))}, {"layer": layer})
        mesh = Mesh(("dp_shard",))
        fully_shard(layer, mesh=mesh, reshard_after_forward=True)
        fully_shard(root, mesh=mesh)  # omitted -> finalize()
        root_spec = fully_shard_spec(root)
        layer_spec = fully_shard_spec(layer)
        self.assertIsNone(root_spec.reshard_after_forward)
        self.assertIs(root_spec.effective_reshard_after_forward, False)
        self.assertTrue(root_spec.keep_unsharded_between)
        self.assertEqual(root_spec.reshard_emulation, "unshard_after_forward")
        self.assertTrue(root_spec.finalize_reached)
        self.assertIs(layer_spec.effective_reshard_after_forward, True)
        self.assertFalse(layer_spec.keep_unsharded_between)
        self.assertTrue(root_spec.reduce_scatter)

    def test_second_wrap_and_missing_mesh_raise(self) -> None:
        module = Node({"w": LocalTensor((4, 4))})
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
        with self.assertRaisesRegex(ValueError, "already fully_shard"):
            fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
        with self.assertRaisesRegex(TypeError, "requires mesh"):
            fully_shard(Node({"w": LocalTensor((4, 4))}), mesh=None)

    def test_unnamed_1d_mesh_uses_axis_index(self) -> None:
        class BareMesh:
            ndim = 1

        module = Node({"w": LocalTensor((4, 4))})
        fully_shard(module, mesh=BareMesh(), reshard_after_forward=True)
        self.assertEqual(fully_shard_spec(module).megatron_kwargs["placements"]["dp_axes"], (0,))

    def test_unsupported_mesh_and_shard_dim_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "1D DP-shard mesh or a 2D HSDP mesh"):
            fully_shard(
                Node({"w": LocalTensor((4, 4))}),
                mesh=Mesh(("a", "b", "c")),
                reshard_after_forward=True,
            )
        with self.assertRaisesRegex(ValueError, "shard dim 1"):
            fully_shard(
                Node({"w": LocalTensor((8, 8))}),
                mesh=Mesh(("dp_shard",)),
                reshard_after_forward=True,
                shard_placement_fn=lambda _p: Shard(1),
            )
        with self.assertRaisesRegex(NotImplementedError, "offload_policy"):
            fully_shard(
                Node({"w": LocalTensor((4, 4))}),
                mesh=Mesh(("dp_shard",)),
                reshard_after_forward=True,
                offload_policy=object(),
            )

    # ------------------------------------------------------------------ HSDP

    def test_hsdp_records_replicate_then_shard_and_partial_average_gradient(self) -> None:
        module = Node({"w": LocalTensor((8, 8))})
        mesh = Mesh(("dp_replicate", "dp_shard"))
        fully_shard(module, mesh=mesh, reshard_after_forward=True)
        spec = fully_shard_spec(module)
        self.assertEqual([item.kind for item in spec.axis_placements], ["replicate", "shard"])
        self.assertEqual([item.name for item in spec.axis_placements], ["dp_replicate", "dp_shard"])
        self.assertEqual(spec.mesh_plan, "replicate_then_shard")
        kwargs = spec.megatron_kwargs
        expected = (("replicate", None), ("shard", 0))
        self.assertEqual(kwargs["placements"]["dp_axes"], ("dp_replicate", "dp_shard"))
        self.assertEqual(kwargs["placements"]["parameter"], expected)
        self.assertEqual(kwargs["placements"]["optimizer"], expected)
        self.assertEqual(kwargs["placements"]["gradient"], (("partial", "avg"), ("shard", 0)))

    # -------------------------------------------------------- reshard emulation

    def test_explicit_false_installs_an_unshard_hook_at_finalize(self) -> None:
        first = Hold({"w": LocalTensor((4, 4))})
        other = Node({"w": LocalTensor((4, 4))})
        mesh = Mesh(("dp_shard",))
        fully_shard(first, mesh=mesh, reshard_after_forward=False)
        spec = fully_shard_spec(first)
        self.assertTrue(spec.keep_unsharded_between)
        self.assertTrue(spec.reduce_scatter)
        self.assertNotIn(spec.unshard_hook, first.hooks)
        self.assertEqual(spec.unshard_hook(first, (), "out"), "out")
        self.assertEqual(first.unshard_calls, 1)
        self.assertEqual(first.reshard_calls, 0)
        self.assertTrue(spec.held_unsharded_after_forward)
        fully_shard(other, mesh=mesh)
        self.assertIs(first.hooks[-1], spec.unshard_hook)
        self.assertTrue(spec.unshard_hook_installed)

    # ------------------------------------------------------ mixed precision

    def test_mp_policy_maps_reduce_dtype_and_casts_params_before_dispatch(self) -> None:
        import importlib

        weight = Castable("float32")
        module = Node({"w": weight})
        policy = MixedPrecisionPolicy(
            param_dtype="bfloat16", reduce_dtype="float32", output_dtype=None,
            cast_forward_inputs=True,
        )
        self.assertEqual(
            policy.megatron_fields(), {"main_grads_dtype": "float32", "grad_comm_dtype": "float32"}
        )
        self.assertNotIn("main_params_dtype", policy.megatron_fields())
        fully_shard_mod = importlib.import_module("mfsdp_fsdp2.fully_shard")
        seen = []
        with patch.object(
            fully_shard_mod, "_dispatch", side_effect=lambda _m, _s: seen.append(weight.dtype)
        ):
            fully_shard(module, mesh=Mesh(("dp_shard",)), mp_policy=policy)
        spec = fully_shard_spec(module)
        self.assertEqual(seen, ["bfloat16"])
        self.assertEqual(weight.dtype, "bfloat16")
        self.assertNotIn("main_params_dtype", spec.megatron_kwargs["mixed_precision_policy"])
        self.assertEqual(
            spec.megatron_kwargs["mixed_precision_policy"],
            {"main_grads_dtype": "float32", "grad_comm_dtype": "float32"},
        )

    def test_output_cast_and_disabled_input_cast_hooks(self) -> None:
        module = Node({"w": Castable("float32")})
        policy = MixedPrecisionPolicy(
            param_dtype="bfloat16", output_dtype="float32", cast_forward_inputs=False
        )
        fully_shard(module, mesh=Mesh(("dp_shard",)), reshard_after_forward=True, mp_policy=policy)
        spec = fully_shard_spec(module)
        activation = Castable("float32")
        self.assertIs(spec.pre_forward((activation,))[0], activation)
        output = Castable("bfloat16")
        self.assertEqual(spec.post_forward((), output).dtype, "float32")
        plain = Node({"w": Castable("float32")})
        fully_shard(
            plain,
            mesh=Mesh(("dp_shard",)),
            reshard_after_forward=True,
            mp_policy=MixedPrecisionPolicy(param_dtype="bfloat16"),
        )
        untouched = Castable("bfloat16")
        self.assertIs(fully_shard_spec(plain).post_forward((), untouched), untouched)

    # -------------------------------------------------------------- dispatch

    def test_dispatch_uses_native_hsdp_placements(self) -> None:
        import sys

        import mfsdp_fsdp2.backend as backend_mod

        class Partial:
            def __init__(self, reduce_op: str) -> None:
                self.reduce_op = reduce_op

        class Replicate:
            pass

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

        class FakeBackend:
            placements_cls = SimpleNamespace

            def __init__(self) -> None:
                self.calls: list[tuple[int, dict]] = []

            def fsdp_context_cls(self) -> object:
                return object()

            def fully_shard_context(self, _context: object) -> NullContext:
                return NullContext()

            def mixed_precision_cls(self, **fields: object) -> dict[str, object]:
                return fields

            def fully_shard(self, _module: object, **kwargs: object) -> None:
                self.calls.append((kwargs["mesh"].ndim, placement_plan(kwargs["placements"])))

        fake = FakeBackend()
        with (
            patch.object(backend_mod, "_CACHED", fake),
            patch.dict(sys.modules, {tensor_mod.__name__: tensor_mod}),
        ):
            hsdp = Node({"w": LocalTensor((4, 4))})
            fully_shard(hsdp, mesh=Mesh(("dp_replicate", "dp_shard")), reshard_after_forward=True)
            finalize()
            spec = fully_shard_spec(hsdp)
            self.assertTrue(spec.dispatched)
            self.assertEqual(spec.backend, "megatron")
            self.assertEqual(spec.mesh_plan, "replicate_then_shard")
            self.assertEqual(fake.calls, [(2, spec.megatron_kwargs["placements"])])
            self.assertEqual(fake.calls[0][1]["gradient"], (("partial", "avg"), ("shard", 0)))

            reset_state()
            fake.calls.clear()
            dense = Node({"w": LocalTensor((4, 4))})
            fully_shard(dense, mesh=Mesh(("dp_shard",)), reshard_after_forward=True)
            finalize()
            self.assertEqual(fake.calls, [(1, fully_shard_spec(dense).megatron_kwargs["placements"])])

    def test_ignored_params_are_not_managed(self) -> None:
        managed = LocalTensor((8, 8))
        ignored = LocalTensor((8,))
        seen = []

        def place(param):
            seen.append(param)
            return None

        module = Hold({"w": managed, "frozen": ignored})
        fully_shard(
            module,
            mesh=Mesh(("dp_shard",)),
            reshard_after_forward=True,
            shard_placement_fn=place,
            ignored_params=[ignored],
        )
        spec = fully_shard_spec(module)
        self.assertEqual(seen, [managed])
        self.assertNotIn(id(ignored), spec.managed_param_ids)
        self.assertEqual(spec.parameter_shard_dims, {"w": 0})
        self.assertEqual(ignored.shape, (8,))


if __name__ == "__main__":
    unittest.main()
