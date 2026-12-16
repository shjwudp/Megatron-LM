# mfsdp_fsdp2: architecture and file map

`experimental/mfsdp_fsdp2` is a thin compatibility shim that lets code written
against the per-module **torch FSDP2** API run on **Megatron-FSDP v2**'s
composable `megatron_fsdp.experimental.fully_shard` without changing the
model code or the training loop. VeOmni's `parallelize_model_fsdp2` calls
`fully_shard` per module with `mesh=`, `shard_placement_fn=` and an FSDP2
`MixedPrecisionPolicy`; the shim records those contracts and later translates
them into the Megatron-FSDP v2 calls.

- **What it covers:** dense, HSDP, ExtraParallel expert `Shard(1)` packing,
  gradient divide factors, explicit prefetch lists, mixed precision, and the
  `reshard_after_forward=False` behaviour the pinned backend lacks.
- **What it does not cover:** DCP checkpointing, Muon, FP8, CPU offload,
  long-run convergence (see `README.md`, "Validation scope").
- **Named test suite:** `tests/unit_tests/distributed/mfsdp_v2/test_fsdp2_shim_*.py`.

This document is the map for reviewers and new users; `README.md` is the
usage guide and the validation-scope record.

## At a glance

```
experimental/mfsdp_fsdp2/
├── __init__.py        (24)   public exports
├── fully_shard.py     (854)  core state machine: wrap -> record -> finalize -> dispatch
├── emulation.py       (369)  behaviour the pinned backend does not express
├── backend.py         (99)   lazy loader for the in-tree experimental API
├── expert_view.py     (53)   ExpertWeightShim: flat shard -> [E, hidden, out] view
├── module.py          (39)   FSDPModule marker + post-wrap setter methods
├── policy.py          (36)   FSDP2-shaped MixedPrecisionPolicy -> Megatron fields
├── checkpoint.py      (32)   shard metadata helpers (shard dim, whole-expert query)
├── megatron_patch.py  (17)   SchedulePolicy.reshard_after_forward capability probe
└── README.md          (70)   usage, layouts, validation scope

tests/unit_tests/distributed/mfsdp_v2/
├── test_fsdp2_shim_contract.py        (1230)  24 contract tests (fake modules, no torch)
├── test_fsdp2_shim_expert_layout_oracle.py (76)  2 independent layout-math tests
└── test_fsdp2_shim_expert_view.py     (63)    4 ExpertWeightShim view tests
```

## The call flow in one picture

```
VeOmni: fully_shard(child, mesh=, reshard_after_forward=True, mp_policy=..., shard_placement_fn=...)
        fully_shard(layer, ...)
        fully_shard(root,  mesh=, mp_policy=...)        # root omits reshard_after_forward
                                │
                                ▼
                     finalize()                         # triggered by the root call
                     ├─ _resolve_reshard()              # root has no FSDP ancestor -> effective False
                     ├─ for each registered module (bottom-up):
                     │     _refresh(spec)               # placements, grad_scale, megatron_kwargs
                     │     _dispatch(module, spec)      # FsdpContext + fully_shard_context
                     │                                  # Placements(...), MegatronMixedPrecisionPolicy(...)
                     │                                  # backend.fully_shard(module, ...)
                     │     _wire_runtime(...)            # casts already done; install unshard hook if False
                     │     spec.finalize_reached = True
                     └─ context.__exit__()
```

`fully_shard` may be called with an explicit `reshard_after_forward`. In that
case it only records the spec and wires precision; dispatch waits for
`finalize()`. The root call omits the flag (torch FSDP2's "root does not
reshard by default" rule) and therefore triggers `finalize()`.

## File by file

### `fully_shard.py` (854 lines) — the core state machine

The only file that talks to the backend at dispatch time.

- **`fully_shard(module, *, mesh, reshard_after_forward=None, mp_policy=None,
  shard_placement_fn=None, ignored_params=None, offload_policy=None)`**
  validates the request, collects the parameters the module owns
  (`_collect_param_shards`: skips parameters already owned by an FSDP child
  and `ignored_params`), builds a `FullyShardSpec`, refreshes it, attaches
  the `FSDPModule` marker in place (`_attach`), appends the module to the
  registration list, wires the runtime (dtype cast + precision hooks) and,
  when `reshard_after_forward` is omitted, calls `finalize()`.
- **`finalize()`** — resolves omitted reshard flags (`_resolve_reshard`),
  re-refreshes every registered spec and dispatches modules in registration
  order (the bottom-up wrap order), installs the post-forward unshard hook
  where needed, marks `finalize_reached`, and closes the
  `fully_shard_context`.
- **`_dispatch(module, spec)`** — opens an `FsdpContext`, enters
  `fully_shard_context`, converts `spec.megatron_kwargs` into
  `Placements(dp_axes, parameter, gradient, optimizer)` and a Megatron
  `MixedPrecisionPolicy`, then calls `backend.fully_shard(module, mesh=...,
  placements=..., mixed_precision_policy=..., grad_scale=...)`. The
  `ignored_params` are temporarily stashed so Megatron does not claim them.
- **`_refresh(spec)`** — derives everything Megatron sees from the recorded
  request: the last mesh axis is `Shard(0)`, earlier axes are `Replicate()`;
  HSDP gradients use `(Partial("avg"), Shard(0))`; the EP gradient divide
  factor becomes `grad_scale`; `Shard(1)` requests are flattened; the reshard
  emulation is selected; gaps and notes are recorded.
- **`_shard1_flat` / `_apply_shard1_flats` / `_restore_shard1_flats` /
  `_unflattened_shape`** — an expert `Shard(1)` on `[E, hidden, out]` is
  flattened to `[E * hidden, out]` and sent as `Shard(0)`; after dispatch the
  leading dimension is restored so `dim 0` stays the expert axis.
- **`FullyShardSpec`** (plus `ParamShard`, `Shard1Flat`, `AxisPlacement`) —
  everything the shim decided for one module, readable without a GPU:
  `param_shards`, `shard1_flats`, `axis_placements`, `megatron_kwargs`,
  `dispatched`, `finalize_reached`, `gaps`, `notes`, `grad_scale`,
  `mesh_plan`, `reshard_emulation`, ... `fully_shard_spec(module)` is the
  accessor; `megatron_fully_shard_kwargs(module)` returns the would-be
  backend arguments.
- **Post-wrap setters** — `apply_gradient_divide_factor`,
  `apply_force_sum`, `record_prefetch` (called by `FSDPModule` methods).
- **`reset_state()`** — test helper dropping the registry and context.

### `emulation.py` (369 lines) — what the pinned backend does not express

- **Precision casts:** `cast_tree` / `cast_param` and
  `install_precision_hooks` apply FSDP2's `param_dtype` to the parameters
  *before* dispatch (Megatron-FSDP builds its compute buffers from the
  parameter dtype) and install optional forward input / output casts
  (`cast_forward_inputs`, `output_dtype`).
- **Reshard emulation:** `install_unshard_hook` / `run_unshard_hook` add a
  post-forward `unshard()` hook for `reshard_after_forward=False`; the
  pinned `SchedulePolicy` has no such field. Backward reduce-scatter is
  untouched.
- **Gradient scaling:** `grad_scale_for` maps FSDP2's divide factor onto
  Megatron `grad_scale = mesh_numel / factor`; `mesh_numel` and
  `shard_group_size` read sizes from real or fake meshes.
- **HSDP fallback:** when a backend version rejects native 2D placements,
  `apply_emulated_last_axis` shards the last axis on the submesh and
  averages gradients (and optimizer state, when a hook is available) across
  the replicate axes with `allreduce_replicate_grads` /
  `allreduce_optimizer_state`.
- Small mesh introspection helpers keep this module importable without torch.

### `module.py` (39 lines) — `FSDPModule`

Marker mixin attached to every wrapped module so `isinstance(m,
FSDPModule)` matches VeOmni's own checks (it swaps the import together with
`fully_shard`). Post-wrap methods:

| method | effect |
|---|---|
| `set_modules_to_forward_prefetch` / `..._backward_prefetch` | recorded in the spec (`record_prefetch`) |
| `set_gradient_divide_factor` / `set_reduce_scatter_divide_factor` | recorded; maps to `grad_scale` |
| `set_force_sum_reduction_for_comms` | recorded in the spec |

### `policy.py` (36 lines) — `MixedPrecisionPolicy`

FSDP2-shaped dataclass with exactly the fields VeOmni constructs:
`param_dtype`, `reduce_dtype`, `output_dtype`, `cast_forward_inputs`.
`megatron_fields()` maps `reduce_dtype` onto `main_grads_dtype` /
`grad_comm_dtype`; `param_dtype` is applied by the emulation cast and is not
written to `main_params_dtype` (the FP32 optimizer master).

### `expert_view.py` (53 lines) — `ExpertWeightShim`

Shape metadata, not a tensor copy. `ExpertWeightShim.from_shard_spec(spec,
name)` binds to a flattened `Shard(1)` parameter (`spec.shard1_flats`).
Calling the shim on the gathered weight returns
`expert_compute_view(weight, logical_shape, packed=True)`: a zero-copy view
`[E, hidden, out]` of the flat `[E * hidden, out]` tensor (or the weight
itself if it already has the logical shape). It rejects a sharded DTensor so
a local slice is never mistaken for a weight. Autograd maps the view's
gradient back to the flat source tensor; the view is not cached and is not
assigned back to the module.

### `checkpoint.py` (32 lines) — shard metadata helpers

- `fsdp_shard_dim(module)` — the uniform requested FSDP shard dimension.
- `whole_expert_shard0(module)` — true when every owned parameter was
  explicitly placed on `Shard(0)` (for an EP-local expert tensor that means
  whole-expert shards).

Used by callers that need to interpret the recorded placement, not by the
dispatch path.

### `megatron_patch.py` (17 lines) — capability probe

`schedule_policy_supports_reshard(schedule_cls)` checks whether the backend's
`SchedulePolicy` dataclass has a `reshard_after_forward` field. If it does,
the shim passes `schedule_policy=SchedulePolicy(reshard_after_forward=...)`;
the pinned backend does not, so the hook emulation in `emulation.py` is used.

### `backend.py` (99 lines) — lazy backend loader

`MegatronFSDPBackend` carries the symbols actually found in the installed
tree: `fully_shard`, `fully_shard_context`, `placements_cls`,
`fsdp_context_cls`, `mixed_precision_cls`, `import_path`. `load_backend()`
tries `megatron_fsdp.experimental.fully_shard` and then the in-tree path,
caches the result in `_CACHED`, and returns `None` when the package is
missing — in that case the contract is still recorded and `dispatched`
stays `False`. Deliberately avoids the model-level
`FullyShardedDataParallelV2` / `fully_shard_model` API, which needs a
Megatron `TransformerConfig` and a model-level mesh.

### `__init__.py` (24 lines)

Public exports: `fully_shard`, `fully_shard_spec`, `finalize`,
`megatron_fully_shard_kwargs`, `FSDPModule`, `MixedPrecisionPolicy`,
`ExpertWeightShim`, `fsdp_shard_dim`, `whole_expert_shard0`.

## The expert path

Qwen3.5-MoE stores one expert parameter per projection:
`gate_up_proj [E, 2I, H]` and `down_proj [E, H, I]` (experts packed on the
leading axis). VeOmni asks FSDP2 for `Shard(1)` over the EP-FSDP mesh.

1. `_shard1_flat` flattens `[E, hidden, out]` to `[E * hidden, out]` and the
   shard becomes `Shard(0)` on that flat axis. The recorded original shape
   and flat shape live in `spec.shard1_flats`.
2. At dispatch the backend sees the flattened parameter; the optimizer and
   gradients stay in that flat layout.
3. After all-gather, the VeOmni expert kernel boundary calls
   `ExpertWeightShim.from_shard_spec(spec, name)` (wired in the Qwen adapter
   for `gate_up_proj` and `down_proj`) to view the full weight back as
   `[E, hidden, out]` for the kernel.

For a whole-expert layout (`Shard(0)` on the expert axis, no flattening)
`whole_expert_shard0(module)` reports it and `ExpertWeightShim` is not
needed.

## Tests

All three files are standard-library-only; they run without torch or CUDA.

```bash
python3 -B -m unittest discover -s tests/unit_tests/distributed/mfsdp_v2 -p 'test_fsdp2_shim_*.py'
```

- `test_fsdp2_shim_contract.py` — 24 tests with plain Python module / mesh
  stand-ins: placement decisions, HSDP placements and gradient partial,
  `Shard(1)` flattening and restore, dispatch kwargs, mixed-precision field
  mapping, reshard resolution, ignored parameters, HSDP fallback.
- `test_fsdp2_shim_expert_view.py` — 4 tests for `ExpertWeightShim` views
  (packed view, identity view, rejection of local DTensor slices).
- `test_fsdp2_shim_expert_layout_oracle.py` — 2 independent layout-math
  oracle tests.

## Related material

- `README.md` — usage, shard layouts, validation scope.
- PR #193 (full shim demo / RFC) and PR #194 (minimal dense + HSDP subset).
- PR #195 — single-grouped expert weight storage for TE CC_GGEMM.
- `veomni-mfsdp-v2/` in the working notes has the Qwen3.6 run record and the
  GB200 validation receipts.
