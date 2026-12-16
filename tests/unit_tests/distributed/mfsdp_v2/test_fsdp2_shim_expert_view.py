import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

# The shim lives beside the Megatron package, under experimental/.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experimental"))

from mfsdp_fsdp2 import ExpertWeightShim  # noqa: E402
from mfsdp_fsdp2.expert_view import expert_compute_view  # noqa: E402


class TensorStub:
    def __init__(self, shape):
        self.shape = shape
        self.views = []

    def view(self, shape):
        self.views.append(shape)
        return TensorStub(shape)


class ExpertComputeViewTest(unittest.TestCase):
    def test_packed_view_leaves_original_shape_unchanged(self):
        for experts in (1, 3):
            shape = (experts, 16, 8)
            flat = TensorStub((experts * 16, 8))
            view = expert_compute_view(flat, shape, packed=True)
            self.assertEqual(view.shape, shape)
            self.assertEqual(flat.views, [shape])
            self.assertEqual(flat.shape, (experts * 16, 8))

    def test_binding_uses_name_and_does_not_retain_parameter(self):
        entry = SimpleNamespace(
            name='experts.weight', original_shape=(3, 16, 8), flat_shape=(48, 8)
        )
        spec = SimpleNamespace(shard1_flats=(entry,))
        shim = ExpertWeightShim.from_shard_spec(spec, 'experts.weight')
        for weight in (TensorStub((48, 8)), TensorStub((48, 8))):
            self.assertEqual(shim(weight).shape, (3, 16, 8))
            self.assertEqual(weight.views, [(3, 16, 8)])
        with self.assertRaisesRegex(ValueError, 'Expected one packed'):
            ExpertWeightShim.from_shard_spec(spec, 'weight')
        entry.flat_shape = (24, 8)
        with self.assertRaisesRegex(ValueError, 'does not have'):
            ExpertWeightShim.from_shard_spec(spec, 'experts.weight')

    def test_shim_rejects_local_slice_and_dtensor_global_shape(self):
        class ShardedTensor(TensorStub):
            def to_local(self):
                raise AssertionError('The shim must not consume local shards')

        shim = ExpertWeightShim((3, 16, 8))
        with self.assertRaisesRegex(RuntimeError, 'Unexpected expert weight shape'):
            shim(TensorStub((24, 8)))
        with self.assertRaisesRegex(RuntimeError, 'full unsharded compute weight'):
            shim(ShardedTensor((48, 8)))

    def test_native_is_identity_and_flat_requires_opt_in(self):
        native = TensorStub((3, 16, 8))
        self.assertIs(expert_compute_view(native, native.shape), native)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected expert weight shape'):
            expert_compute_view(TensorStub((48, 8)), native.shape)
