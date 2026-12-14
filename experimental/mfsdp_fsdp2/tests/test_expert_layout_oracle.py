"""CPU-only layout oracle, independent of torch, the adapter and CUDA."""

import unittest


def placement_indices(experts, hidden, rank, world, *, flattened):
    if min(experts, hidden, world) <= 0 or not 0 <= rank < world:
        raise ValueError("invalid expert layout dimensions or rank")
    if hidden % world:
        raise ValueError("hidden must divide evenly across the shard group")
    local_hidden = hidden // world
    if flattened:
        size = experts * local_hidden
        return range(rank * size, (rank + 1) * size)
    return [
        e * hidden + h
        for e in range(experts)
        for h in range(rank * local_hidden, (rank + 1) * local_hidden)
    ]


def assemble(shards, layouts, size):
    result = [None] * size
    for data, indices in zip(shards, layouts):
        for value, index in zip(data, indices):
            if result[index] is not None:
                raise ValueError("duplicate index")
            result[index] = value
    if None in result:
        raise ValueError("missing index")
    return result


class ExpertLayoutOracle(unittest.TestCase):
    def test_forward_gradient_and_sgd_reconstruction(self):
        for experts in (1, 3):
            with self.subTest(experts=experts):
                hidden, world = 4, 2
                weights = list(range(1, experts * hidden + 1))
                features = [e + h + 1 for e in range(experts) for h in range(hidden)]
                outputs = [
                    sum(weights[i] * features[i] for i in range(e * hidden, (e + 1) * hidden))
                    for e in range(experts)
                ]
                # Analytic d(0.5 * sum(output**2))/dw, preserving expert identity.
                grads = [outputs[i // hidden] * x for i, x in enumerate(features)]
                expected = [w - 0.125 * g for w, g in zip(weights, grads)]
                layouts = {
                    flattened: [
                        placement_indices(experts, hidden, r, world, flattened=flattened)
                        for r in range(world)
                    ]
                    for flattened in (False, True)
                }
                self.assertEqual(list(layouts[False][0]) == list(layouts[True][0]), experts == 1)
                for layout in layouts.values():
                    shard_w = [[weights[i] for i in indices] for indices in layout]
                    shard_g = [[grads[i] for i in indices] for indices in layout]
                    full = assemble(shard_w, layout, len(weights))
                    actual = [
                        sum(full[i] * features[i] for i in range(e * hidden, (e + 1) * hidden))
                        for e in range(experts)
                    ]
                    self.assertEqual(actual, outputs)
                    self.assertEqual(assemble(shard_g, layout, len(grads)), grads)
                    updated = [
                        [w - 0.125 * g for w, g in zip(ws, gs)] for ws, gs in zip(shard_w, shard_g)
                    ]
                    self.assertEqual(assemble(updated, layout, len(weights)), expected)
                if experts > 1:
                    flat_shards = [[grads[i] for i in indices] for indices in layouts[True]]
                    self.assertNotEqual(assemble(flat_shards, layouts[False], len(grads)), grads)

    def test_indivisible_hidden_fails_even_if_flat_is_divisible(self):
        with self.assertRaises(ValueError):
            placement_indices(2, 3, 0, 2, flattened=True)
