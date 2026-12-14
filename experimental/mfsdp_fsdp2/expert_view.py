"""Explicit, opt-in view for expert kernels using the packed adapter layout."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertWeightShim:
    """Keep only shape metadata; pass the current weight on every forward."""

    logical_shape: tuple[int, int, int]

    @classmethod
    def from_shard_spec(cls, spec, name):
        """Bind a parameter name relative to the module passed to fully_shard."""
        flats = [entry for entry in spec.shard1_flats if entry.name == name]
        if len(flats) != 1:
            raise ValueError(f'Expected one packed Shard(1) parameter named {name!r}')
        logical = tuple(flats[0].original_shape)
        if (
            len(logical) != 3
            or min(logical) <= 0
            or tuple(flats[0].flat_shape) != (logical[0] * logical[1], logical[2])
        ):
            raise ValueError(f'{name!r} does not have an [expert, hidden, out] packing')
        return cls(logical)

    def __call__(self, weight):
        return expert_compute_view(weight, self.logical_shape, packed=True)


def expert_compute_view(weight, logical_shape, *, packed=False):
    """Use at the compute boundary, on the currently bound unsharded weight.

    Autograd maps the view's gradient back to the flat source tensor. Do not
    assign this view back to the module or cache it across forwards.
    """
    shape = tuple(logical_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError('Expected positive [expert, hidden, out] dimensions')
    # A sharded DTensor can report exactly the right *global* shape. Reject it
    # before using shape as evidence that the local all-gather has completed.
    if packed and callable(getattr(type(weight), 'to_local', None)):
        raise RuntimeError(
            'ExpertWeightShim requires the full unsharded compute weight, not a DTensor'
        )
    actual = tuple(weight.shape)
    if actual == shape:
        return weight
    if packed and actual == (shape[0] * shape[1], shape[2]):
        return weight.view(shape)
    raise RuntimeError(
        f'Unexpected expert weight shape {actual}; expected {shape} (packed={packed})'
    )
