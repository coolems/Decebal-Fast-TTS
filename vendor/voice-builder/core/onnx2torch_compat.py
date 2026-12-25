"""Runtime compatibility patches for the frozen ONNX-to-PyTorch graphs.

The public Supertonic 3 models use ONNX ``Slice`` nodes extensively.  The
onnx2torch 1.x converter indexes tensors with a Python list of slices.  PyTorch
routes that deprecated form through sequence/tensor-list handling; on MPS that
can materialize the tensor on the host and synchronise the Metal command
buffer.  A tuple of slices is the supported form and has identical Slice
semantics without the tensor-list conversion.
"""

from __future__ import annotations

from typing import Any


def install_slice_indexing_compatibility() -> None:
    """Make converted ONNX Slice modules use tuple-based tensor indexing.

    The patch is deliberately process-local: it leaves installed packages and
    model artifacts untouched, while converted modules resolve ``_do_slice``
    from this module each time they run.
    """
    try:
        from onnx2torch.node_converters import slice as slice_converter
    except ImportError:
        return

    if getattr(slice_converter, "_supertonic_tuple_slice_patch", False):
        return

    def do_slice(
        tensor: Any,
        flip_dims: list[Any],
        positive_axis_slices: list[Any],
        negative_axis_slices: list[Any],
    ) -> Any:
        import torch

        if flip_dims:
            tensor = torch.flip(tensor, dims=flip_dims)
        if positive_axis_slices:
            tensor = tensor[tuple(positive_axis_slices)]
        if negative_axis_slices:
            tensor = tensor[tuple(negative_axis_slices)]
        return tensor

    slice_converter._do_slice = do_slice
    slice_converter._supertonic_tuple_slice_patch = True
