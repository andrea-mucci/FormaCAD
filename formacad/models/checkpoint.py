"""Restricted restoration for trusted local inference checkpoints with dense CPU state."""

import torch


def restore(path, factory, **expected):
    """Check family metadata and every tensor before loading. Return remaining metadata."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    return restore_record(record, factory, **expected)


def restore_record(record, factory, **expected):
    """Consume one already weights-only-loaded CPU record without reopening its path."""
    if not isinstance(record, dict):
        raise ValueError("expected a checkpoint mapping")
    for key, value in expected.items():
        actual = record.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError("unmatched checkpoint metadata")
    weights = record.pop("weights", None)
    model = factory()
    target = model.state_dict()
    if not isinstance(weights, dict) or not target or weights.keys() != target.keys():
        raise ValueError("unexpected checkpoint fields")
    for key, expected_tensor in target.items():
        tensor = weights[key]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.shape != expected_tensor.shape
            or tensor.dtype != expected_tensor.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("invalid checkpoint tensor")
    model.load_state_dict(weights, strict=True)
    return model.eval(), record
