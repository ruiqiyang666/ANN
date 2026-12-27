"""Compatibility imports for the original neural_net.py entrypoint."""

from networks.multitask import (
    ARCHS,
    SCALE,
    CausalBlock,
    MultiTaskNet,
    decode,
    normalize_inputs,
    encode_frame,
)

__all__ = [
    "ARCHS",
    "SCALE",
    "CausalBlock",
    "MultiTaskNet",
    "decode",
    "normalize_inputs",
    "encode_frame",
]
