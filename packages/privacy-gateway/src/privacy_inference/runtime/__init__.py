"""Standalone Spark-X2.6-1.7B paired LoRA/location-head inference."""
from .chunks import iter_chunks
from ..protocol import LABELS

__all__ = ["SensitiveEntityModel", "NativeEntityModel", "PrivacyRecognizer", "Recognizer", "iter_chunks",
           "LABELS", "DEFAULT_THRESHOLD", "MAX_SPAN_LENGTH", "create_head"]


def __getattr__(name):
    if name == "NativeEntityModel":
        from .native import NativeEntityModel
        return NativeEntityModel
    if name in ("DEFAULT_THRESHOLD", "MAX_SPAN_LENGTH", "create_head"):
        from . import head
        return getattr(head, name)
    if name in ("SensitiveEntityModel", "PrivacyRecognizer", "Recognizer"):
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
