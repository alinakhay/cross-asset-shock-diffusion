from __future__ import annotations

import importlib

from shockdiff.signals.base import AlphaModel


def load_alpha_model(path: str) -> AlphaModel:
    try:
        module_name, class_name = path.split(":", 1)
    except ValueError as exc:
        raise ValueError("Alpha model must use 'module.path:ClassName'") from exc
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Requested alpha module {module_name!r} is unavailable") from exc
    model = getattr(module, class_name)()
    if not isinstance(model, AlphaModel):
        raise TypeError(f"{path} must implement AlphaModel")
    return model
