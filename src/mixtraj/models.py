"""Model registry and factory utilities.

New models can be plugged into the training pipeline by registering a class that
accepts the configured keyword arguments and returns ``{"logits": ..., "loss": ...}``
from ``forward``.
"""

from __future__ import annotations

import inspect
from typing import Dict, Type

import torch.nn as nn

from mixtraj.model import MixTRAJ


MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "mixtraj": MixTRAJ,
}


def register_model(name: str, model_cls: Type[nn.Module]) -> None:
    """Register a model class for config-driven construction."""
    key = name.lower().strip()
    if not key:
        raise ValueError("model name cannot be empty")
    MODEL_REGISTRY[key] = model_cls


def build_model(model_cfg: Dict, vocab_size: int) -> nn.Module:
    """Build a model from config.

    Config example:
        model:
          name: mixtraj
          hidden_size: 256
    """
    cfg = dict(model_cfg)
    name = str(cfg.pop("name", "mixtraj")).lower()
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{name}'. Available models: {available}")

    model_cls = MODEL_REGISTRY[name]
    cfg["vocab_size"] = vocab_size

    signature = inspect.signature(model_cls.__init__)
    accepted = {key for key in signature.parameters if key != "self"}
    kwargs = {key: value for key, value in cfg.items() if key in accepted}
    return model_cls(**kwargs)
