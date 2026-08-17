from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import Architecture, ReproModel


def save_checkpoint(
    path: str | Path,
    *,
    model: ReproModel,
    epoch: int,
    global_step: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "architecture": model.architecture.to_dict(),
        "model": model.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "metrics": metrics,
        "config": config,
        "torch_version": str(torch.__version__),
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_model(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> ReproModel:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model = ReproModel(Architecture(**payload.get("architecture", {})))
    model.load_state_dict(payload["model"], strict=True)
    return model
