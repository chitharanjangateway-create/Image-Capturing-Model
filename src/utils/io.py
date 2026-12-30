"""Checkpoint & JSON/YAML I/O helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import torch
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_checkpoint(
    model: torch.nn.Module,
    config: Dict[str, Any],
    vocab_path: str | Path,
    metrics: Dict[str, Any],
    out_path: str | Path,
) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "vocab_path": str(vocab_path),
            "metrics": metrics,
        },
        p,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> Dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=False)
