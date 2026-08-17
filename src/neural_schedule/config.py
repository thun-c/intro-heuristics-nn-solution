from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    config = json.loads(source.read_text(encoding="utf-8"))
    if config.get("format_version") != 1:
        raise ValueError("unsupported config format")
    dataset = config["dataset"]
    training = config["training"]
    count = int(dataset["count"])
    batch_size = int(training["batch_size"])
    if count < 1 or count % batch_size:
        raise ValueError("dataset count must be a positive multiple of batch size")
    if list(dataset["teacher_seeds"]) != [0, 1]:
        raise ValueError("the final recipe requires teacher seeds 0 and 1")
    steps_per_epoch = count // batch_size
    total_steps = int(training["epochs"]) * steps_per_epoch
    warmup_steps = round(total_steps * float(training["warmup_ratio"]))
    config["derived"] = {
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }
    return config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
