from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import sha256_file
from .problem import CONTESTS, DAYS


def load_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    count = int(manifest["count"])
    if count < 1:
        raise ValueError("empty dataset")
    return manifest


class TeacherDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        root: str | Path,
        *,
        paths: Sequence[Path] | None = None,
        verify_hashes: bool = False,
    ) -> None:
        self.root = Path(root)
        self.manifest = load_manifest(self.root)
        if paths is None:
            self.paths = [
                self.root / record["sample"] for record in self.manifest["records"]
            ]
        else:
            self.paths = list(paths)
        if len(self.paths) != int(self.manifest["count"]):
            raise ValueError("manifest/sample count mismatch")
        if verify_hashes:
            hashes = {
                self.root / record["sample"]: record["sample_sha256"]
                for record in self.manifest["records"]
            }
            for path in self.paths:
                if sha256_file(path) != hashes[path]:
                    raise RuntimeError(f"sample hash mismatch: {path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        with np.load(self.paths[index], allow_pickle=False) as data:
            penalty = data["penalty"].astype(np.int64, copy=True)
            satisfaction = data["satisfaction"].astype(np.int64, copy=True)
            actions = data["actions"].astype(np.int64, copy=True)
            scores = data["scores"].astype(np.int64, copy=True)
            instance_seed = int(data["instance_seed"])
            teacher_seeds = data["teacher_seeds"].astype(np.int64, copy=True)
        if penalty.shape != (CONTESTS,) or satisfaction.shape != (DAYS, CONTESTS):
            raise ValueError("teacher instance shape mismatch")
        if actions.shape != (2, DAYS) or scores.shape != (2,):
            raise ValueError("the final recipe requires two teacher candidates")
        return {
            "penalty": torch.from_numpy(penalty).to(torch.int32),
            "satisfaction": torch.from_numpy(satisfaction).to(torch.int32),
            "actions": torch.from_numpy(actions).long(),
            "scores": torch.from_numpy(scores),
            "best_index": torch.tensor(int(np.argmax(scores)), dtype=torch.long),
            "instance_seed": torch.tensor(instance_seed, dtype=torch.long),
            "teacher_seeds": torch.from_numpy(teacher_seeds).long(),
        }


class EvaluationDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, root: str | Path, *, verify_hashes: bool = False) -> None:
        self.root = Path(root)
        self.manifest = load_manifest(self.root)
        self.records = self.manifest["records"]
        self.paths = [self.root / record["sample"] for record in self.records]
        if verify_hashes:
            for path, record in zip(self.paths, self.records, strict=True):
                if sha256_file(path) != record["sample_sha256"]:
                    raise RuntimeError(f"sample hash mismatch: {path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        with np.load(self.paths[index], allow_pickle=False) as data:
            penalty = data["penalty"].astype(np.int64, copy=True)
            satisfaction = data["satisfaction"].astype(np.int64, copy=True)
            instance_seed = int(data["instance_seed"])
        return {
            "penalty": torch.from_numpy(penalty).to(torch.int32),
            "satisfaction": torch.from_numpy(satisfaction).to(torch.int32),
            "instance_seed": torch.tensor(instance_seed, dtype=torch.long),
        }
