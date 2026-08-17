from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .checkpoint import load_model
from .config import sha256_file, write_json
from .dataset import EvaluationDataset
from .search import beam_search


def evaluate(
    checkpoint: Path,
    data_root: Path,
    *,
    beam_sizes: Sequence[int],
    device: str,
) -> dict:
    torch_device = torch.device(device)
    model = load_model(checkpoint, map_location=torch_device).to(torch_device).eval()
    dataset = EvaluationDataset(data_root)
    results = {}
    for beam_size in beam_sizes:
        scores = [
            beam_search(
                model,
                item["penalty"],
                item["satisfaction"],
                beam_size=beam_size,
                device=torch_device,
            ).raw_score
            for item in dataset
        ]
        results[str(beam_size)] = {
            "count": len(scores),
            "mean_raw_score": float(np.mean(scores)),
            "raw_scores": scores,
        }
    return {
        "format_version": 1,
        "checkpoint_sha256": sha256_file(checkpoint),
        "beam_results": results,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate greedy or beam search")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 104])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = evaluate(
        args.checkpoint,
        args.data,
        beam_sizes=args.beam_sizes,
        device=args.device,
    )
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
