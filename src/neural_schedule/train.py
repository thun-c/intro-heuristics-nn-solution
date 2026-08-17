from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .checkpoint import save_checkpoint
from .config import load_config, write_json
from .dataset import EvaluationDataset, TeacherDataset
from .model import ReproModel, previous_action_sequence
from .search import beam_search

EXPECTED_PARAMETER_COUNT = 165_248


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_float32_matmul_precision("highest")


def build_schedule(
    count: int, epochs: int, training_seed: int, base_seed_word: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(
        np.random.SeedSequence([base_seed_word, training_seed, 0])
    )
    order = np.stack([rng.permutation(count) for _ in range(epochs)]).astype(
        np.int64
    )
    permutations = np.empty((epochs, count, 26), dtype=np.uint8)
    reverse = np.empty((epochs, count), dtype=np.uint8)
    for epoch in range(epochs):
        for occurrence in range(count):
            permutations[epoch, occurrence] = rng.permutation(26)
            reverse[epoch, occurrence] = rng.integers(0, 2)
    return {
        "order": order,
        "contest_permutation": permutations,
        "time_reverse": reverse,
    }


def schedule_hash(schedule: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(schedule):
        value = schedule[key]
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def augment(
    item: dict[str, Tensor], permutation: np.ndarray, time_reverse: bool
) -> dict[str, Tensor]:
    mapping = torch.as_tensor(permutation, dtype=torch.long)
    inverse = torch.argsort(mapping)
    result = {key: value.clone() for key, value in item.items()}
    result["penalty"] = item["penalty"][inverse]
    result["satisfaction"] = item["satisfaction"][:, inverse]
    result["actions"] = mapping[item["actions"]]
    if time_reverse:
        result["satisfaction"] = torch.flip(result["satisfaction"], (0,))
        result["actions"] = torch.flip(result["actions"], (1,))
    return result


def stack(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def candidate_weights(scores: Tensor, temperature: float, uniform_mass: float) -> Tensor:
    centered = scores - scores.max(dim=1, keepdim=True).values
    score_weight = torch.softmax(centered / temperature, dim=1)
    uniform = torch.full_like(score_weight, 1.0 / score_weight.shape[1])
    return (1.0 - uniform_mass) * score_weight + uniform_mass * uniform


def imitation_loss(
    model: ReproModel,
    batch: dict[str, Tensor],
    *,
    candidate_temperature: float,
    candidate_uniform_mass: float,
) -> tuple[Tensor, float]:
    penalty = batch["penalty"]
    satisfaction = batch["satisfaction"]
    actions = batch["actions"]
    scores = batch["scores"]
    batch_size, candidates, days = actions.shape
    arch = model.architecture
    features = model.encode_instance(penalty, satisfaction)
    features = features.unsqueeze(2).expand(
        days, batch_size, candidates, arch.contests, arch.state_size
    )
    features = features.reshape(
        days, batch_size * candidates, arch.contests, arch.state_size
    )
    flat_actions = actions.reshape(batch_size * candidates, days)
    previous = previous_action_sequence(flat_actions, arch.contests)
    logits, _ = model.decoder.forward_sequence(features, previous)
    targets = flat_actions.transpose(0, 1).contiguous()
    token_nll = F.cross_entropy(
        logits.float().reshape(-1, arch.contests),
        targets.reshape(-1),
        reduction="none",
    ).reshape(days, batch_size, candidates)
    sequence_nll = token_nll.mean(dim=0)
    weights = candidate_weights(
        scores.float(), candidate_temperature, candidate_uniform_mass
    )
    loss = (sequence_nll * weights).sum(dim=1).mean()
    accuracy = float((logits.argmax(dim=-1) == targets).float().mean().detach())
    return loss, accuracy


@torch.inference_mode()
def selection_score(
    model: ReproModel, dataset: EvaluationDataset, device: torch.device
) -> float:
    model.eval()
    scores = []
    for item in dataset:
        scores.append(
            beam_search(
                model,
                item["penalty"],
                item["satisfaction"],
                beam_size=1,
                device=device,
            ).raw_score
        )
    return float(np.mean(scores))


def train(
    config: dict[str, Any],
    data_root: Path,
    selection_root: Path,
    run_dir: Path,
    *,
    device_override: str | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    settings = config["training"]
    seed = int(settings["seed"])
    deterministic = bool(settings["deterministic"])
    torch.set_num_threads(int(settings["torch_threads"]))
    seed_everything(seed, deterministic)
    device = torch.device(device_override or settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu for a smoke run")
    dataset = TeacherDataset(data_root)
    selection = EvaluationDataset(selection_root)
    count = len(dataset)
    batch_size = int(settings["batch_size"])
    epochs = int(settings["epochs"])
    if count != int(config["dataset"]["count"]) and not dataset.manifest.get("smoke"):
        raise ValueError("config/dataset count mismatch")
    if max_epochs is not None:
        epochs = min(epochs, max_epochs)
        print("LIMITED TRAINING: this does not reproduce the final checkpoint")
    steps_per_epoch = count // batch_size
    total_steps = int(settings["epochs"]) * steps_per_epoch
    warmup_steps = round(total_steps * float(settings["warmup_ratio"]))
    model = ReproModel().to(device)
    if sum(parameter.numel() for parameter in model.parameters()) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("model parameter-count mismatch")
    schedule = build_schedule(
        count,
        int(settings["epochs"]),
        seed,
        int(settings["base_seed_word"]),
    )
    schedule_digest = schedule_hash(schedule)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "training_schedule.npz").open("wb") as stream:
        np.savez_compressed(stream, **schedule)
    frozen_config = {
        **config,
        "derived": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "schedule_sha256": schedule_digest,
        },
    }
    write_json(run_dir / "config.json", frozen_config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    best_score = selection_score(model, selection, device)
    best_epoch = 0
    save_checkpoint(
        run_dir / "best.pt",
        model=model,
        epoch=0,
        global_step=0,
        metrics={"selection_greedy_raw": best_score},
        config=frozen_config,
    )
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text(
        json.dumps({"epoch": 0, "selection_greedy_raw": best_score}) + "\n",
        encoding="utf-8",
    )
    global_step = 0
    for epoch in range(epochs):
        model.train()
        losses: list[float] = []
        accuracies: list[float] = []
        for step in range(steps_per_epoch):
            begin = step * batch_size
            items = []
            for occurrence in range(begin, begin + batch_size):
                index = int(schedule["order"][epoch, occurrence])
                items.append(
                    augment(
                        dataset[index],
                        schedule["contest_permutation"][epoch, occurrence],
                        bool(schedule["time_reverse"][epoch, occurrence]),
                    )
                )
            batch = {
                key: value.to(device) for key, value in stack(items).items()
            }
            optimizer.zero_grad(set_to_none=True)
            loss, accuracy = imitation_loss(
                model,
                batch,
                candidate_temperature=float(settings["candidate_temperature"]),
                candidate_uniform_mass=float(settings["candidate_uniform_mass"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(settings["gradient_clip"])
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            losses.append(float(loss.detach()))
            accuracies.append(accuracy)
        score = selection_score(model, selection, device)
        row = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_e1_loss": float(np.mean(losses)),
            "teacher_action_accuracy": float(np.mean(accuracies)),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "selection_greedy_raw": score,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            save_checkpoint(
                run_dir / "best.pt",
                model=model,
                epoch=best_epoch,
                global_step=global_step,
                metrics={"selection_greedy_raw": best_score},
                config=frozen_config,
            )
    completion = {
        "status": "complete",
        "epochs": epochs,
        "global_steps": global_step,
        "best_epoch": best_epoch,
        "best_selection_greedy_raw": best_score,
        "schedule_sha256": schedule_digest,
    }
    write_json(run_dir / "completed.json", completion)
    return completion


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the final weighted-imitation model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--selection-data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--max-epochs", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = train(
        load_config(args.config),
        args.data,
        args.selection_data,
        args.run_dir,
        device_override=args.device,
        max_epochs=args.max_epochs,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
