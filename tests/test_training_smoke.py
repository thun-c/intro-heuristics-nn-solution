import json
from pathlib import Path

from neural_schedule.config import load_config
from neural_schedule.train import build_schedule, schedule_hash


ROOT = Path(__file__).resolve().parents[1]


def test_final_config_derives_frozen_steps() -> None:
    config = load_config(ROOT / "configs/final_65536.json")
    assert config["derived"] == {
        "steps_per_epoch": 16_384,
        "total_steps": 1_966_080,
        "warmup_steps": 51_200,
    }


def test_schedule_is_deterministic() -> None:
    first = build_schedule(8, 2, 0, 2026080603)
    second = build_schedule(8, 2, 0, 2026080603)
    assert schedule_hash(first) == schedule_hash(second)
    assert schedule_hash(first) == "365a9bf1a4f040ae90304f3b73c91582e845c1369fd9dad90d9d25c6aa5f5e0f"
