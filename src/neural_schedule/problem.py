from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONTESTS = 26
DAYS = 365


@dataclass(frozen=True)
class Instance:
    penalty: np.ndarray
    satisfaction: np.ndarray


def parse_instance(text: str) -> Instance:
    values = np.fromstring(text, dtype=np.int64, sep=" ")
    if values.size < 1 + CONTESTS:
        raise ValueError("input is too short")
    days = int(values[0])
    expected = 1 + CONTESTS + days * CONTESTS
    if days != DAYS or values.size != expected:
        raise ValueError(f"expected a {DAYS}-day instance with {expected} integers")
    penalty = values[1 : 1 + CONTESTS].astype(np.int16, copy=True)
    satisfaction = values[1 + CONTESTS :].reshape(days, CONTESTS)
    satisfaction = satisfaction.astype(np.int16, copy=True)
    if np.any(penalty < 0) or np.any(penalty > 100):
        raise ValueError("penalty is outside [0, 100]")
    if np.any(satisfaction < 0) or np.any(satisfaction > 20_000):
        raise ValueError("satisfaction is outside [0, 20000]")
    return Instance(penalty=penalty, satisfaction=satisfaction)


def load_instance(path: str | Path) -> Instance:
    return parse_instance(Path(path).read_text(encoding="utf-8"))


def parse_answer(text: str, days: int = DAYS) -> np.ndarray:
    values = np.fromstring(text, dtype=np.int64, sep=" ")
    if values.shape != (days,) or np.any(values < 1) or np.any(values > CONTESTS):
        raise ValueError(f"answer must contain {days} values in [1, 26]")
    return (values - 1).astype(np.uint8)


def raw_score(
    penalty: np.ndarray, satisfaction: np.ndarray, actions: np.ndarray
) -> int:
    penalty = np.asarray(penalty, dtype=np.int64)
    satisfaction = np.asarray(satisfaction, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    days = satisfaction.shape[0]
    if penalty.shape != (CONTESTS,) or satisfaction.shape != (days, CONTESTS):
        raise ValueError("instance shape mismatch")
    if actions.shape != (days,) or np.any(actions < 0) or np.any(actions >= CONTESTS):
        raise ValueError("action shape or range mismatch")
    last = np.zeros(CONTESTS, dtype=np.int64)
    score = 0
    for day0, contest_value in enumerate(actions):
        day = day0 + 1
        contest = int(contest_value)
        elapsed = day - int(last[contest])
        score += int(satisfaction[day0, contest])
        score -= int(penalty[contest]) * elapsed * (elapsed - 1) // 2
        last[contest] = day
    for contest in range(CONTESTS):
        elapsed = days + 1 - int(last[contest])
        score -= int(penalty[contest]) * elapsed * (elapsed - 1) // 2
    return int(score)


def contest_score(
    penalty: np.ndarray, satisfaction: np.ndarray, actions: np.ndarray
) -> int:
    return max(1_000_000 + raw_score(penalty, satisfaction, actions), 0)
