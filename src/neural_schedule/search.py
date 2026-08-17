from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .model import ReproModel
from .problem import raw_score


@dataclass(frozen=True)
class SearchResult:
    actions: np.ndarray
    raw_score: int
    sequence_log_probability: float


@torch.inference_mode()
def beam_search(
    model: ReproModel,
    penalty: np.ndarray | Tensor,
    satisfaction: np.ndarray | Tensor,
    *,
    beam_size: int,
    device: torch.device | str,
) -> SearchResult:
    if beam_size < 1:
        raise ValueError("beam size must be positive")
    device = torch.device(device)
    penalty_np = np.asarray(
        penalty.detach().cpu() if isinstance(penalty, Tensor) else penalty,
        dtype=np.int64,
    )
    satisfaction_np = np.asarray(
        satisfaction.detach().cpu() if isinstance(satisfaction, Tensor) else satisfaction,
        dtype=np.int64,
    )
    arch = model.architecture
    penalty_tensor = torch.as_tensor(penalty_np, dtype=torch.int32, device=device)[None]
    satisfaction_tensor = torch.as_tensor(
        satisfaction_np, dtype=torch.int32, device=device
    )[None]
    features = model.encode_instance(penalty_tensor, satisfaction_tensor)
    features = features.expand(-1, beam_size, -1, -1).contiguous()
    dtype = next(model.parameters()).dtype
    previous = torch.zeros((1, beam_size, arch.contests), dtype=torch.int32, device=device)
    hidden = torch.zeros(
        (1, beam_size * arch.contests, arch.state_size), dtype=dtype, device=device
    )
    total = torch.full((beam_size,), -1000.0, dtype=torch.float32, device=device)
    total[0] = 0
    histories = torch.zeros((beam_size, arch.days), dtype=torch.long, device=device)
    for day in range(arch.days):
        logits, next_hidden = model.decoder(features[day : day + 1], previous, hidden)
        log_probability = F.log_softmax(logits.squeeze(0).float(), dim=1)
        total, indices = torch.topk((total[:, None] + log_probability).reshape(-1), beam_size)
        parent = torch.div(indices, arch.contests, rounding_mode="floor")
        contest = indices - parent * arch.contests
        next_hidden = next_hidden.reshape(1, beam_size, arch.contests, arch.state_size)
        hidden = next_hidden[:, parent].reshape(1, beam_size * arch.contests, arch.state_size)
        histories = histories[parent].clone()
        histories[:, day] = contest
        previous = F.one_hot(contest, arch.contests).to(torch.int32).unsqueeze(0)
    candidates = histories.cpu().numpy().astype(np.uint8)
    scores = np.asarray(
        [raw_score(penalty_np, satisfaction_np, actions) for actions in candidates]
    )
    best = int(np.argmax(scores))
    return SearchResult(candidates[best], int(scores[best]), float(total[best]))
