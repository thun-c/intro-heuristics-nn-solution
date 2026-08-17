from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Architecture:
    """Fixed tensor and operation contract reconstructed from the published model."""

    days: int = 365
    contests: int = 26
    state_size: int = 32
    channel_size: int = 64
    time_kernel_size: int = 99
    mixing_blocks: int = 7
    satisfaction_radix: int = 141
    satisfaction_quotients: int = 142
    satisfaction_remainders: int = 141
    penalty_values: int = 101
    previous_action_vocab: int = 16
    previous_action_embedding: int = 2

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class SingleHeadSelfAttention(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.weight_query = nn.Parameter(torch.empty(size, size))
        self.weight_key = nn.Parameter(torch.empty(size, size))
        self.weight_value = nn.Parameter(torch.empty(size, size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight_query)
        nn.init.xavier_uniform_(self.weight_key)
        nn.init.xavier_uniform_(self.weight_value)

    def forward(self, value: Tensor) -> Tensor:
        query = F.linear(value, self.weight_query)
        key = F.linear(value, self.weight_key)
        projected_value = F.linear(value, self.weight_value)
        return F.scaled_dot_product_attention(
            query.unsqueeze(-3),
            key.unsqueeze(-3),
            projected_value.unsqueeze(-3),
            dropout_p=0.0,
            is_causal=False,
        ).squeeze(-3)


class TypeTransformer(nn.Module):
    def __init__(self, architecture: Architecture) -> None:
        super().__init__()
        state = architecture.state_size
        channel = architecture.channel_size
        self.layer_norm_1 = nn.LayerNorm(state)
        self.attn_layer = SingleHeadSelfAttention(state)
        self.linear_layer_1 = nn.Linear(state, channel)
        self.layer_norm_2 = nn.LayerNorm(channel)
        self.linear_layer_2 = nn.Linear(channel, state)

    def forward(self, value: Tensor) -> Tensor:
        normalized = self.layer_norm_1(value)
        value = value + self.attn_layer(normalized)
        hidden = self.linear_layer_1(value)
        hidden = F.silu(self.layer_norm_2(hidden))
        return value + self.linear_layer_2(hidden)


class TimeConv(nn.Module):
    def __init__(self, architecture: Architecture) -> None:
        super().__init__()
        state = architecture.state_size
        channel = architecture.channel_size
        kernel = architecture.time_kernel_size
        self.linear_in = nn.Conv1d(state, channel, kernel_size=1, bias=False)
        self.conv = nn.Conv1d(
            channel,
            channel,
            kernel_size=kernel,
            padding=kernel // 2,
            groups=channel,
            bias=False,
        )
        self.linear_out = nn.Conv1d(channel, state, kernel_size=1, bias=True)
        self.bn_1 = nn.BatchNorm1d(channel)
        self.bn_2 = nn.BatchNorm1d(channel)

    def forward(self, value: Tensor) -> Tensor:
        batch, contests, days, state = value.shape
        residual = value
        hidden = value.reshape(batch * contests, days, state).transpose(1, 2)
        hidden = F.silu(self.bn_1(self.linear_in(hidden)))
        hidden = F.silu(self.bn_2(self.conv(hidden)))
        hidden = self.linear_out(hidden)
        hidden = hidden.transpose(1, 2).reshape(batch, contests, days, state)
        return residual + hidden


class MixingBlock(nn.Module):
    def __init__(self, architecture: Architecture) -> None:
        super().__init__()
        self.time_conv = TimeConv(architecture)
        self.type_transformer = TypeTransformer(architecture)

    def forward(self, value: Tensor) -> Tensor:
        value = self.time_conv(value)
        batch, contests, days, state = value.shape
        typed = value.permute(0, 2, 1, 3).reshape(batch * days, contests, state)
        typed = self.type_transformer(typed)
        return typed.reshape(batch, days, contests, state).permute(0, 2, 1, 3)


class InputProcessor(nn.Module):
    def __init__(self, architecture: Architecture) -> None:
        super().__init__()
        state = architecture.state_size
        self.architecture = architecture
        self.day_embedding_layer = nn.Embedding(architecture.days, state)
        self.quo_embedding_layer = nn.Embedding(
            architecture.satisfaction_quotients, state
        )
        self.rem_embedding_layer = nn.Embedding(
            architecture.satisfaction_remainders, state
        )
        self.penalty_embedding_layer = nn.Embedding(
            architecture.penalty_values, state
        )

    def forward(
        self, penalty: Tensor, satisfaction: Tensor, day: Tensor
    ) -> Tensor:
        arch = self.architecture
        if penalty.ndim != 2 or penalty.shape[-1] != arch.contests:
            raise ValueError("penalty must have shape [B, 26]")
        if satisfaction.ndim != 3 or satisfaction.shape[1:] != (
            arch.contests,
            arch.days,
        ):
            raise ValueError("satisfaction must have shape [B, 26, D]")
        if day.ndim != 2 or day.shape[-1] != arch.days:
            raise ValueError("day must have shape [B, D]")

        penalty = penalty.long()
        satisfaction = satisfaction.long()
        day = day.long()
        quotient = torch.div(
            satisfaction, arch.satisfaction_radix, rounding_mode="floor"
        )
        remainder = satisfaction - quotient * arch.satisfaction_radix
        value = self.quo_embedding_layer(quotient)
        value = value + self.rem_embedding_layer(remainder)
        value = value + self.penalty_embedding_layer(penalty).unsqueeze(2)
        value = value + self.day_embedding_layer(day).unsqueeze(1)
        return value


class FeatureEncoder(nn.Module):
    def __init__(self, architecture: Architecture | None = None) -> None:
        super().__init__()
        self.architecture = architecture or Architecture()
        self.input_processor = InputProcessor(self.architecture)
        self.mixing_blocks = nn.ModuleList(
            [MixingBlock(self.architecture) for _ in range(self.architecture.mixing_blocks)]
        )

    def forward(
        self, penalty: Tensor, satisfaction: Tensor, day: Tensor
    ) -> Tensor:
        value = self.input_processor(penalty, satisfaction, day)
        for block in self.mixing_blocks:
            value = block(value)
        return value.permute(2, 0, 1, 3).contiguous()


class StepDecoder(nn.Module):
    def __init__(self, architecture: Architecture | None = None) -> None:
        super().__init__()
        self.architecture = architecture or Architecture()
        arch = self.architecture
        self.contest_embedding_layer = nn.Embedding(
            arch.previous_action_vocab, arch.previous_action_embedding
        )
        self.rnn = nn.GRU(
            input_size=arch.state_size + arch.previous_action_embedding,
            hidden_size=arch.state_size,
            num_layers=1,
        )
        self.transformer = nn.ModuleList([TypeTransformer(arch)])
        self.classifier_head = nn.Linear(arch.state_size, 1, bias=False)

    def _post_rnn(self, hidden_sequence: Tensor) -> Tensor:
        days, batch, contests, state = hidden_sequence.shape
        value = hidden_sequence.reshape(days * batch, contests, state)
        for block in self.transformer:
            value = block(value)
        value = value.reshape(days, batch, contests, state)
        return self.classifier_head(value).squeeze(-1)

    def forward(
        self, features: Tensor, previous_action: Tensor, hidden: Tensor
    ) -> tuple[Tensor, Tensor]:
        arch = self.architecture
        if features.ndim != 4 or features.shape[0] != 1:
            raise ValueError("features must have shape [1, B, 26, 32]")
        batch = features.shape[1]
        if tuple(features.shape[2:]) != (arch.contests, arch.state_size):
            raise ValueError("feature shape mismatch")
        expected_previous = (1, batch, arch.contests)
        if tuple(previous_action.shape) != expected_previous:
            raise ValueError(f"previous_action must have shape {expected_previous}")
        if tuple(hidden.shape) != (1, batch * arch.contests, arch.state_size):
            raise ValueError("hidden must have shape [1, B*26, 32]")
        embedded = self.contest_embedding_layer(previous_action.long())
        rnn_input = torch.cat((features, embedded), dim=-1).reshape(
            1, batch * arch.contests, -1
        )
        rnn_output, next_hidden = self.rnn(rnn_input, hidden)
        rnn_output = rnn_output.reshape(
            1, batch, arch.contests, arch.state_size
        )
        return self._post_rnn(rnn_output), next_hidden

    def forward_sequence(
        self,
        features: Tensor,
        previous_action: Tensor,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        arch = self.architecture
        days, batch, contests, state = features.shape
        if contests != arch.contests or state != arch.state_size:
            raise ValueError("feature shape mismatch")
        if tuple(previous_action.shape) != (days, batch, contests):
            raise ValueError("previous_action shape mismatch")
        if hidden is None:
            hidden = features.new_zeros((1, batch * contests, state))
        embedded = self.contest_embedding_layer(previous_action.long())
        rnn_input = torch.cat((features, embedded), dim=-1).reshape(
            days, batch * contests, -1
        )
        rnn_output, next_hidden = self.rnn(rnn_input, hidden)
        rnn_output = rnn_output.reshape(days, batch, contests, state)
        return self._post_rnn(rnn_output), next_hidden


class ReproModel(nn.Module):
    def __init__(self, architecture: Architecture | None = None) -> None:
        super().__init__()
        self.architecture = architecture or Architecture()
        self.encoder = FeatureEncoder(self.architecture)
        self.decoder = StepDecoder(self.architecture)

    def encode_instance(
        self, penalty: Tensor, satisfaction_day_major: Tensor
    ) -> Tensor:
        batch = penalty.shape[0]
        day = torch.arange(
            self.architecture.days, device=penalty.device, dtype=torch.int32
        ).expand(batch, -1)
        satisfaction = satisfaction_day_major.transpose(1, 2).contiguous()
        return self.encoder(penalty, satisfaction, day)


def previous_action_sequence(actions: Tensor, contests: int = 26) -> Tensor:
    if actions.ndim != 2:
        raise ValueError("actions must have shape [B, D]")
    batch, days = actions.shape
    previous = torch.zeros(
        (days, batch, contests), dtype=torch.int32, device=actions.device
    )
    if days > 1:
        previous[1:] = F.one_hot(actions[:, :-1].long(), contests).permute(1, 0, 2)
    return previous
