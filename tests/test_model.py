import torch

from neural_schedule.model import ReproModel, previous_action_sequence


def test_model_contract() -> None:
    model = ReproModel().eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == 165_248
    penalty = torch.zeros((1, 26), dtype=torch.int32)
    satisfaction = torch.zeros((1, 365, 26), dtype=torch.int32)
    with torch.inference_mode():
        encoded = model.encode_instance(penalty, satisfaction)
    assert tuple(encoded.shape) == (365, 1, 26, 32)


def test_previous_action_sequence() -> None:
    actions = torch.tensor([[3, 5, 7]])
    previous = previous_action_sequence(actions)
    assert tuple(previous.shape) == (3, 1, 26)
    assert previous[0].sum() == 0
    assert previous[1, 0, 3] == 1
    assert previous[2, 0, 5] == 1
