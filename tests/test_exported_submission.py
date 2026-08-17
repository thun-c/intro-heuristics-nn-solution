import hashlib
import lzma
from pathlib import Path
import re

import torch

from neural_schedule.checkpoint import load_model
from neural_schedule.export_submission import base94_decode, base94_encode


ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASH = "48d48bdb1aa9334e0fba1658222aa518c0ce80f5d1245ffab14d669bc305cf38"
CHECKPOINT_HASH = "812a72817032dbf8ad98222528677a4e6439ec756a916618860102af51906a16"


def test_base94_round_trip() -> None:
    value = bytes(range(256)) * 3
    assert base94_decode(base94_encode(value)) == value


def test_bundled_submission_contract() -> None:
    path = ROOT / "submissions/final_beam104.cpp"
    source = path.read_text(encoding="utf-8")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_HASH
    assert "constexpr int BEAM_WIDTH = 104;" in source
    assert "postprocess" not in source.lower()
    assert "simulatedAnnealing" not in source
    sizes = re.search(
        r"ENCODER_PACKAGE_SIZE = (\d+).*?DECODER_PACKAGE_SIZE = (\d+)",
        source,
        re.DOTALL,
    )
    assert sizes is not None
    payload = source.split('R"AOTIDATA(', 1)[1].split(')AOTIDATA";', 1)[0]
    assert "\n" not in payload
    combined = lzma.decompress(base94_decode(payload))
    encoder_size, decoder_size = map(int, sizes.groups())
    assert len(combined) == encoder_size + decoder_size == 1_686_872
    assert hashlib.sha256(combined).hexdigest() == (
        "fef8867765dfd796738c341416898c1f7da5a47bea5033f6054da769cc60b474"
    )


def test_template_is_the_readable_part_of_submission() -> None:
    template = (ROOT / "templates/submission.cpp.in").read_text(encoding="utf-8")
    assert template.count("{{ENCODER_PACKAGE_SIZE}}") == 1
    assert template.count("{{DECODER_PACKAGE_SIZE}}") == 1
    assert template.count("{{COMPRESSED_DATA_SIZE}}") == 1
    assert template.count("{{EMBEDDED_MODEL_DATA}}") == 1
    assert "constexpr int BEAM_WIDTH = 104;" in template


def test_public_checkpoint_is_sanitized_and_complete() -> None:
    path = ROOT / "checkpoints/final_seed0.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECKPOINT_HASH
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 101
    assert checkpoint["global_step"] == 1_654_784
    assert sum(value.numel() for value in load_model(path).parameters()) == 165_248
    config = repr(checkpoint["config"])
    assert "/home/" not in config
    assert "\\Users\\" not in config
