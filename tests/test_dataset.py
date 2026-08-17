import json
from pathlib import Path

import numpy as np

from neural_schedule.config import sha256_file
from neural_schedule.dataset import EvaluationDataset, TeacherDataset


def test_teacher_and_evaluation_dataset(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    teacher = samples / "000000.npz"
    np.savez_compressed(
        teacher,
        penalty=np.arange(26, dtype=np.int16),
        satisfaction=np.zeros((365, 26), dtype=np.int16),
        actions=np.zeros((2, 365), dtype=np.uint8),
        scores=np.asarray([1, 2], dtype=np.int64),
        instance_seed=np.asarray(1_000_000, dtype=np.int64),
        teacher_seeds=np.asarray([0, 1], dtype=np.int64),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "count": 1,
                "records": [
                    {
                        "sample": "samples/000000.npz",
                        "sample_sha256": sha256_file(teacher),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    item = TeacherDataset(tmp_path, verify_hashes=True)[0]
    assert tuple(item["actions"].shape) == (2, 365)
    assert item["best_index"].item() == 1

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    sample = evaluation / "000000.npz"
    np.savez_compressed(
        sample,
        penalty=np.arange(26, dtype=np.int16),
        satisfaction=np.zeros((365, 26), dtype=np.int16),
        instance_seed=np.asarray(10_700_000, dtype=np.int64),
    )
    (evaluation / "manifest.json").write_text(
        json.dumps(
            {
                "count": 1,
                "records": [
                    {"sample": sample.name, "sample_sha256": sha256_file(sample)}
                ],
            }
        ),
        encoding="utf-8",
    )
    assert EvaluationDataset(evaluation, verify_hashes=True)[0][
        "instance_seed"
    ].item() == 10_700_000
