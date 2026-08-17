from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

import numpy as np

from .config import load_config, sha256_file, write_json
from .problem import load_instance, parse_answer, raw_score

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_TOOLS_URL = "https://img.atcoder.jp/intro-heuristics/tools.zip"


def run(command: Sequence[str], *, cwd: Path | None = None) -> None:
    subprocess.run(list(command), cwd=cwd, check=True)


def build_input_generator(build_dir: Path) -> Path:
    project = ROOT / "tools"
    manifest = project / "Cargo.toml"
    if not manifest.is_file():
        raise FileNotFoundError(
            "AtCoder official tools are missing. Download "
            f"{OFFICIAL_TOOLS_URL} and extract the tools directory at the repository root."
        )
    run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--bin",
            "gen",
            "--manifest-path",
            str(manifest),
            "--target-dir",
            str(build_dir / "cargo"),
        ]
    )
    return build_dir / "cargo/release/gen"


def build_teachers(
    build_dir: Path, teacher_seeds: Sequence[int], iterations: int
) -> dict[int, Path]:
    source = ROOT / "cpp/teacher.cpp"
    binaries: dict[int, Path] = {}
    for seed in teacher_seeds:
        destination = build_dir / f"teacher_seed{seed}"
        run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-DNDEBUG",
                f"-DTEACHER_RANDOM_SEED={seed}",
                f"-DTEACHER_SEARCH_ITERATIONS={iterations}",
                str(source),
                "-o",
                str(destination),
            ]
        )
        binaries[int(seed)] = destination
    return binaries


def generate_inputs(
    generator: Path, output: Path, instance_seed_start: int, count: int
) -> None:
    input_dir = output / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = output / "instance_seeds.txt"
    seeds_path.write_text(
        "".join(f"{instance_seed_start + index}\n" for index in range(count)),
        encoding="utf-8",
    )
    run([str(generator), str(seeds_path), "--dir", str(input_dir)])


def generate_sample(
    *,
    index: int,
    instance_seed: int,
    input_path: Path,
    samples_dir: Path,
    teachers: dict[int, Path],
) -> dict[str, Any]:
    sample_path = samples_dir / f"{index:06d}.npz"
    instance = load_instance(input_path)
    actions: list[np.ndarray] = []
    scores: list[int] = []
    for teacher_seed, binary in sorted(teachers.items()):
        result = subprocess.run(
            [str(binary)],
            input=input_path.read_bytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        candidate = parse_answer(result.stdout.decode("ascii"))
        actions.append(candidate)
        scores.append(raw_score(instance.penalty, instance.satisfaction, candidate))
    temporary = sample_path.with_name(f".{sample_path.name}.tmp.npz")
    np.savez_compressed(
        temporary,
        penalty=instance.penalty,
        satisfaction=instance.satisfaction,
        actions=np.stack(actions),
        scores=np.asarray(scores, dtype=np.int64),
        instance_seed=np.asarray(instance_seed, dtype=np.int64),
        teacher_seeds=np.asarray(sorted(teachers), dtype=np.int64),
    )
    temporary.replace(sample_path)
    return {
        "sample": f"samples/{sample_path.name}",
        "sample_sha256": sha256_file(sample_path),
        "input": f"inputs/{input_path.name}",
        "input_sha256": sha256_file(input_path),
        "instance_seed": instance_seed,
        "scores": scores,
    }


def generate_training_dataset(
    config: dict[str, Any], output: Path, *, smoke: bool
) -> None:
    dataset = config["dataset"]
    count = int(dataset["count"])
    iterations = int(dataset["teacher_iterations"])
    workers = int(dataset["workers"])
    if smoke:
        count = min(count, 4)
        iterations = 20_000
        workers = min(workers, 2)
        print("SMOKE MODE: reduced count and teacher iterations; not final-quality data")
    output.mkdir(parents=True, exist_ok=True)
    samples_dir = output / "samples"
    samples_dir.mkdir(exist_ok=True)
    build_dir = output / "build"
    build_dir.mkdir(exist_ok=True)
    generator = build_input_generator(build_dir)
    teacher_seeds = [int(value) for value in dataset["teacher_seeds"]]
    teachers = build_teachers(build_dir, teacher_seeds, iterations)
    start = int(dataset["instance_seed_start"])
    generate_inputs(generator, output, start, count)

    records: list[dict[str, Any] | None] = [None] * count
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                generate_sample,
                index=index,
                instance_seed=start + index,
                input_path=output / "inputs" / f"{index:04d}.txt",
                samples_dir=samples_dir,
                teachers=teachers,
            ): index
            for index in range(count)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            records[index] = future.result()
            if completed == count or completed % max(1, count // 20) == 0:
                print(json.dumps({"completed": completed, "total": count}), flush=True)

    manifest = {
        "format_version": 1,
        "dataset_kind": "teacher_actions",
        "reference_weights_used": False,
        "smoke": smoke,
        "count": count,
        "instance_seed_start": start,
        "teacher_seeds": teacher_seeds,
        "teacher_iterations": iterations,
        "teacher_source_sha256": sha256_file(ROOT / "cpp/teacher.cpp"),
        "input_generator_sha256": sha256_file(ROOT / "tools/src/lib.rs"),
        "input_generator_cli_sha256": sha256_file(ROOT / "tools/src/bin/gen.rs"),
        "records": records,
    }
    write_json(output / "manifest.json", manifest)


def generate_selection_dataset(
    config: dict[str, Any], output: Path, *, smoke: bool
) -> None:
    selection = config["selection"]
    count = int(selection["count"])
    if smoke:
        count = min(count, 4)
        print("SMOKE MODE: reduced selection count; not the final checkpoint gate")
    start = int(selection["instance_seed_start"])
    output.mkdir(parents=True, exist_ok=True)
    build_dir = output / "build"
    build_dir.mkdir(exist_ok=True)
    generator = build_input_generator(build_dir)
    generate_inputs(generator, output, start, count)
    records = []
    for index in range(count):
        path = output / "inputs" / f"{index:04d}.txt"
        instance = load_instance(path)
        sample = output / f"{index:06d}.npz"
        np.savez_compressed(
            sample,
            penalty=instance.penalty,
            satisfaction=instance.satisfaction,
            instance_seed=np.asarray(start + index, dtype=np.int64),
        )
        records.append(
            {
                "sample": sample.name,
                "sample_sha256": sha256_file(sample),
                "instance_seed": start + index,
            }
        )
    write_json(
        output / "manifest.json",
        {
            "format_version": 1,
            "dataset_kind": "evaluation_inputs",
            "smoke": smoke,
            "count": count,
            "instance_seed_start": start,
            "records": records,
        },
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate teacher or selection data")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("train", "selection"), default="train")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.kind == "train":
        generate_training_dataset(config, args.output, smoke=args.smoke)
    else:
        generate_selection_dataset(config, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
