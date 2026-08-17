from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence
import zipfile

import torch

from .checkpoint import load_model
from .config import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[2]
FINAL_SOURCE_SHA256 = "48d48bdb1aa9334e0fba1658222aa518c0ce80f5d1245ffab14d669bc305cf38"
EXPERIMENT_CHECKPOINT_SHA256 = "0eda60c4906f37725952ee2a682ddfe433c263f52348108cc5c6326c10500c19"
PUBLIC_CHECKPOINT_SHA256 = "812a72817032dbf8ad98222528677a4e6439ec756a916618860102af51906a16"
CANONICAL_SERIALIZATION_IDS = {
    "encoder": b"1407313081699947579300830812170378368709",
    "decoder": b"0030014268874890091905620335498150918839",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def base94_encode(value: bytes) -> str:
    output: list[str] = []
    accumulator = 0
    bits = 0
    for byte in value:
        accumulator |= int(byte) << bits
        bits += 8
        if bits > 13:
            packed = accumulator & 8191
            if packed > 643:
                accumulator >>= 13
                bits -= 13
            else:
                packed = accumulator & 16383
                accumulator >>= 14
                bits -= 14
            output.append(chr((packed % 94) + 33))
            output.append(chr((packed // 94) + 33))
    if bits:
        output.append(chr((accumulator % 94) + 33))
        if bits > 7 or accumulator > 93:
            output.append(chr((accumulator // 94) + 33))
    return "".join(output)


def base94_decode(value: str) -> bytes:
    output = bytearray()
    first = -1
    accumulator = 0
    bits = 0
    for character in value:
        code = ord(character)
        if code < 33 or code > 126:
            continue
        digit = code - 33
        if first < 0:
            first = digit
            continue
        packed = first + digit * 94
        accumulator |= packed << bits
        bits += 13 if (packed & 8191) > 643 else 14
        while bits >= 8:
            output.append(accumulator & 255)
            accumulator >>= 8
            bits -= 8
        first = -1
    if first >= 0:
        output.append((accumulator | (first << bits)) & 255)
    return bytes(output)


def compact_aoti_package(
    package: bytes, *, serialization_id: bytes
) -> tuple[bytes, dict[str, Any]]:
    source = io.BytesIO(package)
    destination = io.BytesIO()
    replaced: list[str] = []
    with zipfile.ZipFile(source, "r") as archive, zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_STORED
    ) as compact:
        if not any(name.endswith(".so") for name in archive.namelist()):
            raise RuntimeError("AOTI package has no shared object")
        for info in archive.infolist():
            payload = archive.read(info.filename)
            if info.filename.endswith(".cpp"):
                payload = b"// stripped\n"
                replaced.append(info.filename)
            elif info.filename.endswith("/.data/serialization_id"):
                if len(payload) != len(serialization_id):
                    raise RuntimeError("unexpected AOTI serialization ID length")
                payload = serialization_id
            compact.writestr(info, payload)
    if not replaced:
        raise RuntimeError("AOTI package has no generated C++ members")
    result = destination.getvalue()
    return result, {
        "original_size": len(package),
        "compact_size": len(result),
        "original_sha256": sha256_bytes(package),
        "compact_sha256": sha256_bytes(result),
        "stripped_members": replaced,
    }


def export_aoti(checkpoint: Path, output: Path, max_beam: int) -> tuple[Path, Path]:
    if not str(torch.__version__).startswith("2.8.0"):
        raise RuntimeError("deterministic final export requires PyTorch 2.8.0")
    model = load_model(checkpoint).eval()
    with torch.no_grad():
        for value in model.state_dict().values():
            if value.is_floating_point():
                value.copy_(value.to(torch.bfloat16).to(value.dtype))
    arch = model.architecture
    penalty = torch.zeros((1, arch.contests), dtype=torch.int32)
    satisfaction = torch.zeros((1, arch.contests, arch.days), dtype=torch.int32)
    day = torch.arange(arch.days, dtype=torch.int32)[None]
    encoder_program = torch.export.export(
        model.encoder, (penalty, satisfaction, day), strict=True
    )
    example_beam = 4
    features = torch.zeros((1, example_beam, arch.contests, arch.state_size))
    previous = torch.zeros((1, example_beam, arch.contests), dtype=torch.int32)
    hidden = torch.zeros((1, example_beam * arch.contests, arch.state_size))
    beam = torch.export.Dim("beam", min=1, max=max_beam)
    decoder_program = torch.export.export(
        model.decoder,
        (features, previous, hidden),
        dynamic_shapes=(
            {1: beam},
            {1: beam},
            {1: arch.contests * beam},
        ),
        strict=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    torch.export.save(encoder_program, output / "encoder_exported.pt2")
    torch.export.save(decoder_program, output / "decoder_exported.pt2")
    compile_and_package = getattr(torch._inductor, "aoti_compile_and_package", None)
    if compile_and_package is None:
        raise RuntimeError("PyTorch does not provide AOTI package compilation")
    encoder_path = output / "f.pt2"
    decoder_path = output / "g.pt2"
    compile_and_package(encoder_program, package_path=str(encoder_path))
    compile_and_package(decoder_program, package_path=str(decoder_path))
    return encoder_path, decoder_path


def render_submission(
    template: Path, encoder_package: Path, decoder_package: Path
) -> tuple[str, dict[str, Any]]:
    encoder, encoder_meta = compact_aoti_package(
        encoder_package.read_bytes(),
        serialization_id=CANONICAL_SERIALIZATION_IDS["encoder"],
    )
    decoder, decoder_meta = compact_aoti_package(
        decoder_package.read_bytes(),
        serialization_id=CANONICAL_SERIALIZATION_IDS["decoder"],
    )
    combined = encoder + decoder
    compressed = lzma.compress(
        combined,
        format=lzma.FORMAT_XZ,
        filters=[
            {"id": lzma.FILTER_X86},
            {"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME},
        ],
    )
    encoded = base94_encode(compressed)
    if base94_decode(encoded) != compressed or lzma.decompress(compressed) != combined:
        raise RuntimeError("embedded model round trip failed")
    source = template.read_text(encoding="utf-8")
    replacements = {
        "{{ENCODER_PACKAGE_SIZE}}": str(len(encoder)),
        "{{DECODER_PACKAGE_SIZE}}": str(len(decoder)),
        "{{COMPRESSED_DATA_SIZE}}": str(len(compressed)),
        "{{EMBEDDED_MODEL_DATA}}": encoded,
    }
    for placeholder, value in replacements.items():
        if source.count(placeholder) != 1:
            raise RuntimeError(f"template placeholder mismatch: {placeholder}")
        source = source.replace(placeholder, value)
    if re.search(r"\{\{[A-Z_]+\}\}", source):
        raise RuntimeError("unexpanded template placeholder")
    metadata = {
        "encoder": encoder_meta,
        "decoder": decoder_meta,
        "combined_size": len(combined),
        "combined_sha256": sha256_bytes(combined),
        "compressed_size": len(compressed),
        "compressed_sha256": sha256_bytes(compressed),
        "encoded_size": len(encoded),
        "source_sha256": sha256_bytes(source.encode()),
        "beam_width": 104,
        "postprocessing": False,
    }
    return source, metadata


def compile_submission(source: Path, executable: Path) -> None:
    torch_root = Path(torch.__file__).resolve().parent
    include = torch_root / "include"
    library = torch_root / "lib"
    command = [
        "g++",
        "-std=gnu++23",
        "-O2",
        "-mavx2",
        "-mbmi",
        "-mbmi2",
        "-mlzcnt",
        "-mpopcnt",
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        f"-I{include}",
        f"-I{include / 'torch/csrc/api/include'}",
        f"-L{library}",
        f"-Wl,-rpath,{library}",
        str(source),
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-o",
        str(executable),
    ]
    subprocess.run(command, check=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the final one-file C++ submission")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=ROOT / "templates/submission.cpp.in")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--aoti-dir", type=Path)
    parser.add_argument("--skip-compile", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoint_hash = sha256_file(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_hash != args.expected_checkpoint_sha256:
        raise RuntimeError("checkpoint SHA-256 mismatch")
    model = load_model(args.checkpoint)
    if sum(parameter.numel() for parameter in model.parameters()) != 165_248:
        raise RuntimeError("checkpoint architecture mismatch")
    if args.aoti_dir:
        encoder_path = args.aoti_dir / "f.pt2"
        decoder_path = args.aoti_dir / "g.pt2"
    else:
        encoder_path, decoder_path = export_aoti(args.checkpoint, args.work_dir, 512)
    source, metadata = render_submission(args.template, encoder_path, decoder_path)
    source_hash = metadata["source_sha256"]
    if checkpoint_hash in {EXPERIMENT_CHECKPOINT_SHA256, PUBLIC_CHECKPOINT_SHA256}:
        if source_hash != FINAL_SOURCE_SHA256:
            raise RuntimeError("final checkpoint did not reproduce the canonical source")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")
    metadata.update(
        {
            "checkpoint_sha256": checkpoint_hash,
            "canonical_source_match": source_hash == FINAL_SOURCE_SHA256,
            "torch_version": str(torch.__version__),
            "template_sha256": sha256_file(args.template),
        }
    )
    write_json(args.work_dir / "export_metadata.json", metadata)
    if not args.skip_compile:
        compile_submission(args.output, args.work_dir / "submission")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
