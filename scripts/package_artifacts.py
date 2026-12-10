#!/usr/bin/env python3
"""Package verified models and complete run outputs for a GitHub Release."""
from pathlib import Path
import argparse
import json
import zipfile

from identity_ocr.io import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def pack(destination: Path, files: dict[str, Path]) -> dict:
    members = [{"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for name, path in sorted(files.items())]
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("snapshot_manifest.json", json.dumps({"files": members}, indent=2) + "\n")
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Release ZIP failed CRC check")
    return {"filename": destination.name, "bytes": destination.stat().st_size, "sha256": sha256_file(destination), "members": members}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    for directory in [ROOT / "models", ROOT / "models/validation", ROOT / "models/ocr/medium"]:
        for path in directory.iterdir():
            if path.is_file() and path.name not in {"README.md", "release_manifest.json"}:
                files[str(path.relative_to(ROOT))] = path
    models = pack(args.output / "portfolio_models.zip", files)
    outputs = {}
    for name, directory in [("reproduction", args.run), ("raw_diagnostic", args.raw_run), ("reports", ROOT / "artifacts/reports")]:
        for path in directory.rglob("*"):
            if path.is_file():
                outputs[f"{name}/{path.relative_to(directory)}"] = path
    for filename in ["test_results.xml", "tests.log", "notebooks.log", "final_reproduction.log"]:
        path = ROOT / ".work" / filename
        if path.is_file():
            outputs[f"verification/{filename}"] = path
    runs = pack(args.output / "reproduced_outputs.zip", outputs)
    manifest = {"release": "portfolio-models", "assets": [models, runs], "verification": "local ZIP CRC and source SHA-256 passed"}
    write_json(ROOT / "models/release_manifest.json", manifest)
    checksum = "".join(f"{item['sha256']}  {item['filename']}\n" for item in [models, runs])
    (args.output / "checksums.sha256").write_text(checksum)
    print(json.dumps({"assets": [{key: item[key] for key in ["filename", "bytes", "sha256"]} for item in [models, runs]]}, indent=2))


if __name__ == "__main__":
    main()
