"""Pinned, checksum-verified pretrained model acquisition into an explicit directory."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

from .io import sha256_file, write_json

MODEL_HASHES = {
    "medium": {"det": "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2", "rec": "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"},
    "small": {"det": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f", "rec": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"},
}


def ensure_models(directory: Path, size: str = "medium") -> dict[str, Path]:
    import rapidocr
    if importlib.metadata.version("rapidocr") != "3.9.2":
        raise ValueError("Raw inference dipin pada rapidocr==3.9.2.")
    directory = directory.resolve() / size
    directory.mkdir(parents=True, exist_ok=True)
    files, manifest = {}, []
    package = Path(rapidocr.__file__).parent
    for task, digest in MODEL_HASHES[size].items():
        filename = f"PP-OCRv6_{task}_{size}.onnx"
        destination = directory / filename
        url = f"https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/{task}/{filename}"
        if not destination.exists():
            temporary = destination.with_suffix(".onnx.part")
            packaged = list(package.rglob(filename))
            if packaged:
                shutil.copyfile(packaged[0], temporary)
            else:
                with urlopen(Request(url, headers={"User-Agent": "identity-document-ocr/0.1"}), timeout=60) as response, temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            if sha256_file(temporary) != digest:
                temporary.unlink()
                raise ValueError(f"Pretrained model checksum mismatch: {filename}")
            temporary.replace(destination)
        if sha256_file(destination) != digest:
            raise ValueError(f"Pretrained model checksum mismatch: {filename}")
        files[task] = destination
        manifest.append({"task": task, "filename": filename, "bytes": destination.stat().st_size, "sha256": digest, "source_url": url})
    write_json(directory / "manifest.json", {"models": manifest, "architecture": f"PP-OCRv6 {size} detector and recognizer", "runtime": "RapidOCR 3.9.2 / ONNX Runtime CPU",
               "origin": "pretrained upstream weights; no OCR fine-tuning in this portfolio", "license_source": "https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE"})
    return files
