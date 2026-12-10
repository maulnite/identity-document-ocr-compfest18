"""Image-only extraction. No dataset labels, frozen predictions or peer groups are read."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from .io import sha256_file
from .config import InferenceConfig
from .model_assets import ensure_models
from .mrz import parse_mrz
from .name_spans import build_candidates
from .ranker import NameRanker
from .templates import parse_generic_template, template_name
from .text import normalize_date, output_text

ID_PATTERN = re.compile(r"\b(\d{6})[- ]?\d{2}[- ]?\d{4}\b")


def prepare_image(image: np.ndarray, method: str, max_side: int = 1600) -> tuple[np.ndarray, dict, str, float]:
    import cv2
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    quality = {"brightness": float(gray.mean()), "contrast": float(gray.std()), "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "glare_ratio": float((gray >= 245).mean())}
    selected = method
    if method == "auto":
        selected = "gray_clahe" if quality["brightness"] < 65 or quality["contrast"] < 30 else "raw"
    if selected == "gray_clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if selected != "raw" else resized
    return processed, quality, selected, scale


def extract_fields(items: list[dict], ranker: NameRanker | None = None) -> dict:
    mrz = parse_mrz(items)
    if mrz:
        return {**mrz, "route": "MRZ_DOCUMENT", "name_method": "MRZ name block", "review_reasons": ["DOB checksum verified; document authenticity is not assessed"]}
    joined = "\n".join(item.get("text", "").upper() for item in items)
    identity = ID_PATTERN.search(joined)
    if identity and re.search(r"MYKAD|KAD\s+PENGENALAN", joined):
        row = pd.DataFrame([{"filename": "input", "document_family": "MYKAD", "selected_preprocessing_method": "raw", "has_ground_truth": False}])
        table = pd.DataFrame([{"filename": "input", "ocr_items": items}]).set_index("filename")
        candidates = build_candidates(row, {"raw": table})
        name, method, reasons = "", "no trained ranker supplied", []
        if ranker is not None and len(candidates):
            decisions = ranker.predict(candidates)
            name, method = str(decisions.iloc[0].candidate_text), "trained geometry/confidence name-span ranker"
        else:
            reasons.append("Name ranker unavailable or no valid name spans")
        # Address parsing is intentionally conservative: stop at card metadata, retain lines below the name.
        name_tokens = set(name.upper().split())
        name_positions = [i for i, item in enumerate(items) if name_tokens and set(item["text"].upper().split()).intersection(name_tokens)]
        address_lines = []
        if name_positions:
            for item in items[max(name_positions) + 1:]:
                value = output_text(item["text"])
                if re.search(r"WARGANEGARA|LELAKI|PEREMPUAN|ISLAM|MALAYSIA|MYKAD", value, re.I):
                    continue
                if ID_PATTERN.search(value) or len(value) < 3:
                    continue
                address_lines.append(value)
        address = ", ".join(address_lines) if any(re.search(r"\b\d{5}\b", value) for value in address_lines) else ""
        return {"name": name, "birth_date": normalize_date(identity.group(1)), "address": address, "route": "MYKAD", "name_method": method,
                "evidence_ids": name_positions, "review_reasons": reasons + ["Address reconstruction is a new conservative baseline"]}
    parsed = parse_generic_template(items)
    route = template_name(items, "GENERIC_ID")
    name, birth = output_text(parsed.get("name", "")), output_text(parsed.get("birth_date", ""))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", birth):
        birth = ""
    reasons = ["Unknown document layout"] if route == "OTHER_GENERIC" else ["Template parsing requires field review"]
    return {"name": name, "birth_date": birth, "address": "", "route": "UNKNOWN_ROUTE" if route == "OTHER_GENERIC" else route,
            "name_method": "layout-specific parser", "evidence_ids": parsed.get("name_ids", []) + parsed.get("dob_ids", []), "review_reasons": reasons}


class RawImagePipeline:
    def __init__(self, model_dir: Path, *, ranker: Path | None = None, size: str | None = None, config: InferenceConfig | None = None):
        import cv2
        from rapidocr import RapidOCR, OCRVersion, ModelType
        self.config = replace(config or InferenceConfig(), **({"size": size} if size else {}))
        cv2.setNumThreads(self.config.cpu_threads)
        self.paths = ensure_models(model_dir, self.config.size)
        self.size = self.config.size
        model_type = ModelType.MEDIUM if self.size == "medium" else ModelType.SMALL
        self.engine = RapidOCR(params={
            "Global.use_cls": False, "Global.log_level": "error", "Global.max_side_len": self.config.max_image_side,
            "EngineConfig.onnxruntime.use_cuda": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": self.config.cpu_threads, "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": model_type, "Det.model_path": str(self.paths["det"]),
            "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": model_type, "Rec.model_path": str(self.paths["rec"]),
            "Det.limit_side_len": self.config.detector_max_side, "Det.limit_type": "max", "Rec.rec_batch_num": self.config.recognition_batch_size,
        })
        self.ranker = NameRanker.load(ranker) if ranker else None
        self.ranker_path = ranker

    def predict(self, path: Path, *, preprocess: str = "raw") -> dict:
        import cv2
        if not path.is_file():
            raise FileNotFoundError(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image: {path}")
        started = time.perf_counter()
        processed, quality, selected, scale = prepare_image(image, preprocess, max_side=self.config.max_image_side)
        result = self.engine(processed)
        items = []
        if getattr(result, "boxes", None) is not None:
            for box, text, score in zip(result.boxes, result.txts if result.txts is not None else [], result.scores if result.scores is not None else []):
                items.append({"text": str(text), "confidence": float(score), "bbox": (np.asarray(box, dtype=float) / scale).tolist()})
        fields = extract_fields(items, self.ranker)
        missing = [field for field in ["name", "birth_date"] if not fields[field]]
        reasons = fields.pop("review_reasons")
        if missing:
            reasons.append("Missing required fields: " + ", ".join(missing))
        # A high OCR confidence is not calibrated field confidence; do not auto-approve identity data.
        return {"filename": path.name, "input_sha256": sha256_file(path), **fields, "preprocessing": selected,
                "quality": quality, "ocr_items": items, "ocr_text": "\n".join(item["text"] for item in items),
                "needs_review": True, "review_reasons": reasons, "latency_ms": (time.perf_counter() - started) * 1000,
                "model": f"PP-OCRv6 {self.size} detector + PP-OCRv6 {self.size} recognizer", "runtime": "ONNX Runtime CPU",
                "configuration": asdict(self.config),
                "scope": "Image-only baseline; no known-group peer consensus or frozen predictions; not the retained hybrid OCR benchmark."}
