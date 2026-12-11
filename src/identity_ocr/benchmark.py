"""Optional raw-image diagnostic, explicitly separate from frozen-evidence reproduction."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .dataset import load_ground_truth
from .inference import RawImagePipeline
from .io import MissingPrivateData, natural_key, project_root, sha256_file, write_frame, write_json
from .metrics import aggregate, score_prediction_rows


def run(output: Path, *, root: Path | None = None, model_dir: Path, limit: int | None = None, ranker: Path | None = None, size: str = "medium") -> dict:
    root = (root or project_root()).resolve()
    if limit is not None and limit < 1:
        raise ValueError("--limit harus positif.")
    truth_path = root / "original_project/dataset/ground_truth.csv"
    truth = load_ground_truth(truth_path).sort_values("filename", key=lambda values: values.map(natural_key)).reset_index(drop=True)
    if limit is not None and limit < len(truth):
        # Fixed, evenly spaced filenames; no outcome-based case selection.
        truth = truth.iloc[np.linspace(0, len(truth) - 1, limit, dtype=int)].copy()
    if any(not (root / "original_project/dataset/images" / filename).is_file() for filename in truth.filename):
        raise MissingPrivateData("Raw benchmark memerlukan gambar lokal untuk semua baris yang dipilih.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pipeline = RawImagePipeline(model_dir, ranker=ranker, size=size)
    started = time.perf_counter()
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "run_type": "raw-image development diagnostic",
                "sampling": "evenly spaced labeled filenames" if limit else "all labeled images",
                "selected_filenames": truth.filename.tolist(), "ground_truth_sha256": sha256_file(truth_path),
                "model_sha256": {key: sha256_file(path) for key, path in pipeline.paths.items()},
                "ranker_sha256": sha256_file(ranker) if ranker else None,
                "preprocessing": "raw; max side 1600; detector max side 960", "cpu_threads": 2,
                "scope": "New end-to-end PP-OCRv6 baseline. No frozen OCR/prediction lookup. Optional name ranker is the final research refit, so this cohort is not an unseen-identity test."}
    write_json(output / "manifest.json", manifest)
    records = []
    with (output / "evidence.jsonl").open("w", encoding="utf-8") as handle:
        for index, row in enumerate(truth.itertuples(index=False), 1):
            result = pipeline.predict(root / "original_project/dataset/images" / row.filename, preprocess="raw")
            # Ground truth is joined only after the image-only prediction completes.
            records.append({"filename": row.filename, "has_ground_truth": True,
                            "name_gt": row.name, "birth_date_gt": row.birth_date, "address_gt": row.address,
                            "name_pred": result["name"], "birth_date_pred": result["birth_date"], "address_pred": result["address"],
                            "route": result["route"], "latency_ms": result["latency_ms"], "needs_review": result["needs_review"]})
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"image {index}/{len(truth)}: {row.filename}; route={result['route']}; latency_ms={result['latency_ms']:.0f}", flush=True)
    predictions = score_prediction_rows(pd.DataFrame(records))
    write_frame(output, predictions)
    metrics = aggregate(predictions)
    report = {"verification": "completed", **manifest, "metrics": metrics, "records": len(predictions),
              "routes": predictions.route.value_counts().to_dict(), "duration_seconds": round(time.perf_counter() - started, 3),
              "latency_p50_ms": float(predictions.latency_ms.median()), "latency_p95_ms": float(predictions.latency_ms.quantile(0.95))}
    write_json(output / "report.json", report)
    print(json.dumps({"completed": True, "records": len(predictions), "macro_field_em": metrics["Macro Field EM"]}), flush=True)
    return report
