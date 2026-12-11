"""Small command-line interface with explicit inputs and outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .io import MissingPrivateData, read_table, write_json


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="identity-ocr", description="Identity-document OCR research and inference")
    commands = root.add_subparsers(dest="command", required=True)
    reproduce = commands.add_parser("reproduce", help="Rebuild the frozen-evidence research release and save trained rankers")
    reproduce.add_argument("--output", type=Path, default=Path("artifacts/runs/reproduction"))
    reproduce.add_argument("--root", type=Path, help="Repository checkout containing original_project/")
    evaluate = commands.add_parser("evaluate", help="Score prediction rows containing explicit ground-truth columns")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--output", type=Path)
    audit = commands.add_parser("audit", help="Verify the bundled original archive without running models")
    audit.add_argument("--root", type=Path)
    infer = commands.add_parser("infer", help="Extract one raw image without ground-truth labels or known peer groups")
    infer.add_argument("image", type=Path)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--model-dir", type=Path, default=Path("models/ocr"))
    infer.add_argument("--ranker", type=Path)
    infer.add_argument("--preprocess", choices=["raw", "gray", "gray_clahe", "auto"], default="raw")
    infer.add_argument("--ocr-size", choices=["small", "medium"])
    infer.add_argument("--config", type=Path, help="Validated inference JSON; CLI size overrides config size")
    benchmark = commands.add_parser("benchmark", help="Run and evaluate the raw-image baseline; separate from retained results")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--root", type=Path)
    benchmark.add_argument("--model-dir", type=Path, default=Path("models/ocr"))
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--ranker", type=Path)
    benchmark.add_argument("--ocr-size", choices=["small", "medium"], default="medium")
    models = commands.add_parser("prepare-models", help="Restore checksum-pinned pretrained OCR weights into an explicit directory")
    models.add_argument("--model-dir", type=Path, default=Path("models/ocr"))
    models.add_argument("--ocr-size", choices=["small", "medium"], default="medium")
    return root


def main() -> None:
    args = parser().parse_args()
    try:
        if args.command == "reproduce":
            from .reproduce import run
            run(args.output, root=args.root)
        elif args.command == "evaluate":
            from .metrics import aggregate, score_prediction_rows
            frame = read_table(args.predictions, ("filename", "has_ground_truth", "name_gt", "birth_date_gt", "address_gt", "name_pred", "birth_date_pred", "address_pred"))
            result = aggregate(score_prediction_rows(frame))
            if args.output:
                write_json(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command == "audit":
            from .dataset import audit_archive
            print(json.dumps(audit_archive(args.root), indent=2))
        elif args.command == "infer":
            from .inference import RawImagePipeline
            from .config import InferenceConfig
            pipeline = RawImagePipeline(args.model_dir, ranker=args.ranker, size=args.ocr_size, config=InferenceConfig.load(args.config))
            result = pipeline.predict(args.image, preprocess=args.preprocess)
            write_json(args.output, result)
            print(json.dumps({"output": str(args.output), "route": result["route"], "needs_review": result["needs_review"]}))
        elif args.command == "benchmark":
            from .benchmark import run
            run(args.output, root=args.root, model_dir=args.model_dir, limit=args.limit, ranker=args.ranker, size=args.ocr_size)
        elif args.command == "prepare-models":
            from .model_assets import ensure_models
            models = ensure_models(args.model_dir, args.ocr_size)
            print(json.dumps({"verification": "passed", "files": {key: str(path) for key, path in models.items()}}, indent=2))
    except MissingPrivateData as error:
        print(json.dumps({"status": "skipped", "reason": str(error)}, ensure_ascii=False))
        return
    except ModuleNotFoundError as error:
        print(f"identity-ocr: dependency opsional belum tersedia ({error.name}); install paket dengan extra yang sesuai: pip install -e '.[ocr,notebooks]'", file=sys.stderr)
        raise SystemExit(2) from error
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"identity-ocr: {error}", file=sys.stderr)
        raise SystemExit(2) from error
