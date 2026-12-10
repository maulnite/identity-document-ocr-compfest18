#!/usr/bin/env python3
"""Publish aggregate evidence, learned artifacts and figures from a verified run."""
from pathlib import Path
import argparse
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from identity_ocr.dataset import audit_archive
from identity_ocr.io import Evidence, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw-run", type=Path, required=True)
    args = parser.parse_args()
    research = json.loads((args.run / "run.json").read_text())
    if research["verification"] != "passed":
        raise ValueError("Only verified research runs can be published.")
    reports = ROOT / "artifacts/reports"
    reports.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.run / "run.json", reports / "reproduction.json")
    shutil.copy2(args.raw_run / "report.json", reports / "raw_image_diagnostic.json")
    for role, target in [("final", ROOT / "models"), ("holdout", ROOT / "models/validation")]:
        target.mkdir(parents=True, exist_ok=True)
        for name in ["name_ranker.joblib", "name_ranker.json"]:
            shutil.copy2(args.run / f"name_span_ranking/models/{role}" / name, target / name)
    shutil.copy2(ROOT / "models/ocr/medium/manifest.json", ROOT / "models/ocr_weights.json")
    evidence = Evidence.load(ROOT)
    final = pd.read_parquet(args.run / "final/predictions.parquet")
    labeled = final.loc[final.has_ground_truth.astype(bool)]
    sizes = labeled.groupby("identity_group").size()
    audit = audit_archive(ROOT)
    audit.update({"identity_groups": len(sizes), "repeated_groups": int((sizes > 1).sum()),
                  "repeated_captures": int(sizes[sizes > 1].sum()), "families": labeled.document_family.value_counts().to_dict()})
    write_json(reports / "dataset_audit.json", audit)
    labels = ["Latin-name\nselection", "Address\nformatting", "Name-span\nranking", "Route peer\nrefinement", "Unknown-layout\nconsensus"]
    values = [100 * row["metrics"]["Macro Field EM"] for row in research["stages"]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = ["#A9B9CA", "#89A8C6", "#598FBD", "#377FA9", "#0F9488"]
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4, f"{value:.2f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 75)
    ax.set_ylabel("Macro Field Exact Match (%)")
    ax.set_title("Research reproduction · 632 labeled images", loc="left", fontweight="bold", pad=18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.12)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.02, "Known-group downstream analysis. Final refit score is not an unseen-identity evaluation.", fontsize=9, color="#556575")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(ROOT / "docs/assets/research_progress.png", dpi=170)
    plt.close(fig)
    print("Published aggregate reports, final/holdout learned models, dataset audit, and research figure.")


if __name__ == "__main__":
    main()
