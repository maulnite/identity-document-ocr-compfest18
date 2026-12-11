"""Reproduce the retained research sequence with explicit inputs and model exports."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import shutil
import time

import pandas as pd
from rapidfuzz.fuzz import ratio

from . import __version__
from . import consensus
from .io import Evidence, natural_key, sha256_file, write_json, write_frame
from .metrics import aggregate, field_summary, score_prediction_rows, verify_reference
from .name_spans import build_candidates
from .ranker import NameRanker, identity_split
from .text import output_text


def address_summary(frame: pd.DataFrame, filenames: set[str]) -> dict:
    subset = frame.loc[frame.filename.isin(filenames) & frame.has_ground_truth.astype(bool)
                       & frame.address_gt.map(lambda value: bool(output_text(value)))]
    if subset.empty:
        return {"images": 0, "exact_match": None, "mean_similarity": None}
    return {"images": len(subset), "exact_match": float(subset.address_pred.eq(subset.address_gt).mean()),
            "mean_similarity": sum(ratio(str(p), str(g)) for p, g in zip(subset.address_pred, subset.address_gt)) / len(subset) / 100}


def replace_names(frame: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    result = frame.copy()
    selected = result.filename.isin(values.index)
    result.loc[selected, "name_pred"] = result.loc[selected, "filename"].map(values).fillna("")
    return score_prediction_rows(result)


def repair_address(value: str) -> str:
    import re
    return re.sub(r"^([A-Z]+)[. ]*([0-9])", r"\1 \2", output_text(value).upper())


def ukraine_names(base: pd.DataFrame, proposals: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    candidates = consensus.consensus_candidates(base, proposals)
    calibration = consensus.calibration_files(candidates)
    gates = consensus.derive_gates(base, candidates, calibration)
    trial = consensus.apply_gates(base, candidates, gates)
    held_out = set(base.loc[base.document_family.eq("GENERIC_ID") & ~base.filename.isin(calibration), "filename"])
    before, after = consensus.family_summary(base, held_out), consensus.family_summary(trial, held_out)
    non_regression = all(after[f]["exact_match"] >= before[f]["exact_match"] and after[f]["mean_similarity"] >= before[f]["mean_similarity"]
                         for f in ("name", "dob") if before[f]["images"])
    accepted = bool(gates.get("UKRAINE_PASSPORT:name", {}).get("safe", False) and non_regression)
    return trial if accepted else base.copy(), {"accepted": accepted, "calibration_documents": len(calibration),
            "validation_documents": len(held_out), "gates": gates, "baseline": before, "candidate": after}, candidates


def address_formatting(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    labeled = base.loc[base.document_family.eq("MYKAD") & base.has_ground_truth.astype(bool)
                       & base.address_gt.map(lambda value: bool(output_text(value)))].copy()
    calibration, holdout = identity_split(labeled, seed=31)
    trial = base.copy()
    mask = trial.document_family.eq("MYKAD")
    trial.loc[mask, "address_pred"] = trial.loc[mask, "address_pred"].map(repair_address)
    trial = score_prediction_rows(trial)
    before, after = address_summary(base, calibration), address_summary(trial, calibration)
    vb, va = address_summary(base, holdout), address_summary(trial, holdout)
    accepted = bool(before["images"] >= 20 and after["exact_match"] > before["exact_match"]
                    and after["mean_similarity"] >= before["mean_similarity"]
                    and va["exact_match"] > vb["exact_match"] and va["mean_similarity"] >= vb["mean_similarity"])
    return trial if accepted else base.copy(), {"accepted": accepted, "split": "identity-disjoint", "seed": 31,
            "calibration_documents": len(calibration), "validation_documents": len(holdout),
            "calibration_baseline": before, "calibration_candidate": after, "validation_baseline": vb, "validation_candidate": va}


def name_ranking(base: pd.DataFrame, tables: dict, directory: Path) -> tuple[pd.DataFrame, dict]:
    labeled = base.loc[base.document_family.eq("MYKAD") & base.has_ground_truth.astype(bool)].copy()
    train_files, holdout = identity_split(labeled, seed=61)
    candidates = build_candidates(base, tables)
    holdout_model = NameRanker.fit(candidates, train_files)
    holdout_decisions = holdout_model.predict(candidates.loc[candidates.filename.isin(holdout)])
    trial = replace_names(base, holdout_decisions.set_index("filename").candidate_text)
    before, after = field_summary(base, holdout, "name", surface=True), field_summary(trial, holdout, "name", surface=True)
    accepted = bool(before["images"] >= 20 and after["exact_match"] > before["exact_match"] and after["mean_similarity"] >= before["mean_similarity"] + 0.04)
    validation = {"accepted": accepted, "split": "identity-disjoint", "seed": 61, "train_documents": len(train_files),
                  "validation_documents": len(holdout), "candidate_spans": len(candidates), "baseline": before, "candidate": after}
    # Keep the validation model separate from the refit model used by the retained release.
    holdout_model.save(directory / "models/holdout", training_documents=len(train_files), candidate_spans=len(candidates), validation=validation, role="holdout_validation")
    model = NameRanker.fit(candidates, set(labeled.filename))
    model_path = model.save(directory / "models/final", training_documents=len(labeled), candidate_spans=len(candidates), validation=validation)
    restored = NameRanker.load(model_path)
    decisions = model.predict(candidates)
    pd.testing.assert_frame_equal(decisions, restored.predict(candidates), check_exact=False, atol=1e-12, rtol=1e-12)
    validation["saved_model_reload_verified"] = True
    candidates.to_csv(directory / "name_span_candidates.csv", index=False)
    holdout_decisions.to_csv(directory / "holdout_name_decisions.csv", index=False)
    decisions.to_csv(directory / "name_decisions.csv", index=False)
    trial = replace_names(base, decisions.set_index("filename").candidate_text)
    return trial if accepted else base.copy(), validation


def route_medoid_names(base: pd.DataFrame, proposals: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    candidates = consensus.route_peer_candidates(base, proposals)
    gates, accepted_values = {}, []
    for route in consensus.ROUTES:
        routed = candidates.loc[candidates.route.eq(route) & candidates.name_medoid.map(lambda value: bool(output_text(value)))]
        files = sorted(set(routed.filename))
        calibration, holdout = set(files[::3]), set(files) - set(files[::3])
        values = routed.set_index("filename").name_medoid
        trial = replace_names(base, values)
        b, a = field_summary(base, calibration, "name", surface=True), field_summary(trial, calibration, "name", surface=True)
        vb, va = field_summary(base, holdout, "name", surface=True), field_summary(trial, holdout, "name", surface=True)
        safe = bool(b["images"] >= 3 and a["exact_match"] >= b["exact_match"] and a["mean_similarity"] >= b["mean_similarity"] + 0.04
                    and va["exact_match"] >= vb["exact_match"] and va["mean_similarity"] >= vb["mean_similarity"])
        gates[route] = {"accepted": safe, "calibration_baseline": b, "calibration_candidate": a, "validation_baseline": vb, "validation_candidate": va}
        if safe:
            accepted_values.append(values)
    if accepted_values:
        values = pd.concat(accepted_values).loc[lambda series: ~series.index.duplicated(keep="last")]
        result = replace_names(base, values)
    else:
        result = base.copy()
    return result, {"accepted": bool(accepted_values), "split": "document-level; known peers available", "routes": gates}, candidates


def unknown_consensus(base: pd.DataFrame, proposals: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    routed = base.merge(proposals[["filename", "route"]], on="filename", how="left").fillna({"route": ""})
    unknown = routed.loc[routed.document_family.eq("GENERIC_ID") & routed.route.eq("")]
    candidates = consensus.unknown_peer_candidates(unknown)
    labeled = unknown.loc[unknown.has_ground_truth.astype(bool)]
    calibration = set(sorted(labeled.filename, key=natural_key)[::3])
    holdout = set(labeled.filename) - calibration
    gates = {}
    for field in ["name", "dob"]:
        trial = consensus.apply_unknown_consensus(base, candidates, use_name=field == "name", use_dob=field == "dob")
        b, a = field_summary(base, calibration, field), field_summary(trial, calibration, field)
        vb, va = field_summary(base, holdout, field), field_summary(trial, holdout, field)
        gates[field] = {"accepted": consensus.accepted(b, a, vb, va), "calibration_baseline": b, "calibration_candidate": a,
                        "validation_baseline": vb, "validation_candidate": va}
    accepted = all(gate["accepted"] for gate in gates.values())
    result = consensus.apply_unknown_consensus(base, candidates, use_name=True, use_dob=True) if accepted else base.copy()
    return result, {"accepted": accepted, "split": "document-level; known label-derived peer groups", "labeled_unknown": len(labeled),
                   "all_unknown": len(unknown), "calibration_documents": len(calibration), "validation_documents": len(holdout), "gates": gates}, candidates


def run(output: Path, *, root: Path | None = None) -> dict:
    started = time.monotonic()
    evidence = Evidence.load(root)
    evidence.require_available()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = evidence.manifest()
    baseline = evidence.read("baseline", ("filename", "name_pred", "birth_date_pred", "address_pred", "has_ground_truth"))
    baseline = baseline.sort_values("filename", key=lambda values: values.map(natural_key)).reset_index(drop=True)
    if len(baseline) != 732 or int(baseline.has_ground_truth.sum()) != 632:
        raise ValueError("Unexpected frozen benchmark cohort.")
    proposals = evidence.read("field_proposals").fillna("")
    tables = {method: evidence.read(f"ocr_{method}").set_index("filename") for method in ["raw", "gray", "gray_clahe"]}
    sequence = []

    def record(name: str, frame: pd.DataFrame, validation: dict, candidates: pd.DataFrame | None = None) -> None:
        directory = output / name
        write_frame(directory, frame)
        write_json(directory / "validation.json", validation)
        metrics = aggregate(frame)
        write_json(directory / "metrics.json", metrics)
        if candidates is not None:
            candidates.to_csv(directory / "candidates.csv", index=False)
        sequence.append({"stage": name, "metrics": metrics, "accepted": validation.get("accepted")})
        print(f"{name}: macro_field_em={metrics['Macro Field EM']:.6f}", flush=True)

    frame, validation, candidates = ukraine_names(baseline, proposals)
    record("latin_name_selection", frame, validation, candidates)
    frame, validation = address_formatting(frame)
    record("address_formatting", frame, validation)
    rank_directory = output / "name_span_ranking"
    rank_directory.mkdir()
    frame, validation = name_ranking(frame, tables, rank_directory)
    record("name_span_ranking", frame, validation)
    frame, validation, candidates = route_medoid_names(frame, proposals)
    record("route_peer_refinement", frame, validation, candidates)
    checks = [verify_reference(frame, evidence.read("reference_peer"), "retained route-peer release")]
    frame, validation, candidates = unknown_consensus(frame, proposals)
    record("unknown_layout_consensus", frame, validation, candidates)
    checks.append(verify_reference(frame, evidence.read("reference_final"), "retained final research release"))
    expected_metrics = json.loads(evidence.paths["reference_final_metrics"].read_text())
    metrics = aggregate(frame)
    for key in ["Name EM", "DOB EM", "Address EM", "Macro Field EM", "Full Record Accuracy", "CER", "Normalized Edit Similarity"]:
        if abs(metrics[key] - expected_metrics[key]) > 1e-10:
            raise AssertionError(f"Final metric differs from reference: {key}")
    write_frame(output / "final", frame)
    shutil.copy2(evidence.paths["official_test"], output / "retained_competition_predictions.csv")
    source = Path(__file__).parent
    code_digest = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in sorted(source.glob("*.py")))).hexdigest()
    report = {"verification": "passed", "run_type": "frozen-evidence reproduction", "package_version": __version__,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "source_sha256": code_digest,
              "input_artifacts": manifest, "stages": sequence, "final_metrics": metrics, "reference_checks": checks,
              "official_test_sha256": sha256_file(output / "retained_competition_predictions.csv"),
              "duration_seconds": round(time.monotonic() - started, 3),
              "scope": "Known label-derived peer groups; final refit benchmark is not unseen-identity performance. No raw OCR is run here."}
    write_json(output / "run.json", report)
    print(json.dumps({"verification": "passed", "labeled_records": 632, "macro_field_em": metrics["Macro Field EM"]}), flush=True)
    return report
