import json
from pathlib import Path
import subprocess
import sys

import pytest

from identity_ocr.io import Evidence, MissingPrivateData, project_root
from identity_ocr.reproduce import run


def public_only_root(tmp_path):
    target = tmp_path / "checkout"
    config = target / "archive/provenance/inputs.json"
    config.parent.mkdir(parents=True)
    config.write_text((project_root() / "archive/provenance/inputs.json").read_text())
    return target


@pytest.mark.parametrize("command", ["audit", "reproduce", "benchmark"])
def test_private_commands_skip_before_creating_outputs(tmp_path, command):
    root = public_only_root(tmp_path)
    destination = tmp_path / "private-output"
    args = [sys.executable, "-m", "identity_ocr", command, "--root", str(root)]
    if command != "audit":
        args += ["--output", str(destination)]
    result = subprocess.run(args, text=True, capture_output=True, check=True)
    message = json.loads(result.stdout)
    assert message["status"] == "skipped"
    assert "privat" in message["reason"] and "docs/DATASET.md" in message["reason"]
    assert not destination.exists()


def test_reproduction_api_requires_private_inputs_before_writing(tmp_path):
    root = public_only_root(tmp_path)
    assert Evidence.load(root).missing_inputs()
    destination = tmp_path / "output"
    with pytest.raises(MissingPrivateData, match="privat"):
        run(destination, root=root)
    assert not destination.exists()


def test_public_notebooks_have_no_payload_outputs_or_attachments():
    paths = sorted((project_root() / "notebooks").glob("*.ipynb"))
    assert len(paths) == 3
    for path in paths:
        notebook = json.loads(path.read_text())
        assert "widgets" not in notebook.get("metadata", {})
        for cell in notebook["cells"]:
            assert not cell.get("attachments")
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None
                assert cell["outputs"] == []


def test_private_data_paths_are_ignored():
    paths = ["original_project/dataset/images/image_001.jpg",
             "original_project/dataset/ground_truth.csv",
             "data/private/input.jpg", "artifacts/runs/prediction.json",
             "artifacts/reports/predictions_candidate.csv", "archive/field_proposals.csv",
             "archive/fuzzy_peer_candidates.csv", "archive/ocr_raw.parquet"]
    result = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(paths)+"\n",
                            cwd=project_root(), text=True, capture_output=True, check=True)
    assert set(result.stdout.splitlines()) == set(paths)
