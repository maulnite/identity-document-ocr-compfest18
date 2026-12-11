# Reproducibility guide

Jalankan dari root checkout memakai Python 3.10 dan environment terpisah.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr,notebooks,dev]'
identity-ocr --help
python -m pytest -q
```

Untuk unit tests dan frozen-evidence code saja, `python -m pip install -e '.[dev]'` cukup. Pinned dependencies berada di `pyproject.toml`; snapshot environment historis ada di `artifacts/reports/environment.txt`.

## Private local image

```bash
identity-ocr prepare-models
identity-ocr infer data/private/input.jpg \
  --ranker models/name_ranker.joblib \
  --config configs/inference.json \
  --output artifacts/runs/demo/prediction.json
```

Gambar harus milik Anda atau berhak diproses. Detailed predictions berisi data personal; ignored `artifacts/runs/` dan `data/private/` hanya untuk penggunaan lokal. First run dapat mengunduh sekitar 133 MiB pretrained weights dengan SHA-256 verification. Learned ranker sudah ada di `models/`.

## Private dataset/evidence

Ikuti [Dataset](DATASET.md) untuk layout yang diperlukan. Setelah input lokal tersedia:

```bash
identity-ocr audit
identity-ocr reproduce --output artifacts/runs/reproduction
identity-ocr benchmark --limit 24 --ranker models/name_ranker.joblib \
  --output artifacts/runs/raw_diagnostic
```

Jika data privat tidak tersedia, perintah tersebut skip dengan pesan jelas dan tanpa membuat output directory. Jangan menganggap skip sebagai eksperimen sukses. Jika input tersedia tetapi rusak atau tidak cocok dengan reference, verification tetap gagal.

Runner reproduction melatih RandomForest ulang, menyimpan final/holdout checkpoints, memeriksa save/load, menjalankan lima tahap akhir, serta membandingkan retained references. Generated predictions/candidates/ground-truth joins adalah **private outputs**, tidak untuk public Release. Output directory harus belum ada.

## Notebook hygiene

```bash
python scripts/run_notebooks.py
python scripts/sanitize_notebooks.py
```

Executed copies disimpan hanya di ignored `artifacts/runs/notebooks/`. Tracked notebooks selalu tanpa output/attachments/widget state. Public overview/journal dapat membaca aggregate reports tanpa dataset; image notebook skip jika gambar lokal belum ada. `--in-place` tidak lagi didukung agar private outputs tidak tertulis ke notebook tracked.

## Status hasil dan CI

Aggregate research/raw diagnostic metrics adalah hasil historis sebelum sanitization. Historical parity dan offline recovery tidak diklaim dijalankan ulang pada commit sanitization. Lihat [cleanup report](privacy/REPORT.md) untuk checks yang benar-benar dijalankan saat ini.

[GitHub Actions template](../automation/github-actions-checks.yml) belum aktif karena publishing access tidak memiliki scope `workflow`. Checks sanitization dijalankan lokal.
