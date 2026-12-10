# Reproducibility guide

Semua perintah dijalankan dari root checkout. Python **3.10** telah diuji. Gunakan environment terpisah; shared packages tidak perlu diubah.

## Install

```bash
git clone https://github.com/maulnite/identity-document-ocr-compfest18.git
cd identity-document-ocr-compfest18
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr,notebooks,dev]'
identity-ocr --help
```

Untuk frozen-evidence reproduction saja, `python -m pip install -e .` sudah cukup. OCR dependencies dan pretrained weights tidak diperlukan untuk jalur tersebut.

Versi seluruh dependencies pada environment verifikasi dicatat di [`environment.txt`](../artifacts/reports/environment.txt). Untuk mereplikasi transitive dependencies yang sama, install file tersebut sebelum `python -m pip install -e . --no-deps`.

## Verifikasi original evidence

```bash
identity-ocr audit
```

Command memeriksa seluruh 896 original files terhadap inventory, lalu mengaudit ground-truth CSV. Output yang diharapkan: `verification: passed`, 632 labeled records, dan 112 address-present records.

## Research reproduction dan model training

```bash
identity-ocr reproduce --output artifacts/runs/reproduction
```

Output directory harus belum ada. Runner tidak menghapus run sebelumnya; gunakan nama directory lain untuk run baru.

Hasil:

```text
artifacts/runs/reproduction/
├── latin_name_selection/
├── address_formatting/
├── name_span_ranking/
│   ├── models/final/name_ranker.joblib + .json
│   └── models/holdout/name_ranker.joblib + .json
├── route_peer_refinement/
├── unknown_layout_consensus/
├── final/predictions.parquet + .csv
├── retained_competition_predictions.csv
└── run.json
```

RandomForest fitting dijalankan ulang, models diekspor, loaded-model predictions diperiksa, dan output dibandingkan dengan retained references. Report mencatat configuration/seed, source fingerprint, hashes semua inputs, stage metrics, serta validation scopes. Final Macro Field EM yang direproduksi sekitar 66,77% pada 632 labeled rows.

## Raw-image inference

```bash
identity-ocr prepare-models
identity-ocr infer original_project/dataset/images/image_001.jpg \
  --ranker models/name_ranker.joblib \
  --config configs/inference.json \
  --output artifacts/runs/demo/prediction.json
```

First run dapat mengunduh sekitar 133 MiB pretrained OCR weights; SHA-256 diverifikasi. Alternatif offline: unduh `portfolio_models.zip` dari [model release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/portfolio-models), periksa checksum, lalu ekstrak pada root checkout. Learned ranker sudah disertakan langsung di `models/`.

Image-only command dapat menerima gambar lain. Ia tidak memerlukan labels atau frozen prediction tables. Hasil berisi fields, route, OCR lines/bboxes, quality diagnostics, model configuration, input hash, latency, dan review reasons. Field confidence belum dikalibrasi; raw output ditandai untuk review.

Untuk model CPU lebih kecil, gunakan `--ocr-size small` secara eksplisit. Ukuran model bukan label urutan eksperimen.

## Raw diagnostic terpisah

```bash
identity-ocr benchmark --limit 24 \
  --ranker models/name_ranker.joblib \
  --output artifacts/runs/raw_diagnostic
```

Sampling memakai evenly spaced filename indices, dengan labels ditambahkan setelah prediction. Output memuat cohort filenames dan model hashes. Hapus `--limit` untuk seluruh 632 labeled images; command tersebut belum dijalankan dalam rebuild ini. Diagnostic 24 images bukan independent end-to-end generalization test.

## Tests dan notebooks

```bash
python -m pytest -q
python scripts/run_notebooks.py
```

Integration test menjalankan complete research reproduction menggunakan bundled evidence, membandingkan seluruh DataFrame, dan memeriksa model save/load serta feature boundary. Tests lain memeriksa blank-label metrics, peer self-exclusion, group split, CSV quoting, configuration, unknown fallback, dan MRZ DOB checks.

Notebook runner memakai interpreter aktif dan menyimpan execution copies di `artifacts/runs/notebooks/`. Untuk memperbarui published notebook outputs secara eksplisit, tambahkan `--in-place`. Raw demo notebook memerlukan OCR extras/weights; dua notebook analysis memakai retained/reproduced evidence.

## Publish reports setelah run baru

```bash
python scripts/build_reports.py \
  --run artifacts/runs/reproduction \
  --raw-run artifacts/runs/raw_diagnostic
```

Script menerbitkan aggregate reports, dataset audit, figure, dan trained model artifacts. Original source archive tidak dimodifikasi.

## Troubleshooting

| Gejala | Tindakan |
|---|---|
| Output directory sudah ada | Pilih directory run baru |
| Optional OCR dependency tidak tersedia | Install `.[ocr]` pada environment aktif |
| OCR download/checksum gagal | Gunakan verified model release; jangan menerima weights yang hash-nya berbeda |
| Model sklearn version berbeda | Gunakan pinned environment dari `pyproject.toml` |
| Input artifact tidak ditemukan | Clone lengkap repository, termasuk `original_project/` |
| Legacy script gagal mencari full OCR core | Gunakan package aktif; legacy source dipertahankan untuk provenance |
| Archived score tidak sama dengan raw demo | Kedua jalur memakai recognizer, input protocol, dan cohort berbeda; lihat [Evaluation](EVALUATION.md) |

## Status CI

[GitHub Actions template](../automation/github-actions-checks.yml) disertakan, tetapi belum dipasang sebagai workflow aktif karena token publikasi tidak memiliki scope `workflow`. Semua checks pada verification report telah dijalankan secara lokal. Untuk mengaktifkan CI melalui akun yang memiliki akses tersebut, simpan template sebagai `.github/workflows/checks.yml` dan push.
