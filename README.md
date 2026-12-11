<p align="center"><img src="docs/assets/readme-hero.svg" alt="Fieldwise, identity document OCR" width="100%" /></p>

# Fieldwise · Identity Document OCR

**[Website and live demo](https://maulnite.github.io/identity-document-ocr-compfest18/)**

Ekstraksi **Name**, **Date of Birth**, dan **Address** dari dokumen identitas. Final Project Data Science Academy COMPFEST 18, tim **Ketolak Pacil**.

**Dataset bersifat privat dan tidak disertakan.** Foto identitas, ground truth, OCR text, prediction tables, candidate spans, dan notebook outputs personal bukan bagian dari distribusi public. Gunakan hanya data yang berhak Anda proses; simpan pada ignored local directories. [Local setup](docs/DATASET.md) · [Privacy cleanup report](docs/privacy/REPORT.md).

## Mulai dari sini

| Tujuan | Panduan |
|---|---|
| Memahami proyek dan alur implementasi | [Project](docs/PROJECT.md) · [Pipeline](docs/PIPELINE.md) |
| Menjalankan inference pada gambar lokal | [Reproducibility](docs/REPRODUCIBILITY.md) · [Image notebook](notebooks/03_image_inference.ipynb) |
| Memahami urutan 26 eksperimen | [Experiment journal](experiments/README.md) |
| Memeriksa hasil, model, dan batas evaluasi | [Evaluation](docs/EVALUATION.md) · [Models](docs/MODELS.md) |
| Menyiapkan dataset/evidence secara privat | [Dataset](docs/DATASET.md) · [FAQ](docs/FAQ.md) |

## Install dan jalankan

Python 3.10 telah diuji. Gunakan environment terpisah.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr,notebooks,dev]'
python -m pytest -q
```

Simpan gambar milik Anda pada `data/private/input.jpg`, lalu:

```bash
identity-ocr infer data/private/input.jpg \
  --ranker models/name_ranker.joblib \
  --output artifacts/runs/demo/prediction.json
```

First run menyiapkan pretrained OCR weights yang diperiksa SHA-256. Detailed prediction tetap lokal di ignored output directory. Tidak ada contoh foto identitas asli atau ground truth dalam checkout public.

```bash
identity-ocr reproduce --output artifacts/runs/reproduction
identity-ocr audit
```

Jika input privat belum tersedia, kedua perintah mengembalikan `status: skipped` dengan petunjuk local setup. Integration test juga skip; unit tests tetap berjalan. Raw benchmark membutuhkan dataset lokal, sedangkan single-image inference dapat memakai gambar lokal lain.

## Pipeline

```mermaid
flowchart LR
    A[Private local image] --> B[Preprocessing and PP-OCRv6]
    B --> C[Layout parsing and name ranking]
    C --> D[Private fields and OCR evidence]
    E[Private frozen research evidence] --> F[Five refinement stages]
    F --> G[Local predictions and reference checks]
    F --> H[Aggregate metrics]
```

Runtime aktif menggunakan package `src/identity_ocr/`, CLI, saved name-ranker checkpoints, dan pretrained PP-OCRv6 melalui ONNX Runtime CPU. Original Siamese/SVTRv2 checkpoints tidak tersedia; backend tersebut tidak diklaim identik dengan historical hybrid OCR.

## Hasil historis agregat

| Protocol | Cohort | Macro Field EM | Full Record EM |
|---|---:|---:|---:|
| Frozen-evidence research reproduction | 632 labeled records | 66,77% | 37,66% |
| Raw-image development diagnostic | 24 images | 59,72% | 16,67% |

Lima tahap akhir pernah direproduksi dengan exact reference parity. Angka di atas berasal dari run sebelum data privat dipisahkan; sanitization tidak menjalankan ulang eksperimen tersebut. Research memakai frozen evidence dan known label-derived groups; raw diagnostic memakai backend/cohort berbeda. Ini bukan independent unseen-identity benchmark.

Research Address EM adalah 83,70% pada seluruh rows, tetapi hanya 25,00% pada 112 address-present rows. Detail ada di [Evaluation](docs/EVALUATION.md); aggregate reports dipertahankan di [artifacts/reports](artifacts/reports/).

![Historical aggregate research progress](docs/assets/research_progress.png)

## Contoh tersensor

Ketiga contoh adalah **ilustrasi SPECIMEN sintetis**. Wajah dan seluruh fields personal berupa blok solid; tidak ada foto asli, hidden text berisi identitas, atau ground truth. Contoh ini bukan benchmark dataset.

| Identity card | Driving license | Passport |
|---|---|---|
| ![Redacted specimen identity card](docs/assets/samples/identity-card.svg) | ![Redacted specimen driving license](docs/assets/samples/driving-license.svg) | ![Redacted specimen passport](docs/assets/samples/passport.svg) |

## Notebook

- [01 · Project overview](notebooks/01_project_overview.ipynb): konteks, metrik agregat, dan specimen illustrations.
- [02 · Experiment journal](notebooks/02_experiment_journal.ipynb): chronology dan ketersediaan evidence lokal.
- [03 · Image inference](notebooks/03_image_inference.ipynb): gambar lokal opsional dan private prediction output.

Notebook tracked disimpan **tanpa outputs, execution counts, attachments, atau widget state**. `python scripts/run_notebooks.py` menyimpan executed copies hanya ke ignored `artifacts/runs/notebooks/`. Sebelum commit, jalankan `python scripts/sanitize_notebooks.py`.

## Kebijakan arsip dan Release

Arsip asli dan output reproduksi tidak dipublikasikan karena berisi data pribadi. `FINAL.PROJECT.DSA.COMPFEST.18.zip`, `reproduction_artifacts.zip`, dan `reproduced_outputs.zip` telah dihapus dari GitHub Releases oleh pemilik proyek. Tag `archive-v1` tetap ada sebagai penanda riwayat yang sudah disanitasi; tag tersebut bukan public dataset download.

Private recovery menggunakan backup lokal yang berhak diakses. `portfolio_models.zip` hanya berisi model numerik/pretrained weights dan metadata yang telah diaudit. Checksum/manifests lama merupakan provenance historis, bukan petunjuk untuk mengunduh data pribadi. [Status publikasi dan verification](docs/privacy/REPORT.md).

## Struktur

```text
src/identity_ocr/   Package dan CLI aktif
configs/           Inference configuration
experiments/       Chronological experiment journal
models/            Learned rankers, model cards, weight manifests
notebooks/         Output-free public notebooks
tests/             Unit tests dan optional private-data integration
artifacts/reports/ Historical aggregate reports
docs/              Setup, evaluation, privacy, synthetic specimens
archive/           Legacy source dan path-only provenance
```

`original_project/`, `data/private/`, generated per-image outputs, dan data archives diabaikan Git. Lihat [Provenance](docs/PROVENANCE.md) untuk apa yang dipertahankan dan [cleanup report](docs/privacy/REPORT.md) untuk status riwayat/Release.

Original research: **Orie Abyan Maulana · Aditya Akbar · Khansa Firyal Adiila**. Source tim tidak diberi lisensi baru atas nama pemiliknya; pretrained assets mengikuti upstream terms. Production KYC readiness belum dibuktikan.
