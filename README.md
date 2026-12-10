<p align="center">
  <img src="docs/assets/readme-hero.svg" alt="Identity Document OCR — Dokumen beragam. Data terstruktur." width="100%" />
</p>

<h1 align="center">Identity Document OCR</h1>

<p align="center">
  Ekstraksi <strong>Name</strong>, <strong>Date of Birth</strong>, dan <strong>Address</strong><br />
  dengan evidence yang dapat ditelusuri dan pipeline yang dapat dijalankan.
</p>

<p align="center">
  <a href="artifacts/reports/verification.json"><img src="https://img.shields.io/badge/Local_tests-10_passed-15803D?style=flat-square" alt="10 local tests passed" /></a>
  <a href="docs/REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Tested on Python 3.10" /></a>
  <a href="docs/MODELS.md"><img src="https://img.shields.io/badge/Models-Saved-0F766E?style=flat-square" alt="Saved model artifacts" /></a>
  <a href="experiments/README.md"><img src="https://img.shields.io/badge/COMPFEST-18-2563EB?style=flat-square" alt="COMPFEST 18" /></a>
</p>

<p align="center">
  <a href="#mulai-dari-sini">Mulai</a> ·
  <a href="#hasil-dan-scope">Hasil</a> ·
  <a href="#cara-menjalankan">Jalankan</a> ·
  <a href="#notebook">Notebook</a> ·
  <a href="#dokumentasi">Dokumentasi</a> ·
  <a href="docs/FAQ.md">FAQ</a>
</p>

---

Final Project **Data Science Academy COMPFEST 18**, tim **Ketolak Pacil**. Dokumen identitas mempunyai layout dan kualitas capture yang beragam; mengenali tulisan belum cukup untuk memilih field yang benar. Proyek ini mengeksplorasi preprocessing, OCR, specialist parsing, name-span ranking, dan repeated-capture evidence untuk membantu structured data entry dalam workflow KYC.

Repository ini menyajikan implementasi yang dibangun ulang dari source research: package, CLI, trained model artifacts, tests, dan experiment journal. **Urutan 26 eksperimen mengikuti arsip asli**, dengan nama yang menjelaskan tujuan masing-masing.

## Mulai dari sini

| Ingin melakukan apa? | Entry point |
|---|---|
| Memahami masalah, solusi, dan kontribusi | [Project brief](docs/PROJECT.md) · [Overview notebook](notebooks/01_project_overview.ipynb) |
| Mengekstrak satu gambar | `identity-ocr infer` · [Image inference notebook](notebooks/03_image_inference.ipynb) |
| Mereproduksi hasil riset dan melatih field ranker | `identity-ocr reproduce` · [Reproducibility guide](docs/REPRODUCIBILITY.md) |
| Mengikuti keputusan eksperimen secara berurutan | [Experiment journal](experiments/README.md) · [Journal notebook](notebooks/02_experiment_journal.ipynb) |
| Memeriksa model yang benar-benar tersimpan | [Model artifacts](models/) · [Model cards](docs/MODELS.md) |

## Hasil dan scope

<table>
  <tr>
    <td align="center" width="300"><sub>RESEARCH MACRO FIELD EM</sub><h2>66,77%</h2><sub>632 labeled images · reproduced</sub></td>
    <td align="center" width="300"><sub>FINAL REFINEMENT CHAIN</sub><h2>5 stages</h2><sub>exact reference parity</sub></td>
    <td align="center" width="300"><sub>RAW-IMAGE DIAGNOSTIC</sub><h2>24 images</h2><sub>image-only prediction path tested</sub></td>
  </tr>
</table>

> **Cara membaca hasil:** skor research berasal dari frozen hybrid OCR evidence dan known label-derived peer groups. Image-only backend memakai PP-OCRv6 detector/recognizer dan diuji pada cohort berbeda. Hasil di bawah tidak menjadi independent unseen-identity benchmark dan tidak dapat dibandingkan sebagai improvement/regression langsung.

| Workflow | Data dan protocol | Macro Field EM | Full Record EM |
|---|---|---:|---:|
| **Research reproduction** | 632 labeled records; frozen OCR/proposals, known groups, final ranker refit | **66,77%** | 37,66% |
| **Raw-image diagnostic** | 24 deterministic samples; whole-image inference, PP-OCRv6, optional learned ranker | 59,72% | 16,67% |

**Address caveat:** research all-row Address EM adalah 83,70%, tetapi hanya **25,00% pada 112 address-present rows**. Raw diagnostic memiliki lima address-present samples dengan 0% EM. Unknown layouts dan address reconstruction masih menjadi bottleneck.

[Evaluation, validation scopes, dan formula →](docs/EVALUATION.md) · [Verified research report →](artifacts/reports/reproduction.json) · [Raw diagnostic report →](artifacts/reports/raw_image_diagnostic.json)

![Lima tahap research refinement berdasarkan nama tujuan](docs/assets/research_progress.png)

## Cara menjalankan

### 1. Install dalam environment terpisah

```bash
git clone https://github.com/maulnite/identity-document-ocr-compfest18.git
cd identity-document-ocr-compfest18
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ocr,notebooks,dev]'
```

### 2. Ekstrak satu gambar

```bash
identity-ocr infer original_project/dataset/images/image_001.jpg \
  --ranker models/name_ranker.joblib \
  --config configs/inference.json \
  --output artifacts/runs/demo/prediction.json
```

First run menyiapkan sekitar 133 MiB pretrained OCR weights dengan SHA-256 verification. Learned name ranker sudah tersedia di repository. Untuk offline setup, gunakan [model release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/portfolio-models). Download ulang Release dan inference tanpa koneksi jaringan sudah [diverifikasi](artifacts/reports/remote_verification.json).

Output mencakup tiga fields, route, OCR text/confidence/bboxes, quality diagnostics, input hash, configuration, dan review reasons. **Prediction path tidak membaca ground truth atau frozen predictions.** Field confidence belum dikalibrasi, sehingga hasil ditandai untuk review.

### 3. Reproduksi riset dan periksa implementasi

```bash
identity-ocr audit
identity-ocr reproduce --output artifacts/runs/reproduction
python -m pytest -q
```

Output directory harus belum ada. Runner mengekspor final/holdout rankers, predictions, metrics, validation, serta manifest semua inputs. Integration test membandingkan seluruh **732 × 100-column final DataFrame** dengan retained research release.

[Semua commands, dependencies, dan troubleshooting →](docs/REPRODUCIBILITY.md)

## Dua jalur pipeline

```mermaid
flowchart LR
    A[Raw image] --> B[PP-OCRv6 detection and recognition]
    B --> C[Specialist parsing and name ranking]
    C --> D[Fields and OCR evidence]
    E[Frozen research evidence] --> F[Five named refinement stages]
    F --> G[Reference parity and evaluation]
    F --> H[Saved holdout and final rankers]
```

- **Image-only extraction:** resize/preprocessing → OCR → layout/MRZ parsing → optional name ranker. Runtime CPU; tidak memerlukan known peer groups.
- **Research reproduction:** Latin-name selection → address formatting → name-span ranking → route peer refinement → unknown-layout consensus. Historical algorithms direkonstruksi tanpa import chain ke scripts lama.

Original SVTRv2 dan Siamese checkpoints tidak tersedia dalam ZIP sumber. Raw backend yang berjalan memakai pretrained PP-OCRv6 recognizer; ia tidak diklaim identik dengan archived hybrid model. [Architecture →](docs/PIPELINE.md) · [Model cards →](docs/MODELS.md)

## Notebook

| Notebook dengan executed outputs | Yang ditunjukkan |
|---|---|
| **[01 · Project overview](notebooks/01_project_overview.ipynb)** | Business problem, dataset, dua workflows, hasil dan model artifacts |
| **[02 · Experiment journal](notebooks/02_experiment_journal.ipynb)** | Chronology, stage metrics, group boundary, saved-model inference |
| **[03 · Image inference](notebooks/03_image_inference.ipynb)** | OCR dari gambar, fields, bounding boxes, confidence, dan review output |

Jalankan ulang dengan `python scripts/run_notebooks.py`. Original submissions dan output lama tetap tersedia pada `original_project/` serta `archive/legacy/notebooks/`.

## Dokumentasi

| Panduan | Isi |
|---|---|
| [Project](docs/PROJECT.md) · [Dataset](docs/DATASET.md) | Masalah, tujuan, schema, CSV repair, grouping |
| [Pipeline](docs/PIPELINE.md) · [Experiment journal](experiments/README.md) | Komponen implementasi dan urutan 26 eksperimen |
| [Evaluation](docs/EVALUATION.md) · [Models](docs/MODELS.md) | Metrics, leakage boundaries, validation, trained/pretrained artifacts |
| [Reproducibility](docs/REPRODUCIBILITY.md) · [FAQ](docs/FAQ.md) | Commands dan jawaban atas batas/kemampuan proyek |
| [Rebuild notes](docs/REBUILD.md) · [Provenance](docs/PROVENANCE.md) | Perubahan konkret, sumber algoritme, hashes, dan backup |

<details>
<summary><strong>Struktur repository</strong></summary>

```text
├── src/identity_ocr/     Package dan CLI aktif
├── configs/             Validated inference configuration
├── experiments/         Chronological research journal dan status evidence
├── models/              Trained checkpoints, model cards, dan weight manifests
├── notebooks/           Tiga curated notebooks dengan executed outputs
├── tests/               Unit dan frozen-evidence integration checks
├── scripts/             Notebook execution dan report publishing
├── artifacts/reports/   Aggregate run reports dan verification
├── docs/                Panduan portofolio
├── archive/             Legacy implementation dan provenance mapping
└── original_project/    896 immutable source/data/artifact files
```

</details>

## Source, artifacts, dan credits

**Original research:** Orie Abyan Maulana · Aditya Akbar · Khansa Firyal Adiila — **Tim Ketolak Pacil**.

[Original project](original_project/) · [Original archive release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/archive-v1) · [Rebuilt models](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/portfolio-models) · [Source mapping](archive/provenance/experiment_sources.csv)

Original materials dipertahankan sesuai keputusan publikasi pemilik proyek. Source tim dan dataset belum memiliki explicit project license dalam arsip; tidak ditambahkan lisensi baru atas nama pemiliknya. Pretrained assets mengikuti upstream terms. Proyek ini merupakan research/portfolio extraction system; production KYC readiness belum dibuktikan.
