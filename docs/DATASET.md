# Dataset privat dan local setup

Foto dokumen identitas serta ground truth berisi nama, tanggal lahir, alamat, wajah, dan nomor identitas. **Data tersebut tidak disertakan dalam distribusi public.** Per-image OCR, predictions, candidate spans, notebook outputs, dan data archives juga bersifat privat. Jangan mengunduh data pribadi dari Release lama sebagai public quickstart.

## Pilih kebutuhan Anda

| Workflow | Input lokal |
|---|---|
| Unit tests dan aggregate analysis | Tidak perlu dataset |
| Single-image inference | Gambar yang berhak diproses, misalnya `data/private/input.jpg` |
| Raw benchmark | `original_project/dataset/images/` dan `original_project/dataset/ground_truth.csv` |
| Frozen research reproduction | Seluruh frozen evidence yang dipetakan pada `archive/provenance/inputs.json` |
| Original archive audit | Salinan lengkap original archive privat, termasuk inventory 896 files |

## Path yang diharapkan

```text
original_project/                    # ignored, lokal saja
├── dataset/
│   ├── images/                      # original research cohort: 732 images
│   ├── ground_truth.csv             # 632 labeled rows
│   └── ground_truth.xlsx            # optional source workbook; tidak dibaca runner
└── v27-28/compfest/compfest_academy_project/
    └── V27_REPRODUCIBLE_BUNDLE/      # frozen OCR/proposals/references untuk reproduce

data/private/input.jpg              # arbitrary local input untuk infer
artifacts/runs/                      # private generated predictions/evidence
```

Pemilik data dapat menyalin **backup privat yang berhak diakses** ke path tersebut secara lokal. Contoh untuk original archive lengkap:

```bash
cp -a /path/to/authorized-private-backup/original_project ./
git check-ignore original_project/dataset/ground_truth.csv
```

Jangan menjalankan `git add -f` untuk data. Backup server berada di luar working copy dan tidak merupakan artifact publik.

## Ground-truth schema

CSV memakai columns `filename,name,birth_date,address`; tanggal dinormalisasi ke `YYYY-MM-DD`. Source CSV mempunyai sebagian whole-record quoting yang diperbaiki oleh loader. Tidak ada contoh nilai identitas asli dalam panduan ini. Research cohort terdiri dari 632 labeled dan 100 test images; 112 labeled rows memiliki alamat nonempty.

## Jika data belum tersedia

`identity-ocr reproduce`, `identity-ocr benchmark`, dan `identity-ocr audit` mencetak JSON `status: skipped` beserta alasannya dan tidak membuat run output. Dataset-dependent integration test memakai `pytest.skip` dengan petunjuk panduan ini. Unit tests tetap memakai synthetic fixtures dan harus lulus.

## Specimen public

[Samples](assets/samples/README.md) adalah tiga ilustrasi SVG sintetis dengan blok solid pada seluruh area personal, tanpa ground truth dan tanpa embedded image. Samples tidak dipakai untuk mengklaim accuracy OCR.
