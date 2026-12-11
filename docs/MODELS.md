> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](DATASET.md).

# Model cards dan artifact contract

## Learned field ranker

**Tujuan:** memilih satu atau dua OCR lines sebagai Name pada MyKad. Model tidak melakukan character recognition; ia meranking candidate spans yang sudah dikenali OCR.

| Properti | Nilai |
|---|---|
| Algorithm | RandomForestRegressor |
| Trees | 500 |
| Max depth / minimum leaf size | 10 / 2 |
| Max features | 0,8 |
| Random seed | 61 |
| CPU threads | 2 |
| Candidates | 1.244 spans dalam retained cohort |
| Final refit | 100 labeled MyKad documents |
| Input | 15 numeric geometry, confidence, dan text-shape features |
| Target | Candidate-to-label fuzzy string similarity, digunakan hanya saat training |

Model binaries dan metadata:

- [`models/name_ranker.joblib`](../models/name_ranker.joblib): final refit untuk extraction.
- [`models/name_ranker.json`](../models/name_ranker.json): SHA-256, sklearn version, hyperparameters, feature descriptions, training role, dan validation scope.
- [`models/validation/`](../models/validation/): model yang dilatih hanya pada group-disjoint training partition untuk holdout validation.

Nama kandidat, ground truth, dan identity groups tidak masuk feature matrix. Features mencakup normalized position/spread, span width/height, line count, OCR confidence, character/token count, letter/digit fractions, street keyword flag, serta relative ID-line position. Model yang disimpan dimuat ulang dan decisions dibandingkan dalam reproduction/integration checks.

`NameRanker.load()` memeriksa binary SHA-256 dan exact sklearn version sebelum deserialization. Gunakan artifacts dari proyek yang sumbernya dipercaya; joblib bukan interchange format untuk untrusted input.

### Batas trained ranker

Holdout validation memakai identity-disjoint split. Final artifact direfit pada semua labeled MyKad images, sehingga benchmark release dan raw diagnostic yang memuat cohort tersebut bukan independent final-model test. Model belum dibuktikan general pada layouts/countries lain atau output recognizer yang distribusinya berbeda.

## Pretrained raw OCR backend

**Detector dan recognizer:** PP-OCRv6 Medium dalam ONNX format. Keduanya pretrained upstream; rebuild ini tidak melakukan OCR fine-tuning. Engine yang dipin adalah RapidOCR 3.9.2 dan ONNX Runtime 1.23.2 pada CPU.

Weights tersimpan eksplisit pada `models/ocr/medium/`; filenames, official source URLs, ukuran, dan SHA-256 tercatat di [`models/ocr_weights.json`](../models/ocr_weights.json). Binaries disimpan pada [model release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/download/portfolio-models/portfolio_models.zip), sehingga tidak bergantung pada cache server lokal. `identity-ocr prepare-models` juga dapat memulihkannya dari pinned upstream URLs.

Runtime raw backend memakai whole-image resize, OCR, specialist parsing, dan optional learned field ranker. `configs/inference.json` mengatur model tier dan resource limits. Tidak ada requirement GPU untuk jalur yang sudah diuji.

## Historical models yang belum pulih

- Original SVTRv2 Server recognizer checkpoint/runtime tidak tersedia lengkap dalam ZIP sumber.
- Original Siamese linker `.pt` dan preprocessors tidak berada di ZIP sumber, meskipun training/save code ada.
- DINOv2 dan face-linking experiments memiliki historical source, tanpa lengkapnya retained experiment artifacts.

Historical hybrid predictions dipertahankan hanya sebagai private local evidence. New raw backend secara eksplisit memakai PP-OCRv6 recognizer; ia tidak diklaim identik dengan archived hybrid model. Semua original files dalam ZIP telah diarsipkan, tetapi arsip tersebut bukan keseluruhan remote training workspace.

## Upstream references

- [RapidOCR model routing dan model list](https://rapidai.github.io/RapidOCRDocs/main/model_list/).
- [Pinned RapidOCR model registry](https://github.com/RapidAI/RapidOCR/blob/v3.9.2/python/rapidocr/default_models.yaml).
- [PaddleOCR upstream license](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE).

Ketentuan source/dataset tim tidak diganti oleh upstream model license. Repository tidak menetapkan lisensi baru atas nama seluruh pemilik original materials.
