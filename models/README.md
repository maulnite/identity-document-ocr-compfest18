> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](../docs/DATASET.md).

# Model artifacts

| Artifact | Jenis | Asal | Pemakaian |
|---|---|---|---|
| `name_ranker.joblib` + `.json` | RandomForest, 500 trees | Refit pada 100 labeled MyKad documents dari retained OCR evidence | Optional name ranking pada image-only extraction |
| `validation/name_ranker.joblib` + `.json` | RandomForest, 500 trees | Identity-disjoint training partition | Reproduksi holdout validation |
| `ocr_weights.json` | Pinned pretrained model manifest | Official RapidOCR model store | Download sources, ukuran, dan SHA-256 OCR weights |
| `ocr/medium/*.onnx` | Pretrained detector dan recognizer | PP-OCRv6 Medium, upstream training | Raw-image OCR; working copies tidak masuk Git tree |

Learned ranker checkpoints disertakan langsung dalam repository. Pretrained OCR binaries tersedia pada [model release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/download/portfolio-models/portfolio_models.zip) dan dapat dipulihkan otomatis melalui `identity-ocr prepare-models`. Seluruh binaries dalam model release memiliki checksums.

Original Siamese dan SVTRv2 research checkpoints tidak terdapat pada source archive. Keduanya tidak diklaim sudah dipulihkan. Raw backend yang tersedia memakai PP-OCRv6 recognizer dan model ranker yang benar-benar disimpan dalam folder ini.

[Model cards dan feature contract](../docs/MODELS.md)
