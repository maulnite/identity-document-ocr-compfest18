> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](DATASET.md).

# Pipeline dan arsitektur kode

## Package aktif

| Module | Tanggung jawab |
|---|---|
| `io`, `dataset` | Input paths, schema checks, CSV repair, checksum, serialization |
| `text`, `metrics` | Normalization, dates, field/record scoring |
| `name_spans`, `ranker` | Candidate construction, group split, training, save/load |
| `consensus`, `reproduce` | Peer candidates, validation gates, sequential research replay |
| `templates`, `mrz` | Layout parsing dan DOB check-digit validation |
| `config`, `model_assets`, `inference` | Validated image settings, pretrained weights, image-only extraction |
| `benchmark`, `cli` | Raw diagnostic dan command-line interface |

Tidak ada import ke `archive/legacy/` pada package aktif. Source model/version names seperti PP-OCRv6 dan SVTRv2 tetap memakai nama resminya; penamaan eksperimen memakai tujuan eksperimen.

## Research reproduction

```mermaid
flowchart TD
    A[Frozen research checkpoint] --> B[Latin-name selection]
    P[Retained field proposals] --> B
    B --> C[Address formatting]
    C --> D[Name-span ranking]
    O[Retained Raw / Gray / CLAHE OCR] --> D
    D --> E[Route peer refinement]
    P --> E
    E --> F[Unknown-layout consensus]
    F --> G[Scored output + reference checks]
    D --> H[Saved holdout and final-refit rankers]
```

Tahap ini tidak menjalankan OCR baru. Setiap stage menulis predictions, metrics, dan validation report. Final table diperiksa terhadap retained research release. Input artifact hashes, code fingerprint, seeds, stage metrics, dan duration dicatat di `run.json`.

### Latin-name selection

Country/layout proposals dibentuk menjadi peer candidates, dengan target dikeluarkan dari voting. Route/field calibration gates menguji non-regression dan similarity improvement. Ukraine Latin-name gate serta generic held-out non-regression menentukan release.

### Address formatting

Repair hanya memisahkan initial alpha label dan house number, misalnya `NO.12` menjadi `NO 12`. Character OCR tidak diganti. MyKad address-present cohort memakai identity-disjoint calibration/validation dengan seed 31.

### Name-span ranking

Candidate berupa satu atau dua spatially adjacent OCR lines. Model RandomForest menerima 15 features: geometry, OCR confidence, character/token shape, street-keyword indicator, dan posisi terhadap ID-number line. Candidate text, ground truth, dan identity group tidak menjadi model input features.

Holdout model memakai group-disjoint split dengan seed 61. Final-refit model dilatih pada seluruh 100 labeled MyKad documents, kemudian dipakai pada retained benchmark. Keduanya disimpan sebagai artifacts terpisah. Metadata model menjelaskan features dan role-nya.

### Route peer refinement

Fuzzy medoid dipakai pada Portugal/Spain Name candidates. Calibration dan validation menentukan routes yang boleh menerapkan perubahan. Peningkatan terutama pada character similarity; Name exact match tetap.

### Unknown-layout consensus

Unknown Generic ID Name memerlukan minimal dua non-empty peers; DOB minimal tiga valid peers. Target tidak menjadi peer bagi dirinya sendiri. Calibration improvement dan holdout non-regression menentukan release; Address tidak diubah.

## Raw-image inference

`Image → resize/preprocessing → pretrained PP-OCRv6 detection & recognition → specialist parsing → optional trained name ranker → fields + evidence`

Weights diambil dari official RapidOCR model store yang dipin dan diverifikasi SHA-256. Runtime CPU dibatasi dua threads secara default. `configs/inference.json` mendefinisikan image/detector size, recognition batch, model tier, dan thread count.

Raw input memakai whole-image inference; trained card localizer dan original SVTRv2 runtime tidak direkonstruksi. Supported parsing mencakup MyKad, country/layout specialists, serta TD3/TD1 MRZ dengan DOB check-digit validation. Unknown layouts menghasilkan empty/partial fields dan review reasons. Address reconstruction pada raw backend adalah conservative baseline baru.

`auto` preprocessing adalah heuristic baru yang tercatat: CLAHE ketika brightness <65 atau contrast <30; selain itu raw. Default diagnostic menggunakan `raw`. Policy ini tidak diklaim identik dengan historical quality-selection policy.

## Independensi inference

`RawImagePipeline.predict()` menerima file gambar dan optional trained ranker. Ia tidak membuka labels, reference predictions, atau identity-group database. Model ranker telah dilatih dengan labels dalam training pipeline, tetapi inference hanya menggunakan 15 feature columns. Ground truth baru ditambahkan oleh evaluation runner setelah prediction selesai.
