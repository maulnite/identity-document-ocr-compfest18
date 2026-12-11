> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](DATASET.md).

# Evaluation dan hasil

## Hasil yang direproduksi dari research evidence

Seluruh 732 retained rows diregenerasi melalui package baru. Evaluasi memakai 632 rows dengan `has_ground_truth=True`. Seluruh nilai dan dtype dalam final table **100 columns** cocok dengan retained release pada pemeriksaan DataFrame; regression checks di package membandingkan 11 prediction/evaluation columns secara exact. Integration test membandingkan seluruh DataFrame. Ini tidak mengklaim encoding bytes file Parquet harus identik.

| Metrik | Research release yang direproduksi |
|---|---:|
| Name Exact Match | 46,20% |
| DOB Exact Match | 70,41% |
| Address Exact Match, all labeled rows | 83,70% |
| Macro Field Exact Match | **66,77%** |
| Full Record Exact Match | 37,66% |
| Normalized Edit Similarity | 81,28% |
| Record CER | 1,3495 |

Sumber angka dan input/source fingerprints: [`artifacts/reports/reproduction.json`](../artifacts/reports/reproduction.json).

### Address caveat

Sebanyak 520 ground-truth addresses kosong. All-row Address EM karenanya perlu dibaca bersama subset **112 address-present rows**, dengan **25,00% EM** dan sekitar **86,93% similarity**. Blank-ground-truth false positives tetap dihukum. Macro score memberi bobot sama pada tiga fields, sehingga blank-heavy Address turut memengaruhi global score.

## Raw-image diagnostic baru

Raw backend telah dijalankan pada **24 labeled images** yang dipilih dengan evenly spaced filename indices, menggunakan PP-OCRv6 Medium detector/recognizer dan final-refit name ranker. Ground truth ditambahkan setelah image-only inference selesai. Diagnostic ini memakai whole images, tanpa original trained localization atau known-group peer consensus.

| Metrik | Diagnostic subset |
|---|---:|
| Name EM | 41,67% |
| DOB EM | 58,33% |
| Address EM, all rows | 79,17% |
| Macro Field EM | 59,72% |
| Full Record EM | 16,67% |
| Normalized Edit Similarity | 66,85% |
| Address-present rows / EM | 5 / 0,00% |

Diagnostic mencakup sembilan assigned routes termasuk Unknown Route. Runtime pada host verifikasi sekitar 88 detik untuk 24 images, dengan dua CPU threads; ini bukan hardware-normalized latency benchmark. Per-image latency mengukur processing setelah image decoding; model download/session initialization tidak masuk latency tersebut. Detail filenames, hashes, preprocessing, route counts, dan runtime: [`raw_image_diagnostic.json`](../artifacts/reports/raw_image_diagnostic.json).

**Jangan mengurangkan kedua tabel sebagai improvement/regression:** cohort, OCR recognizer, localization, preprocessing, dan peer access berbeda. Diagnostic 24 images menguji jalur image-to-fields; ia bukan full-dataset evaluation atau independent unseen-identity benchmark. Final ranker telah dilatih pada seluruh labeled MyKad cohort, sehingga raw diagnostic juga tidak menjadi independent generalization test.

## Definisi metrik

Normalisasi menggunakan Unicode NFC, uppercase, whitespace collapse, apostrophe/dash normalization, serta limited separator cleanup. Misalkan normalized ground truth `g`, prediction `p`, dan Levenshtein distance `d`:

| Metrik | Formula |
|---|---|
| Field EM | `1[g == p]` |
| Field CER | `d / max(1, len(g))` |
| Field similarity | `max(0, 1 - d / max(1, len(g), len(p)))` |
| Macro Field EM | Mean EM Name, DOB, Address |
| Full Record EM | Semua tiga fields exact sekaligus |
| Record CER / similarity | Mean ketiga field values |

Global metrics adalah mean atas labeled records. CER dapat melebihi 1, terutama pada short/blank ground truth dengan insertion errors. Ini bukan corpus character-weighted CER. Implementasi acuan: `identity_ocr.metrics` dan `identity_ocr.text`.

## Validation yang menguji pertanyaan berbeda

| Bagian | Protocol | Klaim yang didukung |
|---|---|---|
| Address-format repair | Identity-disjoint split, seed 31 | Component gain pada held-out groups dalam cohort yang tersedia |
| Name-span ranker | Identity-disjoint split, seed 61; holdout dan final-refit models disimpan terpisah | Holdout component result dan reproducible final refit |
| Route/unknown peer consensus | Leave-one-target-out, document-level calibration/validation, known label-derived groups | Manfaat peer evidence ketika group membership diketahui |
| Full research release | Recompute dan exact reference comparison | Artifact/result consistency |
| Raw-image diagnostic | 24 deterministic samples, image-only prediction, labels joined afterward | Working raw backend dan limited development diagnostic |

Peer pool dapat memuat captures dari calibration maupun validation, dan diketahui dari label-derived grouping. Holdout non-regression juga dipakai sebagai release gate. Karena itu hasil akhir bukan untouched test score pada unseen identities.

## Bottleneck dan next experiments

Archived Unknown Route memiliki 147 labeled images dengan Name EM 0%; final peer refinement menaikkan similarity tetapi tidak membuat names exact. Raw-image diagnostic juga memperlihatkan address reconstruction yang lemah. Prioritas berikutnya: reliable card localization, multilingual/layout routing, targeted field recognition, identity-disjoint end-to-end evaluation, dan field-confidence calibration.

## Competition test provenance

100-row official competition predictions dipertahankan sebagai file terpisah dan tidak ditimpa oleh hasil refinement. SHA-256 retained CSV:

```text
d30030f546124d12c6c7e514b8dc702b3631dcf209f8b00a91532400aac60624
```

Arsip tidak memberikan test ground truth atau leaderboard score. Tidak ada competition submission baru yang dilakukan dalam rebuild ini.
