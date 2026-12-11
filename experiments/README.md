> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](../docs/DATASET.md).

# Experiment journal
Urutan berikut mengikuti source eksperimen dalam ZIP asli. Nama eksperimen menjelaskan tujuannya; pemetaan label dan path asli tersedia di [source provenance](../archive/provenance/experiment_sources.csv).
**Status bukti:** `reproduced` = dijalankan ulang melalui package baru; `frozen_inputs` = evidence/checkpoint tersedia dan dipakai; `historical_source` = source tersedia, experiment penuh belum dijalankan ulang.
| Urutan | Eksperimen | Tujuan | Status |
|---:|---|---|---|
| 01 | Hybrid OCR dan identity linking | OCR tiga representasi input dan eksplorasi Siamese linking. | `frozen_inputs` |
| 02 | Visual document linking | DINOv2 sebagai complementary visual identity evidence. | `historical_source` |
| 03 | Face identity evidence | YOLO-face dan ArcFace untuk identity-linking experiments. | `historical_source` |
| 04 | Fuzzy address consensus | Menggabungkan address predictions melalui fuzzy/embedding agreement. | `historical_source` |
| 05 | Address region OCR | Targeted OCR berdasarkan geometri address ROI. | `historical_source` |
| 06 | Weak address-span selection | Pemilihan spans dengan weak supervision. | `historical_source` |
| 07 | Address template audit | Audit template dan residual address errors. | `historical_source` |
| 08 | Supervised address ranking | Supervised candidate ranker untuk MyKad addresses. | `historical_source` |
| 09 | Address format consensus | Normalisasi format berdasarkan candidate agreement. | `historical_source` |
| 10 | Visual evidence guard | Menolak repair yang dukungan OCR-nya lemah. | `historical_source` |
| 11 | Guarded format consensus | Menggabungkan format repair dan evidence guard. | `historical_source` |
| 12 | Targeted address re-OCR | GPU re-recognition pada address candidates. | `historical_source` |
| 13 | Format-only guard | Membatasi perubahan ke spacing/separators. | `historical_source` |
| 14 | Malaysian address re-OCR | Memperluas targeted OCR ke Malaysian address cards. | `historical_source` |
| 15 | Document-layout specialists | Country/layout parsers, field proposals, dan targeted OCR. | `frozen_inputs` |
| 16 | Generic peer consensus | Leave-one-out consensus di dalam known groups/layouts. | `historical_source` |
| 17 | Spanish name components | Component consensus untuk Spanish names. | `historical_source` |
| 18 | Chilean birth-date consensus | Cross-capture DOB consensus untuk Chilean IDs. | `historical_source` |
| 19 | Extended template consensus | Memperluas route-specific peer consensus. | `historical_source` |
| 20 | Permit and Ukraine consensus | Frozen starting checkpoint bagi chain final. | `frozen_inputs` |
| 21 | Latin-name prototype | Eksplorasi pemilihan transliterasi Latin. | `historical_source` |
| 22 | Latin-name selection | Route-specific gate dan non-regression check. | `reproduced` |
| 23 | Address formatting | MyKad alpha-label/house-number separator repair. | `reproduced` |
| 24 | Name-span ranking | RandomForest untuk satu atau dua OCR-line candidates. | `reproduced` |
| 25 | Route peer refinement | Fuzzy leave-one-out name medoids pada dua routes. | `reproduced` |
| 26 | Unknown-layout consensus | Peer name/DOB medoids untuk unknown Generic ID. | `reproduced` |

Tidak semua 26 experiments diklaim sudah diulang. Lima tahap akhir direkonstruksi sebagai chain yang runnable; input awalnya adalah frozen checkpoint dan retained OCR/proposal evidence.

## Pertanyaan yang diuji

1. Apakah evidence OCR dan repeated captures membantu linking/extraction?
2. Apakah address errors berasal dari span, format, atau recognition?
3. Apakah specialist routes mengurangi ambiguitas generic extraction?
4. Apakah refinement memperbaiki calibration subset tanpa regression pada held-out documents?

## Batas validation

Known-group peer consensus tetap merupakan transductive research analysis. Leave-one-out mengecualikan target dari peer vote; ia tidak membuat peer-group membership menjadi hasil prediksi yang independen. Name-ranker component memakai identity-disjoint split, sementara final refit dilatih pada seluruh labeled MyKad rows.

[Stage-by-stage hasil reproduksi](../artifacts/reports/reproduction.json) · [Evaluation](../docs/EVALUATION.md)
