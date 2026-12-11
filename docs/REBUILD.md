> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](DATASET.md).

# Catatan rebuild portofolio

## Masalah pada layout sebelumnya

Repository sebelumnya berorientasi pada pengarsipan: banyak source scripts saling mengimpor secara dinamis, main notebook memulihkan embedded evidence, dan portable core hanya menyediakan downstream compatibility. Checkpoint model yang disebut source tidak seluruhnya tersedia. Itu cukup untuk memeriksa hasil lama, tetapi belum menjadi entry point yang jelas untuk pengguna baru.

## Perubahan implementasi

1. Membuat `src/identity_ocr/` sebagai package aktif dengan entry point `identity-ocr`.
2. Mengadaptasi normalization, field scoring, candidate generation, template parsers, dan peer algorithms sebagai fungsi dengan inputs eksplisit.
3. Menghapus keperluan legacy import chain dan dummy GPU modules dari runtime aktif.
4. Mereproduksi lima tahap akhir dan memeriksa exact parity terhadap retained final table.
5. Melatih serta mengekspor final dan holdout name-ranker models, dengan metadata serta load verification.
6. Menambahkan raw-image inference berbasis pretrained PP-OCRv6, model checksums, validated config, OCR evidence, dan review reasons.
7. Menjalankan raw diagnostic 24 gambar tanpa frozen prediction lookup.
8. Menambahkan tests untuk parity, metrics, data boundaries, peer self-exclusion, split, CSV quoting, MRZ checks, dan config errors.
9. Menyusun 26 experiments secara kronologis dengan nama tujuan, serta status evidence yang eksplisit.
10. Mengganti notebook submission sebagai entry point dengan curated notebooks yang memakai package aktif. Setelah sanitization, tracked notebooks disimpan tanpa output; executed copies tetap lokal.

## Yang dipertahankan

Source provenance, urutan eksperimen, dan metrik agregat dipertahankan public. Original files dan competition predictions dipertahankan hanya pada backup privat lokal. Algorithms tidak diklaim sebagai research baru hanya karena di-refactor. Pretrained OCR tidak diklaim dilatih ulang.

## Yang belum menjadi hasil baru

Full end-to-end evaluation pada seluruh raw images, independent unseen-identity test, original Siamese training, original SVTRv2 hybrid rerun, DINOv2/face experiment reruns, serta production KYC validation belum dilakukan. Ini ditulis sebagai batas yang dapat diperiksa, bukan diisi dengan inferred scores.

## Bukti pemeriksaan

- [`reproduction.json`](../artifacts/reports/reproduction.json): config, source/input fingerprints, stage metrics, reference checks.
- [`raw_image_diagnostic.json`](../artifacts/reports/raw_image_diagnostic.json): exact 24-image cohort, model hashes, result metrics, routes, dan runtime.
- [`verification.json`](../artifacts/reports/verification.json): checks yang dijalankan untuk rebuild.
- [`models/`](../models/): checkpoint binaries dan model metadata.
- [CI template](../automation/github-actions-checks.yml): package tests dan original-archive audit. Belum aktif karena akses publikasi GitHub tidak memiliki scope `workflow`; hasil tests yang dilaporkan berasal dari local run.

## Verifikasi historis dan sanitization

Verifikasi pemulihan lama dipertahankan hanya sebagai metadata historis. Untuk audit riwayat bersih, sample tersensor, pytest dan status remote/Release terbaru, lihat [cleanup report](privacy/REPORT.md). Raw recovery logs tidak menjadi public setup dependency.
