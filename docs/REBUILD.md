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
10. Mengganti notebook submission sebagai entry point dengan curated notebooks yang memakai package aktif dan menyertakan executed outputs.

## Yang dipertahankan

Original files, source provenance, urutan eksperimen, archived metrics, dan competition output tetap dipertahankan. Algorithms tidak diklaim sebagai research baru hanya karena di-refactor. Pretrained OCR tidak diklaim dilatih ulang.

## Yang belum menjadi hasil baru

Full end-to-end evaluation pada seluruh raw images, independent unseen-identity test, original Siamese training, original SVTRv2 hybrid rerun, DINOv2/face experiment reruns, serta production KYC validation belum dilakukan. Ini ditulis sebagai batas yang dapat diperiksa, bukan diisi dengan inferred scores.

## Bukti pemeriksaan

- [`reproduction.json`](../artifacts/reports/reproduction.json): config, source/input fingerprints, stage metrics, reference checks.
- [`raw_image_diagnostic.json`](../artifacts/reports/raw_image_diagnostic.json): exact 24-image cohort, model hashes, result metrics, routes, dan runtime.
- [`verification.json`](../artifacts/reports/verification.json): checks yang dijalankan untuk rebuild.
- [`models/`](../models/): checkpoint binaries dan model metadata.
- [CI template](../automation/github-actions-checks.yml): package tests dan original-archive audit. Belum aktif karena akses publikasi GitHub tidak memiliki scope `workflow`; hasil tests yang dilaporkan berasal dari local run.

## Verifikasi pemulihan dari GitHub

Checkout baru dari remote lolos 10 tests dan audit seluruh 896 original files, dengan dependencies pada isolated environment yang sudah tersedia. Kedua ZIP Release diunduh ulang; SHA-256, CRC dan checksum setiap member diperiksa. Final/holdout rankers dimuat dari hasil ekstraksi, lalu raw-image inference berhasil dengan network connections diblokir. Ini memverifikasi pemulihan model tanpa cache awal.

Lihat [remote verification report](../artifacts/reports/remote_verification.json) dan [recovery logs](https://github.com/maulnite/identity-document-ocr-compfest18/releases/download/portfolio-models/recovery_verification.zip). Pengujian ini dijalankan lokal terhadap remote checkout; GitHub Actions tetap berupa template.
