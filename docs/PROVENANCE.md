# Provenance, backup, dan hak penggunaan

## Original evidence

`original_project/` menyimpan **896 files**, total **407.964.518 bytes**, byte-identical dengan hasil ekstraksi ZIP sumber beserta nested archives. File inventory berada di [`archive/provenance/archive_inventory.csv`](../archive/provenance/archive_inventory.csv).

```bash
identity-ocr audit
```

Master ZIP asli dan initial reproduction snapshot dipertahankan pada [archive release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/archive-v1). Original ZIP telah diunduh ulang dan diverifikasi SHA-256 dalam pengarsipan awal. Original files tetap menjadi immutable source; active run tidak menulis ke directory tersebut.

## Algorithms dan chronology

- [`experiment_sources.csv`](../archive/provenance/experiment_sources.csv): 26 experiments, urutan/label source asli, path, dan SHA-256.
- [`ported_algorithms.json`](../archive/provenance/ported_algorithms.json): pure algorithms yang diadaptasi ke package.
- [`inputs.json`](../archive/provenance/inputs.json): nama input aktif dan original frozen artifact paths.
- [`archive/legacy/`](../archive/legacy/): previous implementation, executed submissions, docs, dan reports.

Nama eksperimen aktif menggunakan tujuan teknis. Original filenames/labels tidak diubah dalam evidence archive. Original broad workspace cleanup report dan cache/model references tidak dianggap bukti bahwa semua assets itu disertakan dalam ZIP.

## Rebuilt artifacts

`artifacts/reports/` mencatat aggregate results, run/source/input fingerprints, dataset audit, raw diagnostic, dan verification. Models memiliki SHA-256 dan metadata. Binaries pretrained OCR disimpan pada [model release](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/portfolio-models); checksum manifest tersedia di `models/release_manifest.json`.

Generated per-image evidence dan full prediction tables berada di `artifacts/runs/` selama local run. Model/reproduction Release snapshot menyediakan hasil run lengkap yang dipublikasikan saat rebuild. Default commands tidak membaca direktori training lama atau cache server lain.

## Credits dan publication

Original research: tim Ketolak Pacil — Orie Abyan Maulana, Aditya Akbar, Khansa Firyal Adiila. Source tim diadaptasi dengan provenance; pretrained OCR berasal dari upstream projects. Repository tidak menambahkan lisensi baru atas nama tim, dataset, slide, logo, atau third-party assets.

Raw identity examples, labels, per-person predictions, dan executed original notebooks dipublikasikan sesuai keputusan pemilik proyek pada pengarsipan awal. Rebuild mempertahankan keputusan publikasi tersebut. Credentials, authentication configuration, dan virtual environments tidak menjadi backup artifacts.

## Batas backup

Backup lengkap mencakup isi ZIP yang diberikan dan artifacts rebuild yang dipublikasikan. Model/core yang tidak pernah masuk source ZIP tidak otomatis menjadi tersedia. Model cards menyebut dengan jelas original checkpoints yang belum pulih serta pretrained/learned artifacts yang benar-benar disimpan sekarang.

## Verifikasi pemulihan dari GitHub

Checkout baru dari remote lolos 10 tests dan audit seluruh 896 original files, dengan dependencies pada isolated environment yang sudah tersedia. Kedua ZIP Release diunduh ulang; SHA-256, CRC dan checksum setiap member diperiksa. Final/holdout rankers dimuat dari hasil ekstraksi, lalu raw-image inference berhasil dengan network connections diblokir. Ini memverifikasi pemulihan model tanpa cache awal.

Lihat [remote verification report](../artifacts/reports/remote_verification.json) dan [recovery logs](https://github.com/maulnite/identity-document-ocr-compfest18/releases/download/portfolio-models/recovery_verification.zip). Pengujian ini dijalankan lokal terhadap remote checkout; GitHub Actions tetap berupa template.
