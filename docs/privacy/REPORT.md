# Public-data sanitization — published

**Status: sanitized history telah dipublikasikan.** Atomic push dengan explicit `--force-with-lease` berhasil untuk `main`, `archive-v1`, dan `portfolio-models`. Ketiga raw-data Release assets telah dihapus oleh pemilik proyek dan ketiadaannya diperiksa melalui GitHub API. Tidak ada Release asset yang dihapus atau diupload oleh agent dalam langkah publikasi ini.

## Backup dan inventaris

Sebelum filter, mirror seluruh refs dan salinan dataset/workspace disimpan di backup privat di luar working copy, dengan per-file SHA-256 manifests serta portable all-refs bundle. Tidak ada backup yang diupload.

Seluruh enam commits dan semua refs/tags diaudit. [Daftar 907 path](removed_paths.txt) dan [reasons](inventory.json) mencatat quarantine seluruh original source archive, historical notebook payloads, dan dua legacy backup reports. Tiga curated notebooks diperkenalkan kembali sebagai versi tanpa output setelah filter. Seluruh prediction/OCR/candidate tables, 732 document photos, ground-truth CSV/XLSX, PDFs, compiled files dan nested ZIPs dalam original archive dikeluarkan dari public history.

Metrik agregat, source code tanpa literal identitas, model metadata, numeric name-ranker checkpoints, dan path-only provenance tetap tersedia. Private original archive tidak disertakan; expected paths dijelaskan di [Dataset](../DATASET.md).

## Implementasi dan pengujian

- `git filter-repo --invert-paths --paths-from-file ...` dijalankan pada fresh clone terpisah.
- Private data paths diabaikan Git; historical forced unignore dihapus.
- Dataset-dependent commands memberikan JSON `status: skipped` sebelum membuat run output jika input privat tidak ada.
- Unit tests memakai synthetic fixtures; private-data integration skip dengan pesan local setup.
- Tracked notebooks tanpa outputs/execution counts/attachments/widget state; runner hanya menulis executed copies ke ignored directory.
- Tiga public samples adalah ilustrasi SPECIMEN SVG sintetis dengan blok solid, tanpa foto/data asli atau ground truth.

Pytest sanitization: **15 passed, 1 skipped**. Tiga curated notebooks berhasil dijalankan tanpa dataset (9 code cells); executed copies tidak ditrack. Hasil historis research tidak diklaim sebagai run baru.

## Release audit historis dan status sekarang

| Release | Asset | Temuan |
|---|---|---|
| archive-v1 | FINAL.PROJECT.DSA.COMPFEST.18.zip | **Dihapus pemilik:** berisi photos, ground truth dan nested evidence/notebooks |
| archive-v1 | reproduction_artifacts.zip | **Dihapus pemilik:** berisi predictions/OCR/candidates dan embedded evidence |
| portfolio-models | reproduced_outputs.zip | **Dihapus pemilik:** berisi prediction tables, candidate decisions dan raw JSONL evidence |
| portfolio-models | portfolio_models.zip | Tidak ditemukan per-person payload; 2 numeric rankers, 2 pretrained ONNX weights, metadata |
| portfolio-models | recovery_verification.zip | Tidak ditemukan nilai identitas; recovery/test logs dan aggregate metadata |

[Audit detail](release_audit.json) mencatat SHA-256, CRC, nested member inventory, identity-literal detection, dan numeric model storage checks. Master ZIP diperiksa dari existing backup yang SHA-256-nya identik dengan GitHub Release digest. Asset lain diunduh untuk audit. Audit awal tidak mengubah assets. Sebelum publikasi sanitized history, pemilik menghapus ketiga asset sensitif; remaining model-only/log assets tetap tersedia. Checksums lama hanyalah metadata historis.

Arsip asli dan output reproduksi **tidak dipublikasikan karena berisi data pribadi**. Tag `archive-v1` tetap menjadi penanda sanitized history, bukan dataset download. Private recovery memakai backup lokal yang berhak diakses.

## Riwayat baru: hasil verification

Pada seluruh rewritten refs: `git log --all` untuk 904 paths yang tidak dipertahankan menghasilkan **0 match**. Tiga notebook aktif hanya mempunyai versi baru tanpa output. Literal `git grep` atas 20 nama dari ground truth dan 20 nomor identitas dari retained OCR menghasilkan **0 match**; positive control pada original history menemukan 92 file-version matches.

Scan tambahan melakukan Unicode/whitespace normalization pada 129 nama, 105 alamat, dan 179 nomor identitas (413 pola), termasuk JSON-decoded notebook strings dan commit messages: **0 match**. Ground-truth CSV tidak mempunyai kolom nomor identitas; pola nomor diambil hanya dari OCR text privat, bukan geometry/confidence numbers. Literal pribadi tidak ditulis ke public report.

Tidak ada JPG/JPEG, raw Parquet/XLSX/PDF/ZIP, compiled Python, raw JSONL, atau path `original_project/` pada rewritten reachable history. Kedua learned rankers diperiksa sebagai numeric-feature models. Lihat [verification.json](verification.json).

## Verifikasi setelah publikasi

`git ls-remote` cocok dengan local refs setelah atomic push. Full clone baru dari GitHub diperiksa pada seluruh reachable history: tidak ada path dataset/original archive; 40 literal nama/nomor dan 413 normalized identity patterns menghasilkan **0 match**. Pytest pada fresh clone: **15 passed, 1 skipped** (private-data integration). Dependencies memakai isolated environment yang tersedia; source dan data inventory diperiksa dari remote checkout baru.

Remote `origin` telah dihapus dari tiga old worktrees yang masih mempunyai unsanitized history. Old worktrees/backup mirror tidak boleh dipakai untuk publikasi; gunakan sanitized checkout atau clone baru. Lihat [publication verification](publication_verification.json). Dokumen ini diperbarui lewat normal commit/push setelah history rewrite, tanpa force tambahan.
