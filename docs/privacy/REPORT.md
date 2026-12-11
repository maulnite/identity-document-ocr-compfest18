# Public-data sanitization — prepared locally

**Status: local rewritten checkout, belum dipublikasikan. Tidak ada force-push atau perubahan GitHub Release.** Remote public masih memiliki data sampai tindakan publikasi dan penanganan Release disetujui secara terpisah.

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

## Release audit — tidak dimutasi

| Release | Asset | Temuan |
|---|---|---|
| archive-v1 | FINAL.PROJECT.DSA.COMPFEST.18.zip | **Berisi data pribadi:** 732 photos, ground truth, nested evidence/notebooks |
| archive-v1 | reproduction_artifacts.zip | **Berisi data pribadi:** predictions/OCR/candidates serta embedded evidence |
| portfolio-models | reproduced_outputs.zip | **Berisi data pribadi:** prediction tables, candidate decisions, raw JSONL evidence |
| portfolio-models | portfolio_models.zip | Tidak ditemukan per-person payload; 2 numeric rankers, 2 pretrained ONNX weights, metadata |
| portfolio-models | recovery_verification.zip | Tidak ditemukan nilai identitas; recovery/test logs dan aggregate metadata |

[Audit detail](release_audit.json) mencatat SHA-256, CRC, nested member inventory, identity-literal detection, dan numeric model storage checks. Master ZIP diperiksa dari existing backup yang SHA-256-nya identik dengan GitHub Release digest. Asset lain diunduh untuk audit. Tidak ada asset dihapus, diganti, atau diupload.

**Force-push saja tidak membersihkan ketiga raw-data Release assets tersebut.** Tugas ini berhenti sebelum remote history rewrite dan perubahan Release, sesuai instruksi pemilik.
