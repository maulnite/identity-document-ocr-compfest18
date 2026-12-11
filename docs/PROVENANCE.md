# Provenance dan penyimpanan privat

Public checkout mempertahankan package/source, chronology, model metadata, numerical learned rankers, serta metrik agregat. **Raw archive, dataset, OCR text, per-person predictions, original notebook payloads dan source PDFs dipindahkan ke backup privat lokal dan dihapus dari rewritten history.**

Path-only inventory dan hashes source tetap berguna untuk menelusuri eksperimen tanpa membagikan nilai identitas:

- [Experiment mapping](../archive/provenance/experiment_sources.csv)
- [Ported algorithms](../archive/provenance/ported_algorithms.json)
- [Private input path mapping](../archive/provenance/inputs.json)
- [Original file inventory](../archive/provenance/archive_inventory.csv)
- [Removed historical paths](privacy/removed_paths.txt)

Paths pada metadata merujuk pada **private archive**, bukan file yang disertakan public checkout. Legacy documentation merupakan catatan historis; instruksi publikasi/download data di dalamnya tidak berlaku untuk distribusi yang sudah disanitasi.

Lokasi backup dan SHA-256 disampaikan kepada pemilik proyek dalam laporan lokal. Tidak ada backup data atau search literals dari ground truth yang dipush. Arsip asli dan output reproduksi tidak dipublikasikan karena berisi data pribadi. `FINAL.PROJECT.DSA.COMPFEST.18.zip`, `reproduction_artifacts.zip`, dan `reproduced_outputs.zip` telah dihapus dari GitHub Releases oleh pemilik proyek. Tag `archive-v1` tetap ada sebagai penanda riwayat yang sudah disanitasi; tag tersebut bukan public dataset download. Riwayat `main` dan kedua tag telah dipublikasikan menggunakan atomic push dengan explicit leases. [Cleanup report](privacy/REPORT.md) mencatat fresh-clone verification.

Original research: tim Ketolak Pacil — Orie Abyan Maulana, Aditya Akbar, Khansa Firyal Adiila. Sanitization tidak menambahkan lisensi atas dataset atau source tim. Pretrained OCR mengikuti upstream terms.
