# FAQ

## Mengapa dataset tidak ada?

Dokumen identitas dan ground truth berisi data pribadi. Gambar, nama, tanggal lahir, alamat, nomor identitas, OCR/prediction tables, dan notebook outputs personal tidak didistribusikan public. [Dataset](DATASET.md) menjelaskan local setup untuk pemilik data yang berhak.

## Apakah proyek masih bisa dijalankan?

Ya. Unit tests, aggregate analysis, CLI, dan model loading tersedia tanpa dataset. Single-image inference menerima gambar lokal yang berhak diproses. Reproduction/raw benchmark perlu private inputs; jika belum ada, command dan integration test skip dengan pesan jelas.

## Apakah notebook sudah dijalankan?

Ada hasil eksekusi historis, tetapi notebook public sekarang sengaja tanpa output untuk mencegah bocornya identitas. Notebook runner menyimpan executed copies ke ignored local directory. `scripts/sanitize_notebooks.py` membersihkan outputs, execution counts, attachments, dan metadata.

## Apakah tiga sample gambar aman?

Ketiganya adalah SVG SPECIMEN sintetis. Semua area personal merupakan blok solid; tidak ada foto/identitas asli yang tersembunyi dan tidak ada ground truth. Samples bukan evaluation cohort.

## Apakah model tersimpan?

Final dan holdout MyKad name-ranker checkpoints tersedia, memakai geometry/confidence/text-shape features. Pretrained PP-OCRv6 weights dapat disiapkan melalui CLI. Original Siamese/SVTRv2 checkpoints tidak tersedia. Lihat [Models](MODELS.md).

## Apakah seluruh eksperimen dilatih ulang?

Tidak. Lima tahap akhir pernah direproduksi dari frozen private evidence. Urutan 26 experiments dipertahankan; source-only dan reproduced status dibedakan. Sanitization tidak melakukan training ulang.

## Bolehkah mengambil dataset dari Release lama?

Arsip asli dan output reproduksi tidak dipublikasikan karena berisi data pribadi. `FINAL.PROJECT.DSA.COMPFEST.18.zip`, `reproduction_artifacts.zip`, dan `reproduced_outputs.zip` telah dihapus dari GitHub Releases oleh pemilik proyek. Tag `archive-v1` tetap ada sebagai penanda riwayat yang sudah disanitasi; tag tersebut bukan public dataset download. Gunakan hanya backup privat yang berhak diakses; jangan memakai working copy dengan riwayat lama untuk push. Lihat [cleanup report](privacy/REPORT.md).

## Apakah skor research sama dengan raw-image performance?

Tidak. Research memakai frozen hybrid evidence serta known label-derived peer groups; raw-image diagnostic memakai PP-OCRv6 dengan cohort/protocol berbeda. Kedua angka tidak langsung menunjukkan improvement/regression. [Evaluation](EVALUATION.md) menjelaskan leakage boundary dan address-present metrics.
