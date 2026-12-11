> **Distribusi public:** dataset, frozen per-image evidence, dan notebook outputs personal tidak disertakan. Angka/verification lama adalah historical aggregate evidence; jalur yang membutuhkan data privat skip jika input lokal belum tersedia. Lihat [Dataset](DATASET.md).

# Project brief

## Masalah yang diselesaikan

Foto dokumen identitas memuat Name, Date of Birth, dan Address dalam layout, script, dan kondisi capture yang berbeda. OCR mengenali tulisan; structured extraction masih harus menentukan teks mana yang merupakan nama, tanggal lahir, atau alamat.

Proyek tim **Ketolak Pacil** untuk **Data Science Academy COMPFEST 18** mengeksplorasi quality-aware preprocessing, hybrid OCR, specialist parsing, dan repeated-capture evidence. Tujuan bisnisnya adalah mendukung pengisian data identitas dan selective human review dalam workflow KYC.

## Dua jalur implementasi yang tersedia

| Jalur | Input | Yang dikerjakan | Output |
|---|---|---|---|
| Research reproduction | Frozen checkpoint, OCR lines, field proposals, known groups | Mereproduksi lima tahap refinement dan melatih ulang name ranker | Predictions, metrics, validation, model checkpoints, run manifest |
| Image-only inference | Satu file gambar dan model weights | Preprocessing, pretrained OCR, route parsing, optional name ranking | Tiga fields, OCR evidence, geometry, route, review reasons |

Research reproduction mempertahankan archived hybrid OCR evidence. Image-only inference menggunakan pretrained **PP-OCRv6 Medium detector dan recognizer**, karena original SVTRv2 runtime/core tidak tersedia lengkap. Hasil kedua jalur memiliki scope berbeda.

Pemilihan backend baru juga konsisten dengan exploratory evidence dari ablation asal: PP-OCRv6 end-to-end memiliki identity-pair AUC 0,9782, sementara hybrid 0,9357 pada raw rectified protocol tersebut. Angka ablation adalah retained historical diagnostic, bukan field-accuracy benchmark atau alasan untuk mengklaim score baru lebih tinggi. Rebuild tetap mengevaluasi jalur image-only secara terpisah.

## Kontribusi implementasi rebuild

- Memisahkan algorithms menjadi package yang dapat di-install dan CLI dengan input/output eksplisit.
- Menghilangkan dependency chain ke scripts historis serta dummy OCR modules.
- Menyimpan final-refit dan holdout-validation RandomForest models beserta SHA-256 dan feature schema.
- Menyediakan raw-image inference yang diuji langsung dari gambar.
- Menguji reference parity, data boundaries, peer self-exclusion, model reload, CSV quoting, dan MRZ checks.
- Menyusun ulang 26 eksperimen sesuai urutan arsip dengan nama yang menyatakan tujuan.
- Mempertahankan original materials dan mencatat perbedaan historical evidence dengan pengukuran baru.

## Penggunaan dan batas bisnis

Output berguna sebagai suggested data entry dengan evidence untuk reviewer. Sistem ini belum mengukur operational ROI, belum memverifikasi keaslian dokumen atau liveness, dan belum memiliki field-confidence calibration untuk auto-approval. Raw baseline menandai hasil untuk review; OCR confidence tidak diperlakukan sebagai probabilitas kebenaran seluruh field.

Business recommendations meliputi image-quality gate/guided retake, route assistance dengan country/document type ketika ambigu, field-level monitoring, serta review untuk hasil yang lemah atau bertentangan. Dampak waktu/biaya bisnis belum diukur pada deployment nyata.

## Credits

Proyek research awal: **Orie Abyan Maulana, Aditya Akbar, dan Khansa Firyal Adiila**. Pure algorithms dari original source diadaptasi dengan provenance yang eksplisit. Repository belum menetapkan lisensi baru untuk source tim atau dataset; pretrained assets mengikuti upstream license masing-masing.
