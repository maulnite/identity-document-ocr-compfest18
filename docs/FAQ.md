# FAQ dan batas proyek

### Apakah ini rebuild dari nol?

Implementasi aktif dibangun ulang sebagai installable package dengan CLI, schema checks, model export, dan tests. Algorithms yang masih relevan diadaptasi dari source tim agar urutan research dan retained results tetap dapat ditelusuri. Pretrained OCR networks tidak dilatih dari random initialization.

### Apa yang bisa langsung dijalankan?

Research reproduction dari bundled frozen artifacts, raw-image extraction dari file gambar, model preparation, scoring, original-archive audit, tests, dan curated notebooks. Command lengkap ada di [Reproducibility](REPRODUCIBILITY.md).

### Mengapa ada research reproduction dan raw inference?

Original archive menyimpan hybrid OCR evidence tetapi tidak menyertakan full core/weights untuk mengulang persis raw-image pipeline asal. Package baru memulihkan downstream chain secara exact dan menyediakan image-only backend terpisah yang benar-benar dapat dijalankan. Keduanya diberi label dan evaluation scope yang berbeda.

### Apakah skor 66,77% dihasilkan dari OCR ulang seluruh gambar?

Tidak. Itu skor retained hybrid research release yang direproduksi dari frozen evidence pada 632 labeled rows. Image-only backend diuji pada diagnostic 24 gambar, dengan hasil dan configuration sendiri. Kedua scores tidak mengukur cohort/protocol yang sama.

### Model apa yang sekarang benar-benar tersimpan?

Final-refit dan holdout-validation RandomForest checkpoints berada di `models/`. Pretrained PP-OCRv6 Medium detector/recognizer memiliki explicit filenames, pinned sources, SHA-256, dan binaries pada model release. Original Siamese/SVTRv2 checkpoints yang tidak ada dalam ZIP sumber tetap dinyatakan belum pulih.

### Apakah semua eksperimen sudah diulang?

Lima tahap refinement akhir dijalankan ulang dan diperiksa terhadap retained release. Semua 26 experiments didokumentasikan berurutan, tetapi source-only experiments tidak dipresentasikan sebagai experiment run baru. Status tersedia dalam [experiment journal](../experiments/README.md).

### Mengapa nama eksperimennya berubah?

Nama aktif menyatakan keputusan teknis, misalnya address formatting atau name-span ranking. Chronology tetap mengikuti ZIP asli. Label/path historis dipertahankan dalam `archive/provenance/experiment_sources.csv` dan immutable original materials.

### Apakah inference membaca ground truth atau memilih peer dengan label?

Raw-image inference tidak mengakses ground truth, frozen predictions, atau identity groups. Name ranker menggunakan numeric features dari OCR candidates. Known-group peer consensus hanya berada pada research-reproduction path; scope tersebut tidak disamakan dengan predicted identity linking.

### Apakah trained ranker pernah melihat data evaluation?

Holdout-validation model dilatih pada group-disjoint training subset. Model final direfit pada seluruh 100 labeled MyKad rows untuk mereproduksi released benchmark. Final refit score dan raw diagnostic yang memuat cohort itu bukan independent unseen-identity evaluation. Kedua artifacts disimpan terpisah.

### Mengapa Address EM terlihat tinggi?

Sebagian besar labels memang kosong. Research all-row Address EM 83,70% harus dibaca bersama address-present EM 25,00% pada 112 rows. Raw diagnostic bahkan mencatat 0% address-present EM pada lima address-present samples; address reconstruction masih merupakan bottleneck.

### Apakah OCR confidence berarti field benar?

Belum. OCR confidence mengukur output recognizer, bukan calibrated probability bahwa seluruh field yang dipilih benar. Raw output mencantumkan evidence dan review reasons; hasil tidak otomatis disetujui.

### Apakah ini siap production KYC?

Belum. Proyek mengekstrak informasi; authenticity checks, liveness, independent deployment validation, field-confidence calibration, dan operational monitoring belum dibuktikan. Portfolio ini menunjukkan research-to-code reconstruction dan batas hasil yang terukur.

### Bagaimana membuktikan original files tidak berubah?

Jalankan `identity-ocr audit`. Inventory memuat 896 paths dan SHA-256. Master ZIP serta snapshot lama juga tetap tersedia melalui archive release. [Provenance dan backup](PROVENANCE.md) menjelaskan semua lapisan penyimpanan.

### Mengapa source/dataset besar masih ada di repository?

Pemilik proyek meminta seluruh original materials dipublikasikan untuk pengarsipan sebelum pembersihan server. Active package dan documentation memiliki navigasi tersendiri; raw source archive dipertahankan agar provenance dan recovery tetap tersedia.
