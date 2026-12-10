# Source archive dan provenance

Folder ini menyimpan source terdahulu dan metadata pelacakan. Implementasi aktif berada di [`src/identity_ocr/`](../src/identity_ocr/); gunakan CLI dan panduan di README utama untuk menjalankan proyek.

- [`provenance/experiment_sources.csv`](provenance/experiment_sources.csv): urutan eksperimen, label asli, path source, dan SHA-256.
- [`provenance/inputs.json`](provenance/inputs.json): pemetaan nama input aktif ke artifacts pada original bundle.
- [`provenance/ported_algorithms.json`](provenance/ported_algorithms.json): pure functions yang diadaptasi dari source tim.
- [`provenance/archive_inventory.csv`](provenance/archive_inventory.csv): inventaris 896 original files.
- [`legacy/`](legacy/): previous scripts, notebook submissions, documentation, dan aggregate results. Isinya merupakan snapshot historis; path dan instruksi di dalamnya mengikuti layout lama.

Original dataset, PDF, source ZIPs, serta frozen results tetap tersedia byte-identical di [`original_project/`](../original_project/). Release [`archive-v1`](https://github.com/maulnite/identity-document-ocr-compfest18/releases/tag/archive-v1) mempertahankan master ZIP dan snapshot sebelum rebuild. Label lama muncul hanya pada provenance dan original source; experiment journal aktif menggunakan nama tujuan eksperimen.
