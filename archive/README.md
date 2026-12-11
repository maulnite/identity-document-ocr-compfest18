# Legacy source dan provenance

Folder ini menyimpan source terdahulu, metrik agregat, serta path-only/hash metadata. Runtime aktif berada di `src/identity_ocr/`.

- `provenance/experiment_sources.csv`: chronology dan source hashes.
- `provenance/inputs.json`: expected **private** frozen input paths.
- `provenance/ported_algorithms.json`: pemetaan pure algorithms.
- `provenance/archive_inventory.csv`: original file inventory tanpa isi data.
- `legacy/`: historical code/docs dan aggregate results.

Original dataset, PDFs, ZIPs, per-image tables, serta notebook payloads **tidak disertakan** dalam public checkout. Legacy instructions yang menyebut public raw archives atau notebooks dengan embedded evidence sudah tidak berlaku; gunakan README utama dan `docs/DATASET.md`.
