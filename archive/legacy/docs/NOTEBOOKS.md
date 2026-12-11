# Notebook guide setelah sanitization

Original executed notebooks, embedded ZIP dan visual identity examples hanya tersedia pada authorized private backups. Arsip asli serta output reproduksi tidak dipublikasikan karena berisi data pribadi; raw Release assets telah dihapus pemilik.

Public notebooks sekarang:

- [Project overview](../../../notebooks/01_project_overview.ipynb): konteks, metrik agregat, dan specimen illustrations.
- [Experiment journal](../../../notebooks/02_experiment_journal.ipynb): chronology serta availability check untuk private evidence.
- [Image inference](../../../notebooks/03_image_inference.ipynb): optional local image dan ignored private prediction output.

Tracked copies tanpa outputs, execution counts, attachments, atau widget state. Runner aktif menyimpan executed copies hanya di `artifacts/runs/notebooks/`; sebelum commit gunakan `scripts/sanitize_notebooks.py`. Legacy notebooks yang dahulu berisi per-person evidence tidak dipertahankan dalam rewritten history.

[Dataset setup](../../../docs/DATASET.md) · [Reproducibility](../../../docs/REPRODUCIBILITY.md) · [Publication report](../../../docs/privacy/REPORT.md).
