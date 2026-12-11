---
title: Identity Document OCR
emoji: 🪪
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Read name, birth date and address from ID documents
---

# Identity Document OCR · backend

OCR backend for the project page at https://maulnite.github.io/identity-document-ocr-compfest18/
(Data Science Academy COMPFEST 18, team Ketolak Pacil). Code: https://github.com/maulnite/identity-document-ocr-compfest18

`app.py` clones the GitHub repository on start, downloads the SHA-256-pinned PP-OCRv6 weights and exposes
`/read` (image + preprocessing → fields, review reasons and text boxes). The page calls it with the Gradio
JavaScript client. OCR runs on CPU with ONNX Runtime; the ZeroGPU GPU is not used.

To publish a code change: push to GitHub, then **Settings → Restart Space** here.

Uploads are processed for one request and not stored or logged. Please do not upload real identity documents.
