---
title: Identity Document OCR
emoji: 🪪
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Read name, birth date and address from ID documents
---

# Identity Document OCR

Project page and live demo for [maulnite/identity-document-ocr-compfest18](https://github.com/maulnite/identity-document-ocr-compfest18)
(Data Science Academy COMPFEST 18, team Ketolak Pacil).

This Space only holds the `Dockerfile`. The build clones the GitHub repository, installs the package,
downloads the SHA-256-pinned PP-OCRv6 weights and serves `web/server.py`. To publish a change: push to
GitHub, then use **Settings → Factory rebuild** on this Space.

Uploads are processed for one request and not stored or logged. The examples are synthetic
(ICAO Doc 9303 "Utopia" specimen data and one invented card). Please do not upload real identity documents.
