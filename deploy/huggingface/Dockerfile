# Hugging Face Space (Docker SDK): project page + live OCR in one app.
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    OCR_MODEL_DIR=/home/user/models/ocr PYTHONUNBUFFERED=1
WORKDIR /home/user

# The whole app lives in the GitHub repository; the Space only builds and runs it.
ARG REPO=https://github.com/maulnite/identity-document-ocr-compfest18.git
ARG REF=main
RUN git clone --depth 1 --branch $REF $REPO app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user -e ".[ocr]" -r web/requirements.txt

# Download and SHA-256-check the PP-OCRv6 weights at build time, so visitors never wait for it.
RUN identity-ocr prepare-models --model-dir $OCR_MODEL_DIR --ocr-size medium

EXPOSE 7860
CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "7860"]
