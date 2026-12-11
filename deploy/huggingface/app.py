"""Hugging Face Space (Gradio SDK, ZeroGPU free tier): OCR backend for the project page.

The project page (GitHub Pages) calls the `/read` endpoint of this Space through the
Gradio JavaScript client. The OCR itself is ONNX Runtime on CPU, so it runs in the
main process and does not use GPU quota. Uploads are handled for one request only and
are not stored or logged.
"""
import os
import subprocess
import sys
from pathlib import Path

import gradio as gr
import spaces
from PIL import Image, ImageOps

REPO = "https://github.com/maulnite/identity-document-ocr-compfest18.git"
SITE = "https://maulnite.github.io/identity-document-ocr-compfest18/"
APP = Path(__file__).resolve().parent / "app_src"

if not (APP / "web" / "server.py").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(APP)], check=True)
os.environ.setdefault("OCR_MODEL_DIR", str(APP / "models" / "ocr"))
sys.path.insert(0, str(APP))

from web import server  # noqa: E402

server._start_loading()  # download SHA-256-checked weights and load models at boot


@spaces.GPU(duration=10)
def _gpu_probe() -> str:
    """ZeroGPU needs one GPU function to exist; the OCR path never calls it."""
    return "ok"


def read(image: Image.Image | None, preprocess: str = "raw") -> dict:
    if image is None:
        raise gr.Error("No image received.")
    picture = ImageOps.exif_transpose(image).convert("RGB")
    try:
        return server.run_ocr(picture, preprocess)
    except server.HTTPException as error:
        raise gr.Error(str(error.detail))


with gr.Blocks(title="Identity Document OCR · API", delete_cache=(300, 300)) as demo:
    gr.Markdown(
        "# Identity Document OCR · backend\n"
        f"This Space runs the OCR for the project page: **[{SITE}]({SITE})**. "
        f"Code: [GitHub]({REPO.removesuffix('.git')}). Please do not upload real identity documents."
    )
    with gr.Row():
        inp = gr.Image(type="pil", label="Document image", sources=["upload"])
        out = gr.JSON(label="Result")
    pre = gr.Radio(["raw", "auto", "gray", "gray_clahe"], value="raw", label="Preprocessing")
    gr.Button("Read document").click(read, [inp, pre], out, api_name="read", concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
