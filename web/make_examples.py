"""Render synthetic specimen documents for the demo.

All personal data is fictional. The passport and ID-card values are the public
ICAO Doc 9303 specimen for the fictional state of Utopia (code UTO); the third
card uses invented values. No dataset photo is read or reproduced.

Usage: python make_examples.py [font_dir]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/Windows/Fonts")
OUT = Path(__file__).resolve().parent / "static" / "examples"
OUT.mkdir(exist_ok=True)


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), size)


SANS, BOLD, MONO = "arial.ttf", "arialbd.ttf", "consola.ttf"


def face(draw, x, y, w, h):
    draw.rounded_rectangle([x, y, x + w, y + h], 10, fill="#d7dbe0")
    cx = x + w // 2
    draw.ellipse([cx - w * .22, y + h * .16, cx + w * .22, y + h * .52], fill="#a9b0b8")
    draw.rounded_rectangle([cx - w * .38, y + h * .58, cx + w * .38, y + h + 30], 60, fill="#a9b0b8")
    draw.rectangle([x, y + h, x + w, y + h + 40], fill="white")


def field(draw, x, y, label, value, size=30):
    draw.text((x, y), label, font=font(SANS, 17), fill="#5b6470")
    draw.text((x, y + 22), value, font=font(BOLD, size), fill="#111")


def passport():
    W, H = 1250, 880
    im = Image.new("RGB", (W, H), "#f4f1ea")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 90], fill="#24425c")
    d.text((40, 24), "PASSPORT  ·  UTOPIA", font=font(BOLD, 36), fill="white")
    d.text((W - 260, 30), "SPECIMEN", font=font(BOLD, 30), fill="#f4f1ea")
    face(d, 50, 140, 300, 380)
    x = 400
    field(d, x, 130, "Type / Code / Passport No.", "P   UTO   L898902C3")
    field(d, x, 205, "Surname", "ERIKSSON")
    field(d, x, 280, "Given names", "ANNA MARIA")
    field(d, x, 355, "Nationality", "UTOPIAN")
    field(d, x, 430, "Date of birth", "12 AUG 1974")
    field(d, x + 420, 430, "Sex", "F")
    field(d, x, 505, "Date of expiry", "15 APR 2012")
    d.text((W - 360, 560), "Fictional ICAO specimen", font=font(SANS, 20), fill="#8a8f96")
    d.rectangle([0, 640, W, H], fill="white")
    mrz = font(MONO, 44)
    d.text((40, 680), "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", font=mrz, fill="#111")
    d.text((40, 760), "L898902C36UTO7408122F1204159ZE184226B<<<<<10", font=mrz, fill="#111")
    return im


def id_card():
    W, H = 1100, 700
    im = Image.new("RGB", (W, H), "#eaf0f4")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 80], fill="#3b5163")
    d.text((36, 20), "IDENTITY CARD  ·  UTOPIA", font=font(BOLD, 32), fill="white")
    d.text((W - 230, 26), "SPECIMEN", font=font(BOLD, 26), fill="#eaf0f4")
    face(d, 40, 115, 240, 290)
    field(d, 320, 110, "Surname", "ERIKSSON")
    field(d, 320, 180, "Given names", "ANNA MARIA")
    field(d, 320, 250, "Date of birth", "12.08.1974")
    field(d, 640, 250, "Document No.", "D23145890")
    d.rectangle([0, 470, W, H], fill="white")
    mrz = font(MONO, 46)
    d.text((40, 495), "I<UTOD231458907<<<<<<<<<<<<<<<", font=mrz, fill="#111")
    d.text((40, 562), "7408122F1204159UTO<<<<<<<<<<<6", font=mrz, fill="#111")
    d.text((40, 629), "ERIKSSON<<ANNA<MARIA<<<<<<<<<<", font=mrz, fill="#111")
    return im


def resident_card():
    W, H = 1100, 690
    im = Image.new("RGB", (W, H), "#eef1ec")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 84], fill="#46594a")
    d.text((36, 22), "RESIDENT CARD  ·  SPECIMEN", font=font(BOLD, 32), fill="white")
    face(d, 40, 120, 250, 300)
    field(d, 330, 115, "Name", "DEWI LESTARI PUTRI")
    field(d, 330, 195, "Date of birth", "03-11-1999")
    field(d, 330, 275, "Address", "JALAN MAWAR 12")
    d.text((330, 335), "KAMPUNG BARU, KOTA CONTOH 40100", font=font(BOLD, 30), fill="#111")
    d.text((40, 600), "All data on this card is invented for demonstration.", font=font(SANS, 22), fill="#7b847c")
    return im


def as_phone_photo(card, angle=-6, bg="#7a6a58"):
    """Place a card on a table-like background with a slight tilt and blur."""
    W, H = card.size
    canvas = Image.new("RGB", (int(W * 1.35), int(H * 1.5)), bg)
    shadow = Image.new("RGBA", card.size, (0, 0, 0, 90))
    rot = card.convert("RGBA").rotate(angle, expand=True, resample=Image.BICUBIC)
    sh = shadow.rotate(angle, expand=True)
    ox, oy = (canvas.width - rot.width) // 2, (canvas.height - rot.height) // 2
    canvas.paste(sh, (ox + 14, oy + 18), sh)
    canvas.paste(rot, (ox, oy), rot)
    return canvas.filter(ImageFilter.GaussianBlur(0.8))


passport().save(OUT / "passport_specimen.png")
as_phone_photo(id_card()).save(OUT / "id_card_photo.jpg", quality=88)
resident_card().save(OUT / "resident_card_specimen.png")
print("wrote", sorted(p.name for p in OUT.iterdir()))
