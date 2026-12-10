"""Deterministic text/date normalization preserved from the supplied research code."""
from __future__ import annotations
import re
import unicodedata
from datetime import date
from typing import Any

def output_text(value: Any) -> str:
    value = unicodedata.normalize("NFC", "" if value is None else str(value))
    return re.sub(r"\s+", " ", value).strip()


def metric_text(value: Any) -> str:
    value = unicodedata.normalize("NFC", output_text(value)).upper()
    value = value.replace("’", "'").replace("–", "-").replace("—", "-")
    value = re.sub(r"\s*([,;/.-])\s*", r"\1", value)
    return re.sub(r"\s+", " ", value).strip(" ,")


def comparison_text(value: Any) -> str:
    value = unicodedata.normalize("NFKD", "" if value is None else str(value))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.upper().replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", value).strip()


MONTHS = {month: number for number, names in enumerate([
    ("JAN", "JANUARY"), ("FEB", "FEBRUARY"), ("MAR", "MARCH"), ("APR", "APRIL"), ("MAY",), ("JUN", "JUNE"),
    ("JUL", "JULY"), ("AUG", "AUGUST"), ("SEP", "SEPT", "SEPTEMBER"), ("OCT", "OCTOBER"), ("NOV", "NOVEMBER"), ("DEC", "DECEMBER"),
], 1) for month in names}


MONTH_RE = "|".join(MONTHS)


DATE_PATTERNS = [
    re.compile(r"\b(\d{4})[-/. ](\d{1,2})[-/. ](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4})\b"),
    re.compile(rf"\b(\d{{1,2}})[ .-]+({MONTH_RE})[ .-]+(\d{{4}})\b", re.I),
    re.compile(r"\b(\d{6})\b"), re.compile(r"\b((?:19|20)\d{2})\b"),
]


def normalize_date(value: Any, reference_year: int = 2026) -> str:
    value = comparison_text(value)
    for index, pattern in enumerate(DATE_PATTERNS):
        match = pattern.search(value)
        if not match:
            continue
        try:
            if index == 0:
                year, month, day = map(int, match.groups())
            elif index == 1:
                day, month, year = map(int, match.groups())
            elif index == 2:
                day, month_name, year = match.groups(); day, month, year = int(day), MONTHS[month_name.upper()], int(year)
            elif index == 3:
                digits = match.group(1); year, month, day = int(digits[:2]), int(digits[2:4]), int(digits[4:6]); year = 1900 + year if year > reference_year % 100 else 2000 + year
            else:
                return match.group(1)
            return date(year, month, day).isoformat()
        except (ValueError, KeyError):
            return ""
    return ""


def text(value: Any) -> str:
    return output_text(value)


def compact(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", text(value).upper())


def clean_name(value: Any) -> str:
    value = re.sub(r"[^A-Za-zÀ-ÿ' -]", " ", text(value))
    return output_text(value)


def alpha_text(value: Any) -> bool:
    value = clean_name(value)
    letters = sum(char.isalpha() for char in value)
    digits = sum(char.isdigit() for char in text(value))
    return bool(letters >= 3 and digits == 0 and len(value) <= 80)


def normalize_date_extended(value: Any) -> str:
    """Parse field dates including European DD.MM.YY and compact DDMMYYYY."""
    raw = text(value)
    iso = re.search(r"(?<!\d)(\d{4})[./-](\d{1,2})[./-](\d{1,2})(?!\d)", raw)
    if iso:
        year, month, day = map(int, iso.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return ""
    match = re.search(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})(?!\d)", raw)
    if match:
        day, month, year = map(int, match.groups())
        if year < 100:
            year = 1900 + year if year >= 27 else 2000 + year
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return ""
    month_tokens = {
        "JAN": 1, "ENE": 1, "FEB": 2, "FEV": 2, "MAR": 3, "APR": 4,
        "ABR": 4, "MAY": 5, "MAI": 5, "JUN": 6, "JUL": 7, "AUG": 8,
        "AGO": 8, "SEP": 9, "SET": 9, "OCT": 10, "OKT": 10, "NOV": 11,
        "DEC": 12, "DIC": 12, "DEZ": 12,
    }
    textual = re.search(r"(?<![A-Z0-9])(\d{1,2})\s*([A-Z]{3})\s*(\d{2,4})(?![A-Z0-9])", raw.upper())
    if textual and textual.group(2) in month_tokens:
        day, token, year = textual.groups()
        year = int(year)
        if year < 100:
            year = 1900 + year if year >= 27 else 2000 + year
        try:
            return date(year, month_tokens[token], int(day)).isoformat()
        except ValueError:
            return ""
    for digits in re.findall(r"(?<!\d)(\d{8})(?!\d)", raw):
        day, month, year = int(digits[:2]), int(digits[2:4]), int(digits[4:])
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            continue
    return normalize_date(raw)
