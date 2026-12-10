"""Conservative ICAO-style TD3/TD1 parsing with DOB check-digit validation."""
from __future__ import annotations

import re

from .text import normalize_date, output_text


def check_digit(value: str) -> str:
    weights = [7, 3, 1]
    def number(char: str) -> int:
        if char == "<":
            return 0
        if char.isdigit():
            return int(char)
        return ord(char) - ord("A") + 10
    return str(sum(number(char) * weights[index % 3] for index, char in enumerate(value)) % 10)


def parse_mrz(items: list[dict]) -> dict | None:
    lines = [(index, re.sub(r"[^A-Z0-9<]", "", item.get("text", "").upper())) for index, item in enumerate(items)]
    lines = [(index, text) for index, text in lines if len(text) >= 28 and "<" in text]
    for position, (index, text) in enumerate(lines):
        name_part, birth, birth_digit, evidence = "", "", "", []
        if text.startswith("P<") and len(text) == 44 and position + 1 < len(lines):
            next_index, second = lines[position + 1]
            if len(second) == 44:
                name_part, birth, birth_digit = text[5:], second[13:19], second[19]
                evidence = [index, next_index]
        elif len(text) == 30 and text[0] in "IAC" and position + 2 < len(lines):
            second_index, second = lines[position + 1]
            third_index, third = lines[position + 2]
            if len(second) == 30 and len(third) == 30:
                name_part, birth, birth_digit = third, second[:6], second[6]
                evidence = [index, second_index, third_index]
        if not name_part or not birth.isdigit() or check_digit(birth) != birth_digit:
            continue
        parts = name_part.split("<<", 1)
        surname = parts[0].replace("<", " ")
        given = parts[1].replace("<", " ") if len(parts) > 1 else ""
        date = normalize_date(birth)
        if not date or len(date) != 10:
            continue
        return {"name": output_text(f"{given} {surname}"), "birth_date": date, "address": "", "evidence_ids": evidence, "dob_checksum_valid": True}
    return None
