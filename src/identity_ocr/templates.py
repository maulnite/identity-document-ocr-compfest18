"""Country/layout-specific parsing from OCR lines, independent of labels or peers."""
from __future__ import annotations
import re
from typing import Any
from .text import output_text, compact, clean_name, alpha_text, normalize_date_extended

text = output_text
GENERIC = "GENERIC_ID"
MRZ = "MRZ_DOCUMENT"

def lines_from_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"ordinal": ordinal, "text": text(item.get("text", ""))} for ordinal, item in enumerate(items)]


def numbered_value(lines: list[dict[str, Any]], number: str) -> tuple[str, list[int]]:
    """Read an EU driving-licence numbered value, possibly on the next line."""
    # Detectors often merge the numbered label and its value (``2Anne`` or
    # ``328.02.64``) into one text line.  Accept that compact form as well as
    # the conventional ``2. Anne`` spelling; field-specific validation below
    # still rejects a non-name/non-date result.
    pattern = re.compile(rf"^\s*{re.escape(number)}\s*\.?\s*(.*)$", re.I)
    for position, line in enumerate(lines):
        match = pattern.match(line["text"])
        if not match:
            continue
        value = output_text(match.group(1).strip(" .:-"))
        if value:
            return value, [int(line["ordinal"])]
        for successor in lines[position + 1: position + 3]:
            successor_text = text(successor["text"])
            if successor_text:
                return successor_text, [int(successor["ordinal"])]
    return "", []


def next_text_after(lines: list[dict[str, Any]], token: str) -> tuple[str, list[int]]:
    token = compact(token)
    for position, line in enumerate(lines):
        if token not in compact(line["text"]):
            continue
        for successor in lines[position + 1: position + 4]:
            candidate = clean_name(successor["text"])
            candidate_key = compact(candidate)
            if alpha_text(candidate) and not any(bad in candidate_key for bad in ("DATE", "BIRTH", "NAMES", "SURNAME", "NATIONAL", "REPUBLIC", "IDENTITY", "CARD")):
                return candidate, [int(successor["ordinal"])]
    return "", []


def first_date(lines: list[dict[str, Any]], anchor: str | None = None) -> tuple[str, list[int]]:
    anchor_key = compact(anchor) if anchor else ""
    for position, line in enumerate(lines):
        if anchor_key and anchor_key not in compact(line["text"]):
            continue
        options = lines[position: position + 4] if anchor_key else [line]
        for option in options:
            value = normalize_date_extended(option["text"])
            if value:
                return value, [int(option["ordinal"])]
    return "", []


def person_value_lines(lines: list[dict[str, Any]], banned_tokens: tuple[str, ...]) -> list[tuple[str, int]]:
    """Return plausible multi-word personal-name lines, in document order."""
    values: list[tuple[str, int]] = []
    for line in lines:
        value = clean_name(line["text"])
        key = compact(value)
        words = value.split()
        if not (alpha_text(value) and 2 <= len(words) <= 5):
            continue
        if any(token in key for token in banned_tokens):
            continue
        values.append((value, int(line["ordinal"])))
    return values


def template_name(items: list[dict[str, Any]], family: str) -> str:
    if family == MRZ:
        return "MRZ_ICAO"
    joined = "\n".join(text(item.get("text", "")).upper() for item in items)
    if re.search(r"PRAWO|VOZACKA|FUHRER|FOHRER|AJOKORT|KORKORT|FORERKORT|DRIVING\s+LICEN[CS]E", joined):
        return "EU_DRIVING_LICENSE"
    if re.search(r"CARTAO\s+DE\s+CIDAD|CITIZEN\s+CARD", joined):
        return "PORTUGAL_CITIZEN_CARD"
    if re.search(r"\u6e2f\u6fb3\u5c45\u6c11|TRAVEL\s*TO\s*THE\s*MAINLAND", joined):
        return "HK_MAINLAND_PERMIT"
    if re.search(r"UKRAINE|YKPAIHA", joined):
        return "UKRAINE_PASSPORT"
    if re.search(r"CESKA|CZECH REPUBLIC|OBCANSKY", joined):
        return "CZECH_ID"
    if "TURKIYE" in joined:
        return "TURKEY_ID"
    if re.search(r"CHILE|CEDULA", joined):
        return "CHILE_ID"
    if re.search(r"ESPANA|DOCUMENTO NACIONAL", joined):
        return "SPAIN_ID"
    return "OTHER_GENERIC"


def parse_generic_template(items: list[dict[str, Any]]) -> dict[str, Any]:
    lines = lines_from_items(items)
    joined = "\n".join(line["text"].upper() for line in lines)
    template = template_name(items, GENERIC)
    result = {"template": template, "name": "", "birth_date": "", "name_ids": [], "dob_ids": []}
    if template == "EU_DRIVING_LICENSE":
        surname, surname_ids = numbered_value(lines, "1")
        given, given_ids = numbered_value(lines, "2")
        dob_raw, dob_ids = numbered_value(lines, "3")
        if not (alpha_text(surname) and alpha_text(given)):
            person_lines = person_value_lines(lines, (
                "DRIVING", "LICENCE", "LICENSE", "PERMIS", "CONDUIRE", "AJOKORT",
                "KORKORT", "FORERKORT", "AUTOILIJA", "VIRANOMAINEN", "STATENS",
                "VEGVESEN", "SUOMI", "FINLAND", "NORGE", "SVERIGE",
            ))
            if person_lines:
                combined, ordinal = person_lines[0]
                surname, given = "", combined
                surname_ids, given_ids = [], [ordinal]
        dob = normalize_date_extended(dob_raw)
        if not dob:
            dob, dob_ids = first_date(lines)
        result.update({
            "name": output_text(f"{clean_name(given)} {clean_name(surname)}"),
            "birth_date": dob,
            "name_ids": given_ids + surname_ids,
            "dob_ids": dob_ids,
        })
    elif template == "PORTUGAL_CITIZEN_CARD":
        person_lines = person_value_lines(lines, (
            "CARTAO", "CITIZEN", "PORTUGAL", "CARD", "NACIONAL", "ASSINATURA",
        ))
        surname, surname_id = (person_lines[0] if person_lines else ("", -1))
        given, given_id = (person_lines[1] if len(person_lines) > 1 else ("", -1))
        dob, dob_ids = first_date(lines)
        result.update({
            "name": output_text(f"{given} {surname}"), "birth_date": dob,
            "name_ids": [ordinal for ordinal in (given_id, surname_id) if ordinal >= 0], "dob_ids": dob_ids,
        })
    elif template == "HK_MAINLAND_PERMIT":
        name, name_ids = "", []
        for line in lines:
            match = re.fullmatch(r"\s*([A-Z]{2,6})\s*,?\s*([A-Z]{5,12})\s*", line["text"].upper())
            if not match:
                continue
            surname, given = match.groups()
            given = f"{given[:3]} {given[3:]}" if len(given) == 6 else given
            name, name_ids = output_text(f"{surname}, {given}"), [int(line["ordinal"])]
            break
        dob, dob_ids = first_date(lines)
        result.update({"name": name, "birth_date": dob, "name_ids": name_ids, "dob_ids": dob_ids})
    elif template == "UKRAINE_PASSPORT":
        surname, surname_ids, given, given_ids = "", [], "", []
        for position, line in enumerate(lines):
            if "NAME" not in compact(line["text"]):
                continue
            for previous in reversed(lines[max(0, position - 3):position]):
                value = clean_name(previous["text"])
                if alpha_text(value) and len(value.split()) == 1 and 4 <= len(value) <= 20:
                    surname, surname_ids = value, [int(previous["ordinal"])]
                    break
            # Ukrainian passports print each personal-name field twice: first
            # in Cyrillic, then in its Latin transliteration.  The recognizer
            # commonly renders Cyrillic lookalikes as Latin characters (for
            # example, ``MAP'RHA``), while the next line holds ``MARIANA``.
            # Retain all short one-word candidates in the small structural
            # window and deliberately select the later transliteration rather
            # than the visually similar Cyrillic rendition.
            following_values: list[tuple[str, int]] = []
            for following in lines[position + 1: position + 4]:
                value = clean_name(following["text"])
                if alpha_text(value) and len(value.split()) == 1 and 3 <= len(value) <= 20:
                    following_values.append((value, int(following["ordinal"])))
            if following_values:
                given, given_ordinal = following_values[-1]
                given_ids = [given_ordinal]
            break
        dob, dob_ids = first_date(lines, "BIRTH")
        if not dob:
            dob, dob_ids = first_date(lines)
        result.update({"name": output_text(f"{given} {surname}"), "birth_date": dob, "name_ids": given_ids + surname_ids, "dob_ids": dob_ids})
    elif template == "CZECH_ID":
        surname, surname_ids = next_text_after(lines, "PRUMENI")
        if not surname:
            surname, surname_ids = next_text_after(lines, "SURNAME")
        given, given_ids = next_text_after(lines, "JMENO")
        # Some cards hold the given name after the English label on the same row.
        for line in lines:
            match = re.search(r"GIVEN\s*NAMES?\s+(.+)", line["text"], re.I)
            inline = clean_name(match.group(1)) if match else ""
            if alpha_text(inline):
                given, given_ids = inline, [int(line["ordinal"])]
                break
        dob, dob_ids = first_date(lines, "NAROZEN")
        if not dob:
            dob, dob_ids = first_date(lines, "DATE OF BIRTH")
        result.update({"name": output_text(f"{given} {surname}"), "birth_date": dob, "name_ids": given_ids + surname_ids, "dob_ids": dob_ids})
    elif template == "TURKEY_ID":
        start = 0
        for position, line in enumerate(lines):
            if re.search(r"\d{11}", re.sub(r"\D", "", line["text"])):
                start = position + 1
                break
        values: list[tuple[str, int]] = []
        for line in lines[start:]:
            value = clean_name(line["text"])
            value_key = compact(value)
            if alpha_text(value) and value_key not in {"TURKIYECUMHURIYETIKIMLIKKARTI", "REPUBLICOFTURKEYIDENTITYCARD"}:
                values.append((value, int(line["ordinal"])))
        dob, dob_ids = first_date(lines)
        if len(values) >= 2:
            surname, surname_id = values[0]
            given, given_id = values[1]
            result.update({"name": output_text(f"{given} {surname}"), "name_ids": [given_id, surname_id]})
        result.update({"birth_date": dob, "dob_ids": dob_ids})
    elif template == "CHILE_ID":
        surnames: list[tuple[str, int]] = []
        for position, line in enumerate(lines):
            if "APELLID" in compact(line["text"]):
                for successor in lines[position + 1: position + 3]:
                    value = clean_name(successor["text"])
                    if alpha_text(value):
                        surnames.append((value, int(successor["ordinal"])))
                break
        dob, dob_ids = first_date(lines, "FECHA")
        result.update({"name": output_text(" ".join(value for value, _ in surnames)), "birth_date": dob, "name_ids": [ordinal for _, ordinal in surnames], "dob_ids": dob_ids})
    elif template == "SPAIN_ID":
        surnames: list[tuple[str, int]] = []
        given, given_ids = "", []
        for position, line in enumerate(lines):
            token = compact(line["text"])
            if "APELLID" in token:
                for successor in lines[position + 1: position + 3]:
                    value = clean_name(successor["text"])
                    if alpha_text(value):
                        surnames.append((value, int(successor["ordinal"])))
            if "NOMBR" in token and position + 1 < len(lines) and not given:
                value = clean_name(lines[position + 1]["text"])
                if alpha_text(value):
                    given, given_ids = value, [int(lines[position + 1]["ordinal"])]
        # Common Spanish-DNI OCR failure: ``NOMBRE`` becomes e.g. ``NOKERE``.
        # The layout still places the given name immediately after the two
        # APELLIDOS lines, so use that constrained structural fallback rather
        # than accepting an unconstrained text line elsewhere on the card.
        if not given and surnames:
            last_surname = max(ordinal for _, ordinal in surnames)
            after_surnames = [line for line in lines if int(line["ordinal"]) > last_surname]
            for index, line in enumerate(after_surnames):
                value = clean_name(line["text"])
                key = compact(value)
                if not alpha_text(value):
                    continue
                # Ignore isolated non-text detector noise between the label,
                # its value, and NACIONALIDAD (e.g. a single symbol box).
                later_alpha = [
                    (candidate, clean_name(candidate["text"]))
                    for candidate in after_surnames[index + 1:]
                    if alpha_text(clean_name(candidate["text"]))
                ]
                following, following_value = later_alpha[0] if later_alpha else (None, "")
                following_key = compact(following_value)
                after_following_key = compact(later_alpha[1][1]) if len(later_alpha) > 1 else ""
                label_like = len(key) <= 8 and key.startswith("NO") and key.endswith("RE")
                # Even heavily corrupted NAME labels remain a short word
                # immediately followed by the actual name and then the
                # NACIONALIDAD label.  This distinguishes them from a real
                # short first name when the label itself was missed.
                structural_label = bool(
                    len(key) <= 8 and alpha_text(following_value) and "NACI" in after_following_key
                )
                if (label_like or structural_label) and alpha_text(following_value) and following_key not in {"NACIONALIDAD", "ESP"}:
                    given, given_ids = following_value, [int(following["ordinal"])]
                    break
                if not label_like and key not in {"NACIONALIDAD", "ESP"}:
                    given, given_ids = value, [int(line["ordinal"])]
                    break
        dob, dob_ids = first_date(lines, "FECHA")
        if not dob:
            # The first compact date in a DNI reading is the birth date; the
            # later date is the document-expiry field.
            dob, dob_ids = first_date(lines)
        result.update({"name": output_text(" ".join([given] + [value for value, _ in surnames])), "birth_date": dob, "name_ids": given_ids + [ordinal for _, ordinal in surnames], "dob_ids": dob_ids})
    return result
