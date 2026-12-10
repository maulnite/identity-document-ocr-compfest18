"""Label-aware research peer analysis. Do not use known-group consensus as raw-image inference."""
from __future__ import annotations
from collections import Counter
import re
from typing import Any
import pandas as pd
from rapidfuzz.fuzz import ratio
from .text import output_text, comparison_text, compact, alpha_text, normalize_date, normalize_date_extended
from .metrics import score_prediction_rows, field_summary

text = output_text
GENERIC = "GENERIC_ID"
MIN_PEER_SUPPORT = 2
MIN_DOMINANCE = 0.60
ROUTES = ("PORTUGAL_CITIZEN_CARD", "SPAIN_ID")
NAME_MIN_PEERS = 2
DOB_MIN_PEERS = 3

def canonical(field: str, value: Any) -> str:
    value = text(value)
    if field == "name":
        return compact(value)
    return normalize_date_extended(value)


def valid_value(field: str, value: Any) -> bool:
    if field == "name":
        return alpha_text(value)
    normalized = normalize_date_extended(value)
    return bool(normalized and len(normalized) == 10)


def representative(values: list[str], field: str) -> str:
    """Keep the most frequent surface spelling inside an agreed canonical bin."""
    if field == "dob":
        return canonical(field, values[0])
    counts = Counter(text(value) for value in values)
    return counts.most_common(1)[0][0]


def consensus_candidates(base: pd.DataFrame, proposals: pd.DataFrame) -> pd.DataFrame:
    """Produce peer-only candidates keyed by route and visual identity cluster."""
    columns = ["filename", "route", "identity_group", "name_candidate", "dob_candidate"]
    merged = base.merge(proposals, on="filename", how="inner")
    merged = merged.loc[
        merged.document_family.eq(GENERIC) & merged.identity_group.map(lambda value: bool(text(value))),
        columns,
    ].copy()
    records: list[dict[str, Any]] = []
    for (route, identity_group), group in merged.groupby(["route", "identity_group"], sort=True):
        rows = list(group.itertuples(index=False))
        for target in rows:
            record: dict[str, Any] = {
                "filename": target.filename,
                "route": route,
                "identity_group": identity_group,
                "peer_documents": max(0, len(rows) - 1),
            }
            for field, column in (("name", "name_candidate"), ("dob", "dob_candidate")):
                bins: dict[str, list[str]] = {}
                for peer in rows:
                    if peer.filename == target.filename:
                        continue
                    value = getattr(peer, column)
                    if not valid_value(field, value):
                        continue
                    key = canonical(field, value)
                    if key:
                        bins.setdefault(key, []).append(text(value))
                if not bins:
                    record.update({f"{field}_consensus": "", f"{field}_support": 0, f"{field}_valid_peers": 0, f"{field}_dominance": 0.0})
                    continue
                winner_key, winner_values = max(bins.items(), key=lambda item: (len(item[1]), item[0]))
                valid_peers = sum(len(values) for values in bins.values())
                support = len(winner_values)
                dominance = support / valid_peers
                accepted = support >= MIN_PEER_SUPPORT and dominance >= MIN_DOMINANCE
                record.update({
                    f"{field}_consensus": representative(winner_values, field) if accepted else "",
                    f"{field}_support": support,
                    f"{field}_valid_peers": valid_peers,
                    f"{field}_dominance": dominance,
                    f"{field}_winner_key": winner_key,
                })
            records.append(record)
    return pd.DataFrame(records)


def calibration_files(consensus: pd.DataFrame) -> set[str]:
    """Deterministic document-level split; peer evidence remains self-excluded."""
    selected: set[str] = set()
    for route, group in consensus.groupby("route", sort=True):
        candidates = group.loc[
            group.name_consensus.map(lambda value: bool(text(value))) |
            group.dob_consensus.map(lambda value: bool(text(value))),
            "filename",
        ].sort_values().tolist()
        # Every third filename is calibration.  The split uses no label/value
        # information and works even when a document layout has one large
        # identity cluster, unlike a group-held-out split.
        selected.update(candidates[::3])
    return selected


def metric(frame: pd.DataFrame, filenames: set[str], field: str) -> dict[str, Any]:
    return field_summary(frame, filenames, field)


def score_trial(base: pd.DataFrame, values: pd.Series, field: str) -> pd.DataFrame:
    output = base.copy()
    prediction_column = "name_pred" if field == "name" else "birth_date_pred"
    mask = output.filename.isin(values.index)
    output.loc[mask, prediction_column] = output.loc[mask, "filename"].map(values).fillna("")
    return score_prediction_rows(output)


def derive_gates(base: pd.DataFrame, consensus: pd.DataFrame, calibration: set[str]) -> dict[str, dict[str, Any]]:
    gates: dict[str, dict[str, Any]] = {}
    for route, group in consensus.groupby("route", sort=True):
        for field, column in (("name", "name_consensus"), ("dob", "dob_consensus")):
            routed = group.loc[
                group.filename.isin(calibration) & group[column].map(lambda value: bool(text(value))),
                ["filename", column],
            ]
            filenames = set(routed.filename)
            before = metric(base, filenames, field)
            trial = score_trial(base, routed.set_index("filename")[column], field) if filenames else base
            after = metric(trial, filenames, field)
            safe = bool(
                before["images"] >= 3
                and after["exact_match"] >= before["exact_match"]
                and after["mean_similarity"] >= before["mean_similarity"] + 0.04
            )
            gates[f"{route}:{field}"] = {
                "route": route, "field": field, "safe": safe,
                "baseline": before, "candidate": after,
            }
    return gates


def apply_gates(base: pd.DataFrame, consensus: pd.DataFrame, gates: dict[str, dict[str, Any]]) -> pd.DataFrame:
    output = base.copy()
    for field, column, prediction_column in (("name", "name_consensus", "name_pred"), ("dob", "dob_consensus", "birth_date_pred")):
        allowed = {item["route"] for item in gates.values() if item["field"] == field and item["safe"]}
        routed = consensus.loc[
            consensus.route.isin(allowed) & consensus[column].map(lambda value: bool(text(value))),
            ["filename", column],
        ]
        if routed.empty:
            continue
        values = routed.drop_duplicates("filename").set_index("filename")[column]
        mask = output.filename.isin(values.index)
        output.loc[mask, prediction_column] = output.loc[mask, "filename"].map(values).fillna("")
    return score_prediction_rows(output)


def family_summary(frame: pd.DataFrame, filenames: set[str]) -> dict[str, Any]:
    return {"name": metric(frame, filenames, "name"), "dob": metric(frame, filenames, "dob")}


def fuzzy_key(value: Any) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", text(value).upper()).strip()


def fuzzy_medoid(values: list[str]) -> str:
    values = [text(value) for value in values if fuzzy_key(value)]
    if not values:
        return ""
    return max(values, key=lambda value: sum(ratio(fuzzy_key(value), fuzzy_key(peer)) for peer in values) / len(values))


def route_peer_candidates(base: pd.DataFrame, proposals: pd.DataFrame) -> pd.DataFrame:
    frame = base.merge(proposals.loc[proposals.route.isin(ROUTES), ["filename", "route", "name_candidate"]], on="filename", how="inner")
    frame = frame.loc[frame.identity_group.map(lambda value: bool(text(value)))].copy()
    records: list[dict[str, Any]] = []
    for (route, identity_group), group in frame.groupby(["route", "identity_group"], sort=True):
        rows = list(group.itertuples(index=False))
        for target in rows:
            peers = [peer.name_candidate for peer in rows if peer.filename != target.filename]
            value = fuzzy_medoid(peers)
            records.append({
                "filename": target.filename, "route": route, "identity_group": identity_group,
                "peer_documents": len(rows) - 1, "name_medoid": value,
            })
    return pd.DataFrame(records)


def apply_route_names(base: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    output = base.copy()
    mask = output.filename.isin(values.index)
    output.loc[mask, "name_pred"] = output.loc[mask, "filename"].map(values).fillna("")
    return score_prediction_rows(output)


def name_key(value: Any) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", output_text(value).upper()).strip()


def name_medoid(values: list[str]) -> str:
    values = [output_text(value) for value in values if name_key(value)]
    if not values:
        return ""
    return max(values, key=lambda value: sum(ratio(name_key(value), name_key(peer)) for peer in values) / len(values))


def normalized_date(value: Any) -> str:
    return normalize_date(value)


def dob_medoid(values: list[str]) -> str:
    values = [normalized_date(value) for value in values if normalized_date(value)]
    if not values:
        return ""
    return max(values, key=lambda value: sum(ratio(value, peer) for peer in values) / len(values))


def unknown_peer_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for group, chunk in frame.groupby("identity_group", sort=True):
        rows = list(chunk.itertuples(index=False))
        for target in rows:
            name_peers = [peer.name_pred for peer in rows if peer.filename != target.filename and name_key(peer.name_pred)]
            dob_peers = [normalized_date(peer.birth_date_pred) for peer in rows if peer.filename != target.filename and normalized_date(peer.birth_date_pred)]
            records.append({
                "filename": target.filename,
                "identity_group": group,
                "group_documents": len(rows),
                "name_peer_medoid": name_medoid(name_peers),
                "name_peer_support": len(name_peers),
                "dob_peer_medoid": dob_medoid(dob_peers),
                "dob_peer_support": len(dob_peers),
            })
    return pd.DataFrame(records)


def apply_unknown_consensus(base: pd.DataFrame, candidates: pd.DataFrame, use_name: bool, use_dob: bool) -> pd.DataFrame:
    # identity_group already belongs to the base frame; avoid a merge suffix.
    consensus = candidates.drop(columns=["identity_group"], errors="ignore")
    output = base.copy().merge(consensus, on="filename", how="left")
    if use_name:
        mask = output.name_peer_support.fillna(0).ge(NAME_MIN_PEERS) & output.name_peer_medoid.fillna("").map(lambda value: bool(name_key(value)))
        output.loc[mask, "name_pred"] = output.loc[mask, "name_peer_medoid"]
    if use_dob:
        mask = output.dob_peer_support.fillna(0).ge(DOB_MIN_PEERS) & output.dob_peer_medoid.fillna("").ne("")
        output.loc[mask, "birth_date_pred"] = output.loc[mask, "dob_peer_medoid"]
    output = output.drop(columns=[column for column in consensus.columns if column != "filename"], errors="ignore")
    return score_prediction_rows(output)


def accepted(before: dict[str, Any], calibration: dict[str, Any], validation_before: dict[str, Any], validation_after: dict[str, Any]) -> bool:
    return bool(
        before["images"] >= 20
        and calibration["exact_match"] >= before["exact_match"]
        and calibration["mean_similarity"] >= before["mean_similarity"] + 0.04
        and validation_after["exact_match"] >= validation_before["exact_match"]
        and validation_after["mean_similarity"] >= validation_before["mean_similarity"]
    )
