"""Bounded CSV batch assessment and report generation."""

from __future__ import annotations

import csv
import io
from collections import Counter
from typing import Any, Callable

from app.schemas import SENSITIVE_FEATURES, Stage, normalize_feature_name

IDENTIFIER_COLUMNS = {
    normalize_feature_name(name)
    for name in ("record_id", "student_id", "anonymous_id", "id")
}


class BatchValidationError(ValueError):
    pass


def _coerce(value: str) -> Any:
    text = value.strip()
    if not text:
        raise ValueError("blank value")
    if text.casefold() in {"true", "false"}:
        return text.casefold() == "true"
    try:
        number = float(text)
        return int(number) if number.is_integer() else number
    except ValueError:
        return text


def process_csv(
    content: bytes,
    stage: Stage,
    max_rows: int,
    assess: Callable[[Stage, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BatchValidationError("CSV must be UTF-8 encoded") from exc

    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if not reader.fieldnames:
            raise BatchValidationError("CSV must contain a header row")
        if any(name is None or not name.strip() for name in reader.fieldnames):
            raise BatchValidationError("CSV column names cannot be blank")
        headers = [name.strip() for name in reader.fieldnames if name is not None]
        if any(not name for name in headers):
            raise BatchValidationError("CSV column names cannot be blank")
        if len(headers) != len(set(headers)):
            raise BatchValidationError("CSV contains duplicate column names")
        raw_rows = []
        for raw_row in reader:
            raw_rows.append(raw_row)
            if len(raw_rows) > max_rows:
                raise BatchValidationError(f"CSV exceeds the {max_rows:,}-row limit")
    except csv.Error as exc:
        raise BatchValidationError(f"Malformed CSV: {exc}") from exc

    if not raw_rows:
        raise BatchValidationError("CSV contains no data rows")
    sensitive_columns = [
        name for name in headers if normalize_feature_name(name) in SENSITIVE_FEATURES
    ]
    identifier_columns = [
        name for name in headers if normalize_feature_name(name) in IDENTIFIER_COLUMNS
    ]
    rows: list[dict[str, Any]] = []
    levels: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    probabilities: list[float] = []

    for row_number, raw in enumerate(raw_rows, start=2):
        record_id = (
            str(raw.get(identifier_columns[0], "")).strip()
            if identifier_columns
            else str(row_number - 1)
        )
        try:
            if None in raw:
                raise ValueError("row has more values than the header")
            features = {
                str(name).strip(): _coerce(value or "")
                for name, value in raw.items()
                if name
                and normalize_feature_name(str(name)) not in SENSITIVE_FEATURES
                and normalize_feature_name(str(name)) not in IDENTIFIER_COLUMNS
            }
            result = assess(stage, features)
            summary = {
                "row": row_number,
                "record_id": record_id,
                "status": "ok",
                "predicted_class": result["predicted_class"],
                "dropout_probability": result["dropout_probability"],
                "risk_level": result["risk_level"],
                "top_risk_factor": (
                    result["risk_factors"][0]["label"] if result["risk_factors"] else None
                ),
            }
            levels[result["risk_level"]] += 1
            predicted[result["predicted_class"]] += 1
            probabilities.append(result["dropout_probability"])
        except Exception as exc:
            summary = {
                "row": row_number,
                "record_id": record_id,
                "status": "error",
                "error": str(exc),
            }
        rows.append(summary)

    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "row",
            "record_id",
            "status",
            "predicted_class",
            "dropout_probability",
            "risk_level",
            "top_risk_factor",
            "error",
        ],
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)

    valid = len(probabilities)
    return {
        "stage": stage.value,
        "total_rows": len(rows),
        "successful_rows": valid,
        "failed_rows": len(rows) - valid,
        "ignored_sensitive_columns": sensitive_columns,
        "identifier_columns": identifier_columns,
        "aggregate": {
            "average_dropout_probability": (
                round(sum(probabilities) / valid, 6) if valid else None
            ),
            "risk_levels": dict(levels),
            "predicted_classes": dict(predicted),
        },
        "rows": rows,
        "csv_report": output.getvalue(),
    }
