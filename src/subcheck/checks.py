from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

ERROR = "error"
WARNING = "warning"
INFO = "info"


@dataclass
class Finding:
    level: str
    check: str
    message: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _examples(values, limit=5):
    return [str(v) for v in list(values)[:limit]]


def check_columns(sub, sample):
    findings = []
    missing = [c for c in sample.columns if c not in sub.columns]
    extra = [c for c in sub.columns if c not in sample.columns]
    if missing:
        findings.append(Finding(ERROR, "columns", f"missing column(s): {missing}", {"columns": missing}))
    if extra:
        findings.append(Finding(ERROR, "columns", f"unexpected column(s): {extra}", {"columns": extra}))
    if not missing and not extra and list(sub.columns) != list(sample.columns):
        findings.append(Finding(
            ERROR, "columns", f"column order differs: expected {list(sample.columns)}, got {list(sub.columns)}",
        ))
    return findings


def check_row_count(sub, sample):
    if len(sub) == len(sample):
        return []
    return [Finding(ERROR, "row_count", f"expected {len(sample):,} rows, got {len(sub):,}")]


def check_ids(sub, sample, id_col, strict_order=False):
    findings = []
    ids = sub[id_col]
    blank = int(ids.isna().sum())
    if blank:
        findings.append(Finding(ERROR, "ids", f"{blank} row(s) have an empty '{id_col}'"))
    duplicated = ids[ids.duplicated() & ids.notna()].unique()
    if len(duplicated):
        findings.append(Finding(
            ERROR, "ids", f"{len(duplicated)} id(s) appear more than once", {"examples": _examples(duplicated)},
        ))
    if sample is None or id_col not in sample.columns:
        return findings

    expected = sample[id_col]
    missing = expected[~expected.isin(ids)]
    unknown = ids[~ids.isin(expected) & ids.notna()]
    if len(missing):
        findings.append(Finding(
            ERROR, "ids", f"{len(missing)} expected id(s) are missing", {"examples": _examples(missing)},
        ))
    if len(unknown):
        findings.append(Finding(
            ERROR, "ids", f"{len(unknown)} id(s) are not in the sample file", {"examples": _examples(unknown)},
        ))
    same_set = not len(missing) and not len(unknown) and not len(duplicated) and len(ids) == len(expected)
    if same_set and not (ids.to_numpy() == expected.to_numpy()).all():
        findings.append(Finding(
            ERROR if strict_order else WARNING, "ids",
            "ids are complete but in a different order than the sample file",
        ))
    return findings


def check_missing_values(sub, value_cols):
    findings = []
    for column in value_cols:
        values = sub[column]
        empty = int(values.isna().sum())
        if empty:
            rows = np.flatnonzero(values.isna().to_numpy())
            findings.append(Finding(
                ERROR, "missing_values", f"'{column}' has {empty} empty/NaN value(s)",
                {"examples": [f"row {r + 2}" for r in rows[:5]]},
            ))
        if pd.api.types.is_numeric_dtype(values):
            infinite = int(np.isinf(values.astype("float64")).sum())
            if infinite:
                findings.append(Finding(ERROR, "missing_values", f"'{column}' has {infinite} infinite value(s)"))
    return findings


def check_types(sub, sample, value_cols):
    findings = []
    for column in value_cols:
        if column not in sample.columns:
            continue
        expected, got = sample[column], sub[column]
        if pd.api.types.is_numeric_dtype(expected) and not pd.api.types.is_numeric_dtype(got):
            bad = got[pd.to_numeric(got, errors="coerce").isna() & got.notna()]
            findings.append(Finding(
                ERROR, "types", f"'{column}' should be numeric but has {len(bad)} non-numeric value(s)",
                {"examples": _examples(bad.unique())},
            ))
        elif pd.api.types.is_integer_dtype(expected) and pd.api.types.is_float_dtype(got):
            fractional = int((got.dropna() % 1 != 0).sum())
            if fractional:
                findings.append(Finding(
                    WARNING, "types",
                    f"'{column}' is integer in the sample but has {fractional} fractional value(s)",
                ))
        elif not pd.api.types.is_numeric_dtype(expected) and pd.api.types.is_numeric_dtype(got):
            findings.append(Finding(
                WARNING, "types", f"'{column}' is text in the sample but numeric in the submission",
            ))
    return findings


def check_range(sub, column, low, high):
    if column not in sub.columns:
        return [Finding(ERROR, "range", f"column '{column}' not found")]
    values = pd.to_numeric(sub[column], errors="coerce")
    outside = values[(values < low) | (values > high)]
    if outside.empty:
        return []
    return [Finding(
        ERROR, "range",
        f"'{column}' has {len(outside)} value(s) outside [{low:g}, {high:g}] "
        f"(min {values.min():g}, max {values.max():g})",
        {"examples": _examples(outside)},
    )]


def check_labels(sub, column, allowed):
    if column not in sub.columns:
        return [Finding(ERROR, "labels", f"column '{column}' not found")]
    allowed = {str(a) for a in allowed}
    values = sub[column].dropna().astype(str)
    bad = values[~values.isin(allowed)]
    findings = []
    if len(bad):
        findings.append(Finding(
            ERROR, "labels", f"'{column}' has {len(bad)} value(s) outside the allowed labels",
            {"examples": _examples(bad.unique())},
        ))
    unused = sorted(allowed - set(values))
    if unused and not len(bad):
        findings.append(Finding(
            INFO, "labels", f"'{column}' never predicts {len(unused)} of {len(allowed)} label(s)",
            {"examples": unused[:5]},
        ))
    return findings


def check_row_sums(sub, columns, tolerance=1e-4):
    missing = [c for c in columns if c not in sub.columns]
    if missing:
        return [Finding(ERROR, "row_sum", f"column(s) not found: {missing}")]
    values = sub[columns].apply(pd.to_numeric, errors="coerce")
    findings = []
    negative = int((values < 0).any(axis=1).sum())
    if negative:
        findings.append(Finding(ERROR, "row_sum", f"{negative} row(s) contain a negative probability"))
    off = (values.sum(axis=1) - 1).abs() > tolerance
    if off.any():
        rows = np.flatnonzero(off.to_numpy())
        findings.append(Finding(
            ERROR, "row_sum", f"{int(off.sum())} row(s) do not sum to 1 across {len(columns)} columns",
            {"examples": [f"row {r + 2}" for r in rows[:5]]},
        ))
    return findings


def check_constant(sub, value_cols):
    findings = []
    if len(sub) < 2:
        return findings
    for column in value_cols:
        if sub[column].nunique(dropna=False) == 1:
            findings.append(Finding(
                WARNING, "constant", f"every row of '{column}' has the same value ({sub[column].iloc[0]!r})",
            ))
    return findings


def run_all(sub, sample=None, id_col=None, ranges=(), labels=None, sum_to_one=(), strict_order=False):
    """ranges: iterable of (column, low, high). labels: {column: allowed values}."""
    findings = []
    if sub.empty:
        return [Finding(ERROR, "row_count", "the submission has no rows")]
    if sample is not None:
        findings += check_columns(sub, sample)
        findings += check_row_count(sub, sample)
    if id_col is None:
        id_col = (sample if sample is not None else sub).columns[0]
    if id_col in sub.columns:
        findings += check_ids(sub, sample, id_col, strict_order)
    else:
        findings.append(Finding(ERROR, "ids", f"id column '{id_col}' not found in the submission"))

    value_cols = [c for c in sub.columns if c != id_col]
    findings += check_missing_values(sub, value_cols)
    if sample is not None:
        findings += check_types(sub, sample, value_cols)
    for column, low, high in ranges:
        findings += check_range(sub, column, low, high)
    for column, allowed in (labels or {}).items():
        findings += check_labels(sub, column, allowed)
    if sum_to_one:
        findings += check_row_sums(sub, list(sum_to_one))
    findings += check_constant(sub, value_cols)
    return findings
