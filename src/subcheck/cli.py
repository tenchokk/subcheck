from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .checks import ERROR, INFO, WARNING, Finding, run_all

LABELS = {ERROR: "FAIL", WARNING: "WARN", INFO: "NOTE"}


def read_table(path: str, id_col=None) -> pd.DataFrame:
    sep = "\t" if Path(path).suffix.lower() in (".tsv", ".tab") else ","
    header = pd.read_csv(path, sep=sep, nrows=0, encoding="utf-8-sig")
    key = id_col if id_col in header.columns else (header.columns[0] if len(header.columns) else None)
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype={key: "string"} if key else None)


def file_findings(path: str):
    findings = []
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        findings.append(Finding(
            WARNING, "file", "file starts with a UTF-8 byte-order mark; some graders read it as part of the first column name",
        ))
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        findings.append(Finding(ERROR, "file", "file is not valid UTF-8"))
    return findings


def parse_range(text: str):
    try:
        column, low, high = text.rsplit(":", 2)
        return column, float(low), float(high)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected COLUMN:LOW:HIGH, got '{text}'")


def parse_labels(text: str):
    column, _, values = text.partition(":")
    if not column or not values:
        raise argparse.ArgumentTypeError(f"expected COLUMN:a,b,c, got '{text}'")
    return column, [v.strip() for v in values.split(",") if v.strip()]


def render(findings, path, rows) -> str:
    lines = [f"{path}: {rows:,} rows", ""]
    order = {ERROR: 0, WARNING: 1, INFO: 2}
    for f in sorted(findings, key=lambda f: order[f.level]):
        lines.append(f"[{LABELS[f.level]}] {f.check}: {f.message}")
        if f.details.get("examples"):
            lines.append(f"       e.g. {', '.join(f.details['examples'])}")
    errors = sum(f.level == ERROR for f in findings)
    warnings = sum(f.level == WARNING for f in findings)
    if not errors and not warnings:
        lines.append("[ ok ] nothing wrong found")
    lines += ["", f"{errors} error(s), {warnings} warning(s)"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subcheck",
        description="Validate a submission file against the sample submission before you upload it.",
    )
    p.add_argument("submission", help="the file you are about to submit (csv or tsv)")
    p.add_argument("-s", "--sample", help="sample submission that defines columns, ids and row count")
    p.add_argument("--id", metavar="COL", help="id column (default: first column)")
    p.add_argument("--range", action="append", default=[], type=parse_range, metavar="COL:LOW:HIGH",
                   help="allowed numeric range for a column; repeatable")
    p.add_argument("--labels", action="append", default=[], type=parse_labels, metavar="COL:a,b,c",
                   help="allowed labels for a column; repeatable")
    p.add_argument("--labels-from", nargs=2, metavar=("TRAIN", "COL"),
                   help="take the allowed labels for COL from a column of the same name in the train file")
    p.add_argument("--sum-to-one", metavar="COLS",
                   help="comma-separated probability columns whose row sum must be 1; 'all' means every non-id column")
    p.add_argument("--strict-order", action="store_true", help="treat a different row order as an error")
    p.add_argument("--fail-on", choices=["error", "warning"], default="error")
    p.add_argument("--json", action="store_true", help="print findings as JSON")
    p.add_argument("--version", action="version", version=f"subcheck {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        findings = file_findings(args.submission)
        sub = read_table(args.submission, args.id)
        sample = read_table(args.sample, args.id) if args.sample else None
        labels = dict(args.labels)
        if args.labels_from:
            train_path, column = args.labels_from
            labels[column] = pd.read_csv(train_path, usecols=[column])[column].dropna().unique().tolist()
    except (OSError, ValueError) as e:
        print(f"subcheck: {e}", file=sys.stderr)
        return 2

    id_col = args.id or (sample if sample is not None else sub).columns[0]
    sum_cols = ()
    if args.sum_to_one:
        sum_cols = [c for c in sub.columns if c != id_col] if args.sum_to_one == "all" else args.sum_to_one.split(",")

    findings += run_all(sub, sample, id_col, args.range, labels, sum_cols, args.strict_order)
    if args.json:
        print(json.dumps([f.to_dict() for f in findings], indent=2, default=str))
    else:
        print(render(findings, args.submission, len(sub)))

    failing = {ERROR} if args.fail_on == "error" else {ERROR, WARNING}
    return 1 if any(f.level in failing for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
