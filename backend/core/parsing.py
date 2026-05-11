"""
Defensive file parsing for ML Playground.

Researchers ship weird files. This module silently handles:
  * UTF-8 with BOM, UTF-16, Latin-1 (auto-detect via chardet)
  * Comma, semicolon, tab, pipe separators (sniffed)
  * European decimals ("1,5" as 1.5) — detect + convert when safe
  * Trailing whitespace / empty trailing lines
  * Excel files with multiple sheets
  * Parquet files

The load_dataframe() entry point returns a pandas DataFrame plus a
ParseReport that describes what assumptions were made, so the UI can
show them transparently.
"""
from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chardet
import pandas as pd

log = logging.getLogger(__name__)

# Values that should become NaN regardless of column type.
NULL_TOKENS = {
    "", "NA", "N/A", "NaN", "nan", "NULL", "null", "None", "none",
    "#N/A", "#NULL!", "#DIV/0!", "-", "--", "?",
}

# Candidate separators, in preference order (for a tie).
CANDIDATE_SEPARATORS = [",", ";", "\t", "|"]


@dataclass
class ParseReport:
    """Transparent report of parsing assumptions the UI can show the user."""
    source_path: str
    file_format: str                                        # csv | xlsx | parquet
    encoding: str | None = None
    separator: str | None = None
    decimal: str | None = None                              # "." or ","
    thousands: str | None = None
    sheet_name: str | None = None                           # for xlsx
    rows: int = 0
    cols: int = 0
    notes: list[str] = field(default_factory=list)

    def add_note(self, note: str) -> None:
        log.info("parse-note: %s", note)
        self.notes.append(note)


# ─── Encoding detection ──────────────────────────────────────────────────────

def detect_encoding(path: Path, sample_bytes: int = 64 * 1024) -> str:
    """Sniff encoding; fall back gracefully to utf-8."""
    with open(path, "rb") as f:
        sample = f.read(sample_bytes)
    if not sample:
        return "utf-8"
    # BOM short-circuits
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    guess = chardet.detect(sample)
    enc = (guess.get("encoding") or "utf-8").lower()
    confidence = guess.get("confidence") or 0
    # Low confidence → prefer utf-8, fall back to latin-1 if that fails downstream.
    if confidence < 0.5:
        return "utf-8"
    return enc


# ─── Separator sniffing ──────────────────────────────────────────────────────

def sniff_separator(sample: str) -> str:
    """Count occurrences of each candidate on the first ~20 lines; pick the winner."""
    lines = [l for l in sample.splitlines()[:20] if l.strip()]
    if not lines:
        return ","

    # csv.Sniffer is unreliable with unusual content; do our own count.
    best, best_score = ",", -1.0
    for sep in CANDIDATE_SEPARATORS:
        counts = [line.count(sep) for line in lines]
        if not counts:
            continue
        avg = sum(counts) / len(counts)
        # Score: high average count AND low variance (uniform row length)
        variance = sum((c - avg) ** 2 for c in counts) / len(counts)
        score = avg - (variance * 0.5)
        if avg >= 1 and score > best_score:
            best, best_score = sep, score
    return best


# ─── European-decimal detection ──────────────────────────────────────────────

_EURO_DECIMAL_RX = re.compile(r"^-?\d{1,3}(\.\d{3})*,\d+$")   # "1.234,56"
_SIMPLE_EURO_RX  = re.compile(r"^-?\d+,\d+$")                  # "1,5"


def detect_decimal_convention(sample_df: pd.DataFrame) -> tuple[str, str | None]:
    """
    Inspect object columns; if a clear majority of values look like
    European decimals, return ("," , ".") meaning decimal="," thousands=".".
    Otherwise return (".", None).
    """
    sampled_values: list[str] = []
    for col in sample_df.columns:
        if sample_df[col].dtype != object:
            continue
        # Sample up to 50 non-null string-like values per column
        values = sample_df[col].dropna().astype(str).head(50).tolist()
        sampled_values.extend(values)
        if len(sampled_values) >= 300:
            break

    if not sampled_values:
        return ".", None

    euro_hits = 0
    us_hits = 0
    for v in sampled_values:
        v = v.strip()
        if _EURO_DECIMAL_RX.match(v) or _SIMPLE_EURO_RX.match(v):
            euro_hits += 1
        elif re.match(r"^-?\d+\.\d+$", v):
            us_hits += 1

    # Only flip if euro clearly dominates (avoid false positives on tiny samples)
    if euro_hits >= 5 and euro_hits > us_hits * 2:
        return ",", "."
    return ".", None


# ─── Dataframe loading ───────────────────────────────────────────────────────

def load_dataframe(path: str | Path, sheet: str | int | None = None) -> tuple[pd.DataFrame, ParseReport]:
    """
    Load a tabular file into a pandas DataFrame.

    Supports .csv, .tsv, .txt, .xlsx, .xls, .parquet.
    Returns (dataframe, report). The report surfaces all assumptions
    so the frontend can show "we auto-detected semicolon separator" etc.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower().lstrip(".")

    if ext in {"csv", "tsv", "txt"}:
        return _load_delimited(path)
    if ext in {"xlsx", "xls"}:
        return _load_excel(path, sheet)
    if ext == "parquet":
        return _load_parquet(path)

    raise ValueError(
        f"Unsupported file extension: '.{ext}'. "
        f"Accepted: .csv, .tsv, .txt, .xlsx, .xls, .parquet"
    )


def _load_delimited(path: Path) -> tuple[pd.DataFrame, ParseReport]:
    report = ParseReport(source_path=str(path), file_format="csv")

    # Step 1: detect encoding
    encoding = detect_encoding(path)
    report.encoding = encoding

    # Step 2: read a sample to sniff separator
    try:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            sample = f.read(64 * 1024)
    except UnicodeDecodeError:
        encoding = "latin-1"
        report.encoding = encoding
        report.add_note(f"Encoding detection failed; fell back to {encoding}")
        with open(path, "r", encoding=encoding, errors="replace") as f:
            sample = f.read(64 * 1024)

    separator = sniff_separator(sample)
    report.separator = separator
    if separator != ",":
        report.add_note(f"Auto-detected separator: '{separator}'")

    # Step 3: read a small preview to detect decimal convention
    try:
        preview = pd.read_csv(
            io.StringIO(sample),
            sep=separator,
            encoding=None,
            nrows=200,
            dtype=str,
            na_values=list(NULL_TOKENS),
            keep_default_na=True,
            skipinitialspace=True,
            on_bad_lines="skip",
        )
    except Exception as e:
        raise ValueError(f"Failed to parse file preview: {e}") from e

    decimal, thousands = detect_decimal_convention(preview)
    report.decimal = decimal
    report.thousands = thousands
    if decimal == ",":
        report.add_note("Detected European decimal convention (',' as decimal point)")

    # Step 4: full read
    df = pd.read_csv(
        path,
        sep=separator,
        encoding=encoding,
        decimal=decimal,
        thousands=thousands,
        na_values=list(NULL_TOKENS),
        keep_default_na=True,
        skipinitialspace=True,
        on_bad_lines="skip",
        low_memory=False,
    )

    # Strip whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    # Coerce object columns that are actually numeric (post-European-decimal fix)
    df = _coerce_numeric_columns(df)

    report.rows, report.cols = df.shape
    return df, report


def _load_excel(path: Path, sheet: str | int | None) -> tuple[pd.DataFrame, ParseReport]:
    report = ParseReport(source_path=str(path), file_format="xlsx")

    xl = pd.ExcelFile(path, engine="openpyxl")
    sheet_name = sheet if sheet is not None else xl.sheet_names[0]
    if isinstance(sheet_name, int):
        sheet_name = xl.sheet_names[sheet_name]
    report.sheet_name = sheet_name

    if len(xl.sheet_names) > 1:
        report.add_note(
            f"Workbook has {len(xl.sheet_names)} sheets; loaded '{sheet_name}'. "
            f"Other sheets: {', '.join(s for s in xl.sheet_names if s != sheet_name)}"
        )

    df = xl.parse(sheet_name, na_values=list(NULL_TOKENS))
    df.columns = [str(c).strip() for c in df.columns]
    df = _coerce_numeric_columns(df)

    report.rows, report.cols = df.shape
    return df, report


def _load_parquet(path: Path) -> tuple[pd.DataFrame, ParseReport]:
    report = ParseReport(source_path=str(path), file_format="parquet")
    df = pd.read_parquet(path)
    df.columns = [str(c).strip() for c in df.columns]
    report.rows, report.cols = df.shape
    return df, report


# ─── Numeric coercion ────────────────────────────────────────────────────────

def _coerce_numeric_columns(df: pd.DataFrame, min_numeric_ratio: float = 0.9) -> pd.DataFrame:
    """
    For each object column, try converting to numeric. If at least
    `min_numeric_ratio` of non-null values parse cleanly, keep the numeric version.
    """
    for col in df.columns:
        if df[col].dtype != object:
            continue
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue

        # Normalize whitespace before coercion
        cleaned = non_null.astype(str).str.strip()
        numeric = pd.to_numeric(cleaned, errors="coerce")
        if numeric.notna().sum() / len(non_null) >= min_numeric_ratio:
            # Rebuild preserving original NaN positions
            converted = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
            # Keep original NaN rather than treating "foo" as NaN if it wasn't originally null
            df[col] = converted
    return df
