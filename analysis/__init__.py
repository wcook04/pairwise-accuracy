"""Shared file and table conventions for the paper's offline calculations."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name, expected):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Expected {expected} complete rows in {name}.csv")
    return rows


def paired(rows, keys, field, sides):
    """Join by experimental unit, never by accidental CSV order."""
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        group = groups.setdefault(key, {})
        if r[field] in group:
            raise ValueError(f"Duplicate {field} for {key}")
        group[r[field]] = r
    for key, group in groups.items():
        if group.keys() != set(sides):
            raise ValueError(f"Missing or unexpected {field} for {key}")
    return [(g[sides[0]], g[sides[1]]) for g in groups.values()]


def table(rows):
    return "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
