from __future__ import annotations
from dataclasses import dataclass, field

Box = tuple[float, float, float, float]


@dataclass
class Line:
    text: str
    confidence: float
    language: str
    engine: str
    box: Box
    before: tuple[str, float, str] | None = None        # text, confidence and language before the user corrected it

    def to_dict(self) -> dict:
        return {"text": self.text, "confidence": round(self.confidence, 3), "language": self.language,
                "engine": self.engine, "box": [round(v) for v in self.box],
                **({"corrected": True, "read_as": self.before[0]} if self.before else {})}


@dataclass
class Cell:
    row: int
    col: int
    rowspan: int
    colspan: int
    box: Box
    text: str = ""


@dataclass
class Table:
    box: Box
    n_rows: int
    n_cols: int
    cells: list[Cell]
    method: str

    def grid(self) -> list[list[str]]:
        g = [[""] * self.n_cols for _ in range(self.n_rows)]
        for c in self.cells:
            g[c.row][c.col] = c.text
        return g

    def to_dict(self) -> dict:
        return {"box": [round(v) for v in self.box], "rows": self.n_rows, "columns": self.n_cols, "method": self.method,
                "data": self.grid(),
                "cells": [{"row": c.row, "col": c.col, "rowspan": c.rowspan, "colspan": c.colspan, "text": c.text,
                           "box": [round(v) for v in c.box]} for c in self.cells]}


@dataclass
class Region:
    label: str
    box: Box
    score: float
    lines: list[Line] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"label": self.label, "box": [round(v) for v in self.box], "score": round(self.score, 3),
                "text": "\n".join(l.text for l in self.lines)}


def inter(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a: Box) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def inside(a: Box, b: Box) -> float:
    """Share of `a` that lies inside `b`."""
    return inter(a, b) / max(1e-6, area(a))


def rows_of(items: list, key=lambda i: i.box) -> list[list]:
    """Group boxes into visual rows, each sorted left to right."""
    rows: list[list] = []
    for it in sorted(items, key=lambda i: (key(i)[1] + key(i)[3]) / 2):
        b = key(it)
        mid = (b[1] + b[3]) / 2
        if rows:
            mids = [(key(r)[1] + key(r)[3]) / 2 for r in rows[-1]]
            hs = [key(r)[3] - key(r)[1] for r in rows[-1]]
            if abs(mid - sum(mids) / len(mids)) < 0.5 * min(min(hs), b[3] - b[1]):
                rows[-1].append(it)
                continue
        rows.append([it])
    return [sorted(r, key=lambda i: key(i)[0]) for r in rows]
