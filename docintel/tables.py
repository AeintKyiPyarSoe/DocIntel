"""Table structure. Ruled tables come from their drawn lines (OpenCV); borderless ones from text alignment."""
from __future__ import annotations
import cv2
import numpy as np

from .types import Box, Cell, Line, Table, inside, rows_of


def _cluster(vals: list[float], tol: float) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(vals):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(g)) for g in out]


def find_ruled_tables(img: np.ndarray) -> list[Table]:
    """Find grids of drawn lines. Every enclosed hole in the grid is a cell, so merged cells work too."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    n = max(30, W // 28)
    # A 3 px closing bridges small breaks and lets slightly tilted lines still count as straight.
    hor = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
    m = max(26, H // 60)
    ver = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((m, 1), np.uint8))
    grid = cv2.dilate(cv2.bitwise_or(cv2.dilate(hor, np.ones((1, 9), np.uint8)), cv2.dilate(ver, np.ones((9, 1), np.uint8))), np.ones((3, 3), np.uint8))
    contours, tree = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    tables = []
    for i, c in enumerate(contours):
        if tree[0][i][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.12 * W or h < 0.02 * H:
            continue
        cells, k = [], tree[0][i][2]
        while k != -1:
            cx, cy, cw, ch = cv2.boundingRect(contours[k])
            # Real cells are rectangles. Holes inside letters are tiny and page frames are huge.
            if cw > 14 and ch > 14 and cv2.contourArea(contours[k]) > 0.8 * cw * ch:
                cells.append((cx - 2, cy - 2, cx + cw + 2, cy + ch + 2))
            k = tree[0][k][0]
        if len(cells) < 4:
            continue
        tol = max(6.0, 0.35 * float(np.median([b[3] - b[1] for b in cells])))
        xs = _cluster([v for b in cells for v in (b[0], b[2])], min(tol, 14))
        ys = _cluster([v for b in cells for v in (b[1], b[3])], min(tol, 14))
        if len(xs) < 3 or len(ys) < 3:
            continue
        near = lambda arr, v: int(np.argmin([abs(a - v) for a in arr]))
        out = []
        for b in cells:
            c0, c1, r0, r1 = near(xs, b[0]), near(xs, b[2]), near(ys, b[1]), near(ys, b[3])
            if c1 > c0 and r1 > r0:
                out.append(Cell(r0, c0, r1 - r0, c1 - c0, tuple(map(float, b))))
        out.sort(key=lambda c: (c.row, c.col))
        if len(out) >= 4:
            tables.append(Table((x, y, x + w, y + h), len(ys) - 1, len(xs) - 1, out, "ruled lines"))
    return tables


def fill(table: Table, lines: list[Line]) -> set[int]:
    """Put each line into the cell that holds most of it. Returns the ids of the lines used."""
    used, per = set(), {}
    for l in lines:
        best = max(range(len(table.cells)), key=lambda i: inside(l.box, table.cells[i].box), default=None)
        if best is not None and inside(l.box, table.cells[best].box) > 0.4:
            per.setdefault(best, []).append(l)
            used.add(id(l))
    for i, ls in per.items():
        table.cells[i].text = "\n".join(" ".join(l.text for l in r) for r in rows_of(ls))
    return used


def refresh(table: Table, changed: list[Line], lines: list[Line]) -> None:
    """Rewrite only the cells that hold a changed line."""
    def home(l: Line) -> int | None:
        best = max(range(len(table.cells)), key=lambda i: inside(l.box, table.cells[i].box), default=None)
        return best if best is not None and inside(l.box, table.cells[best].box) > 0.4 else None

    for i in {h for l in changed if (h := home(l)) is not None}:
        table.cells[i].text = "\n".join(" ".join(l.text for l in r) for r in rows_of([l for l in lines if l.text and home(l) == i]))


def ink_box(img: np.ndarray, cell: Box, margin: int = 5) -> Box | None:
    """Tight box around the ink in a cell, or None if the cell is blank."""
    x0, y0, x1, y1 = (int(v) for v in cell)
    x0, y0, x1, y1 = x0 + margin, y0 + margin, x1 - margin, y1 - margin
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if int(g.max()) - int(g.min()) < 70:
        return None
    ink = (g < (int(g.max()) + int(g.min())) / 2).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink)
    keep = [s for s in st[1:] if s[4] >= 8]
    if not keep:
        return None
    a = np.array(keep)
    bx0, by0, bx1, by1 = a[:, 0].min(), a[:, 1].min(), (a[:, 0] + a[:, 2]).max(), (a[:, 1] + a[:, 3]).max()
    if by1 - by0 < 8:
        return None
    return (float(x0 + bx0), float(y0 + by0), float(x0 + bx1), float(y0 + by1))


def table_from_alignment(region: Box, lines: list[Line]) -> Table | None:
    """Borderless table: rows from shared baselines, columns from vertical gaps that no text crosses."""
    ls = [l for l in lines if inside(l.box, region) > 0.5]
    rows = rows_of(ls)
    if len(rows) < 2 or max(map(len, rows)) < 2:
        return None
    # Columns are runs of x that are covered by text; full-width rows such as captions are left out.
    width = region[2] - region[0]
    spans = sorted((l.box[0], l.box[2]) for r in rows if len(r) > 1 for l in r if l.box[2] - l.box[0] < 0.7 * width)
    cols: list[list[float]] = []
    for a, b in spans:
        if cols and a <= cols[-1][1] + 4:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])
    if len(cols) < 2:
        return None
    edges = [region[0]] + [(a[1] + b[0]) / 2 for a, b in zip(cols, cols[1:])] + [region[2]]
    cells = []
    for r, row in enumerate(rows):
        got: dict[int, list[Line]] = {}
        for l in row:
            mid = (l.box[0] + l.box[2]) / 2
            got.setdefault(min(len(cols) - 1, sum(mid > e for e in edges[1:-1])), []).append(l)
        for c, x in sorted(got.items()):
            cells.append(Cell(r, c, 1, 1, (edges[c], min(l.box[1] for l in x), edges[c + 1], max(l.box[3] for l in x)), " ".join(l.text for l in x)))
    return Table(region, len(rows), len(cols), cells, "text alignment")
