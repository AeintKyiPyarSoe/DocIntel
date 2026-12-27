"""Image cleanup with OpenCV: find the page, flatten perspective, deskew, even out light, remove noise."""
from __future__ import annotations
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Cleaned:
    image: np.ndarray                      # BGR, upright and denoised
    matrix: np.ndarray                     # 3x3, original pixel -> cleaned pixel
    steps: list[dict] = field(default_factory=list)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
    return np.float32([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]])


def _is_sheet(light: np.ndarray, q: np.ndarray) -> bool:
    """A sheet differs in brightness from what lies around it on every side. A block of text on white paper does not."""
    h, w = light.shape
    centre, d = q.mean(0), 0.02 * max(h, w)
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        n = np.array([a[1] - b[1], b[0] - a[0]]) / (np.linalg.norm(b - a) + 1e-6)
        if n @ (centre - a) < 0:
            n = -n                                      # n points into the sheet
        pts = a + (b - a) * np.linspace(0.08, 0.92, 40)[:, None]
        inner, outer = pts + n * d, pts - n * d
        ok = ((outer >= 0) & (outer < [w, h])).all(1) & ((inner >= 0) & (inner < [w, h])).all(1)
        if ok.sum() < 10:
            continue                                    # this side runs off the photo
        i, o = (light[p[ok, 1].astype(int), p[ok, 0].astype(int)].astype(float) for p in (inner, outer))
        if abs(np.median(i) - np.median(o)) < 12:
            return False
    return True


def find_page(img: np.ndarray, min_area: float = 0.2) -> np.ndarray | None:
    """Corners of a sheet of paper lying on a different background, or None.

    None is the normal answer for a flat scan, where the paper already fills the frame.
    """
    h, w = img.shape[:2]
    scale = 700 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    masks = []
    light = cv2.GaussianBlur(lab[..., 0], (7, 7), 0)
    masks.append(cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    edges = cv2.Canny(light, 40, 120)
    masks.append(cv2.dilate(edges, np.ones((5, 5), np.uint8)))
    best, best_area = None, min_area * sh * sw
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            hull = cv2.convexHull(c)
            area = cv2.contourArea(hull)
            if area <= best_area:
                continue
            for eps in (0.01, 0.02, 0.03, 0.05):
                q = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
                if len(q) == 4:
                    break
            if len(q) != 4 or cv2.contourArea(q) < 0.9 * area:
                continue
            q = order_corners(q)
            m = 0.012 * max(sh, sw)
            on_border = sum(x < m or y < m or x > sw - m or y > sh - m for x, y in q)
            if on_border >= 3 or not _is_sheet(light, q):      # the photo's own frame, or something printed on the page
                continue
            best, best_area = q, area
    if best is None:
        return None
    return best / scale


def warp_page(img: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tl, tr, br, bl = corners
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    # A photo squeezes the far side. When the ratio is close to A4, use A4 so text keeps its shape.
    long_, short = max(w, h), min(w, h)
    if 1.25 < long_ / short < 1.6:
        short = int(round(long_ / 1.4142))
        w, h = (short, long_) if h >= w else (long_, short)
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), M


def noise_level(gray: np.ndarray) -> float:
    """Noise sigma from a Laplacian-type filter, using the median so text strokes do not count."""
    k = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    r = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, k))
    return float(np.median(r) / 0.6745 / 6.0)


def remove_specks(img: np.ndarray) -> np.ndarray:
    """Replace isolated black or white pixels only, so thin strokes and vowel marks survive."""
    med = cv2.medianBlur(img, 3)
    g, m = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.int16) for x in (img, med))
    specks = (np.abs(g - m) > 32).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(specks, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= 5
    small[0] = False
    out = img.copy()
    hit = small[lab]
    out[hit] = med[hit]
    return out


def even_light(img: np.ndarray) -> np.ndarray:
    """Divide by the estimated paper brightness, which removes shadows and colour cast."""
    h, w = img.shape[:2]
    s = 400 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    bg = cv2.GaussianBlur(cv2.medianBlur(bg, 21), (0, 0), 6)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return np.clip(img.astype(np.float32) / np.maximum(bg, 25) * 245, 0, 255).astype(np.uint8)


def skew_angle(img: np.ndarray, limit: float = 12.0) -> float:
    """Degrees to rotate (counter-clockwise positive) so that text rows are level."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = 900 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    m = max(2, int(0.02 * max(ink.shape)))
    ink[:m], ink[-m:], ink[:, :m], ink[:, -m:] = 0, 0, 0, 0
    if not 0.001 < (ink > 0).mean() < 0.4:
        return 0.0
    h, w = ink.shape

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        rows = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR).sum(1, dtype=np.float64) / 255
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    best = 0.0
    for span, step in ((limit, 1.0), (1.0, 0.25), (0.25, 0.05)):
        best = max(np.arange(best - span, best + span + 1e-6, step), key=score)
    return float(best) if score(best) > 1.03 * score(0.0) else 0.0


def rotate(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return out, np.vstack([M, [0, 0, 1]])


def rotate_quarter(img: np.ndarray, clockwise_deg: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    k = (clockwise_deg // 90) % 4
    M = [np.eye(3), [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]], [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
         [[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]]][k]
    return np.ascontiguousarray(np.rot90(img, -k)), np.asarray(M, np.float64)


def clean(img: np.ndarray, *, perspective=True, denoise=True, deskew=True, orientation=None, max_side=2600, min_side=1100) -> Cleaned:
    """Run every step that the image needs. `orientation` maps an image to 0/90/180/270 (its current clockwise turn)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    M, steps = np.eye(3), []
    # Specks go first: resampling would smear them into blobs that look like dots and tone marks.
    if denoise and noise_level(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) > 1.5:
        img = remove_specks(img)
        steps.append({"step": "remove_specks"})
    if perspective:
        q = find_page(img)
        if q is not None:
            q = np.float32(q.mean(0) + (q - q.mean(0)) * 0.988)   # stay just inside the paper edge
            img, m = warp_page(img, q)
            M = m @ M
            steps.append({"step": "perspective", "corners": np.round(q, 1).tolist()})
    big = max(img.shape[:2])
    f = max_side / big if big > max_side else min_side / big if big < min_side else 1.0
    if f != 1.0:
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        M = np.diag([f, f, 1.0]) @ M
        steps.append({"step": "resize", "factor": round(f, 3)})
    if denoise:
        sigma = noise_level(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        bg = np.percentile(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA), [30, 90])
        if sigma > 1.5:
            y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
            y = cv2.fastNlMeansDenoising(y, None, h=min(8, 0.7 * sigma + 0.6), templateWindowSize=5, searchWindowSize=15)
            img = cv2.cvtColor(cv2.merge([y, cv2.medianBlur(cr, 5), cv2.medianBlur(cb, 5)]), cv2.COLOR_YCrCb2BGR)
            steps.append({"step": "denoise", "noise_sigma": round(sigma, 1)})
        if bg[1] < 235 or bg[1] - bg[0] > 12:
            img = even_light(img)
            steps.append({"step": "even_light"})
    if orientation is not None:
        turn = orientation(img)
        if turn:
            img, m = rotate_quarter(img, 360 - turn)
            M = m @ M
            steps.append({"step": "orientation", "was_rotated": turn})
    if deskew:
        a = skew_angle(img)
        if abs(a) >= 0.15:
            img, m = rotate(img, a)
            M = m @ M
            steps.append({"step": "deskew", "degrees": round(a, 2)})
    return Cleaned(img, M, steps)
