import cv2
import numpy as np
import pytest
from docintel import preprocess as P
from docintel import tables as T
from docintel.types import Line


def sheet(w=900, h=1270):
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(120, h - 120, 55):
        cv2.putText(img, "Plain text for testing rows", (90, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def test_tilted_page_is_found_and_flattened():
    page = sheet()
    want = np.float32([[160, 120], [980, 170], [1050, 1400], [90, 1350]])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [900, 0], [900, 1270], [0, 1270]]), want)
    desk = np.full((1550, 1150, 3), (60, 80, 100), np.uint8)
    photo = np.where(cv2.warpPerspective(np.ones_like(page), H, (1150, 1550)) > 0, cv2.warpPerspective(page, H, (1150, 1550)), desk)
    assert np.abs(P.find_page(photo) - want).max() < 15
    c = P.clean(photo)
    corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[900, 1270]]]), c.matrix @ H)[:, 0]
    h, w = c.image.shape[:2]
    assert np.abs(corners - [[0, 0], [w, h]]).max() < 30


def test_flat_scan_is_left_alone():
    img = sheet()
    c = P.clean(img, min_side=100)
    assert c.steps == [] and np.array_equal(c.image, img)


@pytest.mark.parametrize("angle", [-7.0, -1.5, 3.0, 9.0])
def test_skew(angle):
    tilted, _ = P.rotate(sheet(), angle)
    assert P.skew_angle(tilted) == pytest.approx(-angle, abs=0.3)


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_quarter_turn_matrix_matches_pixels(turn):
    img = np.zeros((40, 60, 3), np.uint8)
    img[5, 50] = 255
    out, M = P.rotate_quarter(img, turn)
    x, y, _ = M @ [50, 5, 1]
    assert out[int(y), int(x)].tolist() == [255, 255, 255]


def test_specks_go_but_strokes_stay():
    img = np.full((60, 60, 3), 240, np.uint8)
    img[10, 10] = 0
    cv2.line(img, (20, 40), (50, 40), (0, 0, 0), 2)
    out = P.remove_specks(img)
    assert out[10, 10, 0] > 200 and out[40, 35, 0] < 40


def test_blank_page():
    c = P.clean(np.full((800, 600, 3), 255, np.uint8))
    assert c.image.shape[2] == 3 and T.find_ruled_tables(c.image) == []


def test_ruled_table_with_merged_cell():
    img = np.full((800, 900, 3), 255, np.uint8)
    for y in (100, 160, 220, 280):
        cv2.line(img, (100, y), (700, y), (0, 0, 0), 2)
    for x, y0 in ((100, 100), (300, 160), (500, 160), (700, 100)):          # the first row is one wide cell
        cv2.line(img, (x, y0), (x, 280), (0, 0, 0), 2)
    [t] = T.find_ruled_tables(img)
    assert (t.n_rows, t.n_cols, len(t.cells)) == (3, 3, 7)
    assert (t.cells[0].rowspan, t.cells[0].colspan) == (1, 3)
    T.fill(t, [Line("Heading", .9, "en", "x", (120, 115, 260, 145)), Line("b2", .9, "en", "x", (320, 175, 380, 205))])
    assert t.grid() == [["Heading", "", ""], ["", "b2", ""], ["", "", ""]]


def test_borderless_table_keeps_empty_cells():
    L = lambda s, x, y: Line(s, .9, "en", "x", (x, y, x + 80, y + 20))
    t = T.table_from_alignment((0, 0, 500, 120), [L("Item", 10, 10), L("Qty", 200, 10), L("Price", 400, 10), L("Pen", 10, 50), L("3.00", 400, 50)])
    assert t.grid() == [["Item", "Qty", "Price"], ["Pen", "", "3.00"]]


def test_paragraph_is_not_a_table():
    assert T.table_from_alignment((0, 0, 500, 90), [Line("one line", .9, "en", "x", (0, 0, 480, 20)), Line("two", .9, "en", "x", (0, 40, 480, 60))]) is None
