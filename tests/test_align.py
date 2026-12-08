"""Unit tests for the shift-solving rules in ocr/align.py (no dataset needed).

    python tests/test_align.py        (or: python -m pytest tests)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from ocr.align import solve_shifts  # noqa: E402

# five stacked fields, 20 px high
BOXES = [(100, 40 * i, 300, 20) for i in range(5)]


def test_consistent_matches_are_kept():
    raw = [(5, -3, 0.8)] * 5
    shifts, status = solve_shifts(BOXES, raw)
    assert status == ["matched"] * 5
    assert (shifts == [5, -3]).all()


def test_smooth_bending_is_kept():
    raw = [(2 * i, i, 0.8) for i in range(5)]       # shift grows steadily down the card
    shifts, status = solve_shifts(BOXES, raw)
    assert status == ["matched"] * 5
    assert (shifts == np.array([[2 * i, i] for i in range(5)])).all()


def test_match_on_neighbouring_line_is_replaced():
    raw = [(4, 2, 0.8), (4, 2, 0.8), (4, 42, 0.9), (4, 2, 0.8), (4, 2, 0.8)]  # one field locked onto the next line
    shifts, status = solve_shifts(BOXES, raw)
    assert status[2] == "borrowed"
    assert tuple(shifts[2]) == (4, 2)


def test_weak_match_borrows_from_neighbours():
    raw = [(6, 1, 0.8), (6, 1, 0.8), (-9, 9, 0.2), (6, 1, 0.8), (6, 1, 0.8)]
    shifts, status = solve_shifts(BOXES, raw)
    assert status[2] == "borrowed"
    assert tuple(shifts[2]) == (6, 1)


def test_nothing_trusted_means_no_shift():
    raw = [(7, 7, 0.1)] * 5
    shifts, status = solve_shifts(BOXES, raw)
    assert status == ["none"] * 5
    assert (shifts == 0).all()


def test_two_fields_only_skips_consistency_check():
    boxes = BOXES[:2]
    shifts, status = solve_shifts(boxes, [(3, 3, 0.8), (-3, -3, 0.8)])
    assert status == ["matched", "matched"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
