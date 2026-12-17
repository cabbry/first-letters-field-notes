"""Synthetic, network-free tests of flfn.triage."""
import numpy as np
import pytest

from flfn import triage

UM = 10.0          # 1 mm = 100 px


def _page(n_letters: int, value: int = 230, witness_copy: bool = False, size: int = 2400):
    """A 24 x 24 mm reading with n_letters shapes of 2 x 1 mm (2 mm2) on a 4 mm grid, and its witness."""
    ink = np.full((size, size), 60, np.uint8)
    wit = np.full((size, size), 60, np.uint8)
    k = 0
    for r in range(200, size - 200, 400):
        for c in range(200, size - 300, 400):
            if k == n_letters:
                break
            ink[r:r + 100, c:c + 200] = value
            if witness_copy:
                wit[r:r + 100, c:c + 200] = value
            k += 1
    return ink, wit


def test_candidate():
    ink, wit = _page(16)
    r = triage.triage(ink, wit, UM)
    assert r["verdict"] == "candidate"
    assert r["best_square"]["count"] >= 10 and r["strict"] == 16
    assert r["inked"] == "A"


def test_direction_is_found_when_swapped():
    ink, wit = _page(16)
    r = triage.triage(wit, ink, UM)
    assert r["inked"] == "B" and r["verdict"] == "candidate"


def test_reject_when_witness_marks_as_much():
    ink, wit = _page(16, witness_copy=True)
    r = triage.triage(ink, wit, UM)
    assert r["verdict"] == "reject"
    assert "witness" in r["reasons"][0]


def test_borderline_and_below():
    assert triage.triage(*_page(8), UM)["verdict"] == "borderline"
    assert triage.triage(*_page(3), UM)["verdict"] == "below the count"


def test_threshold_per_model():
    ink, wit = _page(16, value=160)               # reader-v3-like: letters around 160, under Argus V3's 190
    assert triage.triage(ink, wit, UM, model="argus-v3")["best_square"]["count"] == 0
    assert triage.triage(ink, wit, UM, model="reader-v3")["verdict"] == "candidate"
    with pytest.raises(ValueError):
        triage.triage(ink, wit, UM, model="unknown")
    assert triage.triage(ink, wit, UM, model="unknown", thr_shapes=127)["verdict"] == "candidate"


def test_empty_reading_is_rejected():
    z = np.zeros((500, 500), np.uint8)
    assert triage.triage(z, z, UM)["verdict"] == "reject"


def test_summary_has_no_arrays(tmp_path):
    ink, wit = _page(12)
    r = triage.triage(ink, wit, UM)
    s = triage.summary(r)
    assert all(not isinstance(v, np.ndarray) for v in s.values())
    assert len(s["strict_shapes"]) == 12
    p = triage.board(r, UM, str(tmp_path / "b.jpg"))
    assert (tmp_path / "b.jpg").stat().st_size > 1000 and p.endswith("b.jpg")
