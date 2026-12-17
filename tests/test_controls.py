"""Synthetic, network-free tests of the controls."""
import numpy as np
import pytest

from flfn.controls import banding, cross_section, scan_contrast, shapes, witness
from flfn import viz

UM = 10.0          # 1 mm = 100 px


def test_witness_ratio_and_direction():
    rng = np.random.default_rng(0)
    a = np.where(rng.random((400, 400)) < 0.20, 200, 50).astype(np.uint8)
    b = np.where(rng.random((400, 400)) < 0.05, 200, 50).astype(np.uint8)
    m = np.ones(a.shape, bool)
    assert witness.marked_fraction(a, m) == pytest.approx(20, abs=1)
    assert witness.witness_ratio(a, b, m) == pytest.approx(4, rel=0.15)
    d, ink, wit = witness.inked_direction(b, a)
    assert d == "B" and ink is a and wit is b
    c = np.where(rng.random((400, 400)) < 0.03, 200, 50).astype(np.uint8)
    t = witness.marked_tiles(a, c, m, tile=200)
    assert len(t) == 4 and all(x["marked"] for x in t)
    assert not any(x["marked"] for x in witness.marked_tiles(a, a, m, tile=200))


def _blob(img, r, c, h, w, v=230):
    img[r:r + h, c:c + w] = v


def _synthetic_reading():
    """Reading with: three letter-size shapes on one row, a tiny one, a huge one, and a letter-size one also marked by the witness."""
    H, W = 1600, 2000
    ink = np.full((H, W), 60, np.uint8)
    wit = np.full((H, W), 60, np.uint8)
    for c in (200, 600, 1000):                  # 2.0 x 1.0 mm = 2 mm2 each, centres 4 mm apart on row 300
        _blob(ink, 250, c, 100, 200)
    _blob(ink, 700, 200, 60, 60)                # 0.36 mm2: kept as a shape, not letter size
    _blob(ink, 800, 800, 600, 600)              # 36 mm2: too large
    _blob(ink, 700, 1600, 100, 200)             # letter size but marked by the witness too
    _blob(wit, 700, 1600, 100, 200)
    ct = np.full((31, H, W), 100, np.uint8)
    return ink, wit, ct


def test_size_rule_and_strict_count():
    assert shapes.size_rule(2.0, 2.0)
    assert not shapes.size_rule(1.2, 2.0) and not shapes.size_rule(5.0, 4.0) and not shapes.size_rule(3.0, 9.0) and not shapes.size_rule(2.0, 0.8)
    ink, wit, ct = _synthetic_reading()
    r = shapes.strict_count(ink, wit, ct, UM)
    assert r["n_shapes"] == 6
    assert r["letter_size"] == 5                # the three, the huge one and the witnessed one
    assert r["strict"] == 3
    big = [t for t in r["shapes"] if t["mm2"] > 30][0]
    assert not big["strict"] and big["letter"]
    witnessed = [t for t in r["shapes"] if t["witness_pct"] and t["witness_pct"] > 50][0]
    assert not witnessed["strict"]
    assert r["best_square_strict"]["count"] == 3
    rows = shapes.rows([t for t in r["shapes"] if t["strict"]], 0.0, UM)
    assert len(rows) == 1 and len(rows[0]["numbers"]) == 3


def test_scan_contrast_sign():
    H, W = 600, 900
    reading = np.full((H, W), 60, np.uint8)
    ct = np.full((31, H, W), 100, np.uint8)
    _blob(reading, 250, 150, 100, 100)
    ct[:, 250:350, 150:250] = 120               # denser under the first shape
    _blob(reading, 250, 600, 100, 100)
    ct[:, 250:350, 600:700] = 80                # less dense under the second
    lab, res = scan_contrast.shape_contrasts(ct, reading, 190, UM)
    res.sort(key=lambda r: r["center"][1])
    assert len(res) == 2
    assert res[0]["scan_pct"] > 15 and res[0]["grade"] == "green"
    assert res[1]["scan_pct"] < -15 and res[1]["grade"] == "red"
    s = scan_contrast.summarize(res)
    assert s["green"] == 1 and s["red"] == 1


def test_banding_stripes(tmp_path):
    rng = np.random.default_rng(1)
    h, w = 600, 600                             # half-resolution reading
    rows = np.arange(h)[:, None]
    stripes = (rows % 200) < 60
    half = np.where((stripes & (rng.random((h, w)) < 0.6)) | (rng.random((h, w)) < 0.03), 200, 60).astype(np.uint8)
    full = np.kron(half, np.ones((2, 2), np.uint8))
    off = 5
    ii, jj = np.mgrid[0:h + off, 0:w + off].astype(np.float32)
    P = np.stack([ii, 0.3 * jj + 50, jj])       # z grows with rows: lines run along columns
    np.save(tmp_path / "P.npy", P)
    np.save(tmp_path / "present.npy", np.ones((h + off, w + off), bool))
    r = banding.line_test(str(tmp_path), full, offset=off)
    assert r["inked"]["ratio_0"] > 3
    assert abs(r["inked"]["angle_max"]) <= 10


def test_banding_isotropic_noise():
    rng = np.random.default_rng(2)
    h, w = 800, 800
    m = np.where(rng.random((h, w)) < 0.2, 200, 60).astype(np.uint8)
    ok = np.ones((h, w), bool)
    pct, r = banding.angle_sweep(m, ok, np.array([1.0, 0.0]))
    assert pct == pytest.approx(20, abs=1)
    assert 0.5 < np.nanmedian(r) < 2.0


def test_orientation_rule():
    ii, jj = np.mgrid[0:20, 0:20].astype(float)
    P = np.stack([np.full_like(ii, 100.0), ii, jj])        # rows along y, columns along x
    n = viz.surface_normal_direction(P)
    assert np.allclose(np.abs(n), [1, 0, 0])
    assert viz.orientation(P, n) is True
    assert viz.orientation(P, -n) is False
    assert viz.orientation(P, "B", normals=n) is False


class _ArrayLevel:
    """Stand-in for flfn.remote.Level over an in-memory volume."""

    def __init__(self, a, chunks=(32, 32, 32)):
        self.a, self.shape, self.chunks, self.dtype = a, a.shape, chunks, a.dtype

    def read(self, z0, z1, y0, y1, x0, x1):
        return self.a[z0:z1, y0:y1, x0:x1]


def test_cross_section_on_stacked_sheets(tmp_path):
    z = np.arange(128)[:, None, None]
    vol = np.broadcast_to(np.where((z % 12) < 5, 200, 30), (128, 128, 128)).astype(np.uint8).copy()
    lv = _ArrayLevel(vol)
    c0 = np.array([64.0, 64.0, 64.0])
    e1, e2 = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])     # sheet plane y-x, normal along z
    cnt = cross_section.cross_sections(lv, c0, e1, e2, 40, 30, UM, count_only=True)
    assert cnt["chunks"] > 0
    jj, kk = np.mgrid[-50:51, -50:51].astype(np.float32)
    P = np.stack([np.full_like(jj, 64.0), 64 + jj, 64 + kk])
    res = cross_section.cross_sections(lv, c0, e1, e2, 40, 30, UM, surfaces=[("plane", P, np.ones(jj.shape, bool))], out=str(tmp_path))
    reg = res["sections"]["e2"]["regularity"]
    assert reg is not None and reg["coherence"] > 0.8 and reg["deviation_deg"] < 5
