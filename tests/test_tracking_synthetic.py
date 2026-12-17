"""Synthetic tests of sampling and tracking (no network). Run with pytest or `python tests/test_tracking_synthetic.py`."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flfn import remote, sampling, tracking  # noqa: E402


class ArrayLevel:
    """In-memory stand-in for remote.Level."""

    def __init__(self, a, chunks=(64, 64, 64)):
        self.a, self.shape, self.chunks, self.dtype = a, a.shape, chunks, a.dtype
        self.reads = 0

    def read(self, z0, z1, y0, y1, x0, x1):
        self.reads += 1
        return self.a[z0:z1, y0:y1, x0:x1].copy()


AXIS = (200.0, -400.0)          # cylinder axis (y, x), along z
RADIUS = 600.0


def cylinder_volume(shape=(320, 400, 400), radii=(RADIUS, RADIUS + 30), half_thick=1.5):
    """Prediction-like volume: 255 on thin cylindrical sheets around a vertical axis outside the volume."""
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    r = np.sqrt((y - AXIS[0]) ** 2 + (x - AXIS[1]) ** 2)
    out = np.zeros(shape, np.uint8)
    for R in radii:
        out[np.broadcast_to(np.abs(r - R) < half_thick, shape)] = 255
    return out


def test_read_frame_linear():
    zz, yy, xx = np.meshgrid(np.arange(40), np.arange(40), np.arange(40), indexing="ij")
    lv = ArrayLevel((zz + 2 * yy + xx).astype(np.float32))
    c0 = np.array([20.0, 20.0, 20.0], np.float32)
    e1, e2, n = np.eye(3, dtype=np.float32)[[0, 1, 2]]
    us = np.arange(-5, 5, 2, dtype=np.float32) + 0.5
    ws = np.arange(-3, 4, dtype=np.float32)
    out = sampling.read_frame(lv, c0, e1, e2, n, us, us, ws)
    uu, vv, ww = np.meshgrid(us, us, ws, indexing="ij")
    np.testing.assert_allclose(out, (20 + uu) + 2 * (20 + vv) + (20 + ww), atol=1e-3)


def test_read_points_matches_box():
    rng = np.random.default_rng(0)
    lv = ArrayLevel(rng.integers(0, 255, (128, 128, 128)).astype(np.uint8), chunks=(32, 32, 32))
    # an oblique thin slab
    u, v = np.meshgrid(np.arange(60.0), np.arange(60.0), indexing="ij")
    pts = np.stack([20 + 0.7 * u, 30 + 0.3 * u + 0.8 * v, 40 + 0.2 * v + 0.1 * u]).astype(np.float32)
    vals, n = sampling.read_points(lv, pts)
    _, n2 = sampling.read_points(lv, pts, count_only=True)
    from scipy import ndimage
    ref = ndimage.map_coordinates(lv.a, pts, order=1, output=np.float32)
    np.testing.assert_allclose(vals, ref, atol=1e-4)
    assert n == n2 == len(sampling.chunks_crossed(lv, pts)) and n < 64


def test_fit_frame_on_cylinder():
    lv = ArrayLevel(cylinder_volume())
    c = (160.0, 200.0, 200.0)
    f = sampling.fit_frame(lv, c)
    assert f is not None
    c0, e1, e2, n = f
    assert abs(c0[2] - 200) < 2.5                       # centre on the inner sheet (x = 200 at y = 200)
    assert abs(abs(n[2]) - 1) < 0.02 and abs(abs(e1[0]) - 1) < 0.02
    assert n @ np.array([0, 0, 1.0]) > 0               # towards the volume axis (x = 200)
    # mirror caveat: default frame is left-handed in (z, y, x), right_handed flips e2 only
    np.testing.assert_allclose(e2, np.cross(n, e1), atol=1e-5)
    _, e1r, e2r, nr = sampling.fit_frame(lv, c, right_handed=True)
    np.testing.assert_allclose(e2r, -e2, atol=1e-5)


def test_structure_slopes_tilted_plane():
    U, W = 40, 61
    u, v, w = np.meshgrid(np.arange(U) * 2.0, np.arange(U) * 2.0, np.arange(W), indexing="ij")
    h = 30 + 0.3 * (u - U) - 0.2 * (v - U)              # slopes per voxel
    S = 255 * np.exp(-0.5 * ((w - h) / 4.0) ** 2)      # wide ridge: the estimate is biased upwards on thin ridges
    su, sv, _ = tracking.structure_slopes(S.astype(np.float32))
    m = (slice(10, 30), slice(10, 30), 30)
    assert abs(np.median(su[m]) - 0.3) < 0.04 and abs(np.median(sv[m]) + 0.2) < 0.03


def test_track_ridge_wavy_sheet_with_hole_and_neighbour():
    U, wm = 64, 40
    W = 2 * wm + 1
    a, b = np.meshgrid(np.arange(U), np.arange(U), indexing="ij")
    h_true = wm + 6 * np.sin(a / 12.0) + 4 * np.cos(b / 15.0)
    w = np.arange(W)[None, None, :]
    S = 255 * np.exp(-0.5 * ((w - h_true[..., None]) / 1.2) ** 2)
    S += 255 * np.exp(-0.5 * ((w - h_true[..., None] - 18) / 1.2) ** 2)   # neighbour sheet
    S[20:30, 35:45] = 0                                                    # hole
    h, q = tracking.track_ridge(S.astype(np.float32), wm)
    assert h is not None
    err = np.abs(h + wm - h_true)
    assert (q > 0).mean() > 0.9
    assert np.median(err) < 0.5 and (err < 2).mean() > 0.97


def test_track_curved_sheet():
    lv = ArrayLevel(cylinder_volume())
    tr = tracking.track(lv, (160.0, 200.0, 200.0), size=192, wm=40, curved=True)
    assert tr is not None and tr["cover"] > 0.8
    P, pr = tr["P"], tr["present"]
    r = np.sqrt((P[1] - AXIS[0]) ** 2 + (P[2] - AXIS[1]) ** 2)
    assert np.median(np.abs(r[pr] - RADIUS)) < 1.0          # on the inner sheet, not the outer one 30 voxels away
    assert (np.abs(r[pr] - RADIUS) < 2.5).mean() > 0.95
    assert np.allclose(np.linalg.norm(tr["nl"], axis=0), 1, atol=1e-4)


def test_level_disk_cache_without_network():
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "some", "array.zarr", "0")
        os.makedirs(folder)
        meta = {"shape": [8, 8, 8], "chunks": [4, 4, 4], "dtype": "|u1", "fill_value": 0, "compressor": None, "dimension_separator": "/"}
        json.dump(meta, open(os.path.join(folder, "zarray.json"), "w"))
        full = np.arange(512, dtype=np.uint8).reshape(8, 8, 8)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    name = os.path.join(folder, "%d.%d.%d" % (i, j, k))
                    if (i, j, k) == (1, 1, 1):
                        open(name, "wb").close()        # marker of an absent chunk
                    else:
                        open(name, "wb").write(full[4 * i:4 * i + 4, 4 * j:4 * j + 4, 4 * k:4 * k + 4].tobytes())
        lv = remote.Level("some/array.zarr", 0, cache=d, bucket="http://invalid.invalid/")
        out = lv.read(0, 8, 0, 8, 0, 8)
        exp = full.copy()
        exp[4:, 4:, 4:] = 0
        np.testing.assert_array_equal(out, exp)
        s = lv.stats()
        assert s["cache_hits"] == 8 and s["network_bytes"] == 0 and lv.present((1, 1, 1))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
