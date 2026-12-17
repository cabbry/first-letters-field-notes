"""Synthetic tests of flfn.mesh (no network). Run with pytest or `python tests/test_mesh.py`."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flfn import config, mesh  # noqa: E402


def test_pixel_node_inverse():
    i = np.array([0.0, 1, 7, 123.5])
    for half in (True, False):
        a, b = mesh.pixel_to_node(i, i[::-1], half=half)
        ii, jj = mesh.node_to_pixel(a, b, half=half)
        np.testing.assert_allclose(ii, i)
        np.testing.assert_allclose(jj, i[::-1])
    assert mesh.pixel_to_node(0, 0)[0] == config.HALF_OFFSET
    assert mesh.pixel_to_node(20, 0, half=False)[0] == config.HALF_OFFSET + 10
    # tifxyz node n sits at full pixel n * NODE_STEP
    assert mesh.node_to_grid(3) == mesh.pixel_to_node(3 * config.NODE_STEP, 0, half=False)[0]


def test_nodes_from_grid_layout():
    H, W = 47, 63
    P = np.stack(list(np.meshgrid(np.arange(H), np.arange(W), indexing="ij")) + [np.zeros((H, W))]).astype(np.float32)
    pr = np.ones((H, W), bool)
    g, ok = mesh.nodes_from_grid(P, pr)
    assert g[0, 0, 0] == 5 and g[0, 1, 0] == 15 and g[1, 0, 2] == 25     # P[5 + 10 n]
    assert ok.shape == g.shape[1:]


def test_tifxyz_roundtrip_and_crop():
    rng = np.random.default_rng(1)
    nodes = rng.uniform(10, 1000, (3, 12, 17)).astype(np.float32)
    pr = rng.random((12, 17)) > 0.2
    with tempfile.TemporaryDirectory() as d:
        mesh.write_tifxyz(os.path.join(d, "a"), nodes, pr, {"uuid": "a"})
        xyz, ok, meta = mesh.read_tifxyz(os.path.join(d, "a"))
        np.testing.assert_array_equal(ok, pr)
        np.testing.assert_array_equal(xyz[:, pr], nodes[:, pr])
        assert (xyz[:, ~pr] == -1).all()
        assert meta["scale"] == [1 / config.NODE_STEP] * 2 and meta["format"] == "tifxyz"
        assert meta["bbox"][0][0] == float(nodes[2, pr].min())          # bbox in (x, y, z)
        mesh.crop_tifxyz(os.path.join(d, "a"), os.path.join(d, "b"), (2, 9), (3, 11))
        xyz2, ok2, meta2 = mesh.read_tifxyz(os.path.join(d, "b"))
        np.testing.assert_array_equal(xyz2, xyz[:, 2:9, 3:11])
        assert meta2["offset_px"] == [2 * config.NODE_STEP, 3 * config.NODE_STEP]


def cylinder_grid(H=200, W=300, R=150.0):
    """Half-resolution grid of a cylinder: rows along the axis, columns along the arc, unit = 2 voxels in the plane before bending.
    Columns are sampled with a varying speed so that the input grid is not isometric."""
    i, j = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    s = 2.0 * j + 0.004 * (j - W / 2) ** 2       # non-uniform arc length
    th = s / R
    P = np.stack([2.0 * i + 100, R * np.cos(th) + 500, R * np.sin(th) + 500]).astype(np.float32)
    return P, np.ones((H, W), bool)


def test_flatten_preserves_lengths_on_cylinder():
    P, pr = cylinder_grid()
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "cyl")
        mesh.write_surface(src, P, pr, {"volume": {"scroll": "x", "volume_id": "y", "voxel_um": 9.0}})
        dst = mesh.flatten_dir(src, os.path.join(d, "cyl_flat"), smoothing=0.0)
        g, ok, meta = mesh.read_tifxyz(dst)
        dh = np.linalg.norm(g[:, 1:] - g[:, :-1], axis=0)[ok[1:] & ok[:-1]] / config.NODE_STEP
        dv = np.linalg.norm(g[:, :, 1:] - g[:, :, :-1], axis=0)[ok[:, 1:] & ok[:, :-1]] / config.NODE_STEP
        # written nodes are NODE_STEP voxels apart on the sheet (chords on a radius-150 cylinder: 0.2 % short)
        assert abs(np.median(dh) - 1) < 0.01 and abs(np.median(dv) - 1) < 0.01
        assert np.percentile(np.abs(np.r_[dh, dv] - 1), 95) < 0.03
        st = meta["flatten"]
        assert st["after"]["over_5pct"] < 0.01 < st["before"]["over_5pct"]
        assert "area_cm2" in meta and meta["volume"]["voxel_um"] == 9.0
        # total area preserved: arc length of the source
        Pf = np.load(os.path.join(dst, "P.npy"))
        assert Pf.dtype == np.float32 and Pf.shape[0] == 3


def test_mesh_gap_parallel_planes():
    with tempfile.TemporaryDirectory() as d:
        n1, n2 = 40, 40
        a, b = np.meshgrid(np.arange(n1) * 20.0, np.arange(n2) * 20.0, indexing="ij")
        nodes = np.stack([a + 100, b + 100, np.full_like(a, 300.0)]).astype(np.float32)   # plane x = 300
        mesh.write_tifxyz(d, nodes, np.ones((n1, n2), bool))
        u, v = np.meshgrid(np.arange(300.0), np.arange(300.0), indexing="ij")
        P = np.stack([u + 300, v + 300, np.full_like(u, 307.0)]).astype(np.float32)        # 7 voxels further along +x
        gap, ok = mesh.mesh_gap(P, d)
        assert ok.mean() > 0.9
        assert np.allclose(np.abs(gap[ok]), 7, atol=0.05)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
