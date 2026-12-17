"""Synthetic, network-free tests for flfn.evaluate (and the post-hoc surface mask of flfn.ink)."""
import numpy as np
import pytest
from scipy import ndimage

from flfn import evaluate
from flfn.config import HALF_OFFSET


def smooth_field(shape, sigma=3.0, seed=0):
    x = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), sigma)
    return ((x - x.min()) / (x.max() - x.min()) * 255).astype(np.float32)


def test_correlate_full_and_half_resolution():
    ref = smooth_field((60, 60))
    full = np.kron(ref, np.ones((2, 2), np.float32))            # full-resolution reading whose [::2, ::2] is ref
    mask = np.ones(ref.shape, bool)
    assert evaluate.correlate(full, ref, mask) == pytest.approx(1.0, abs=1e-6)
    assert evaluate.correlate(ref, ref, mask, half=False) == pytest.approx(1.0, abs=1e-6)
    assert evaluate.correlate(-full, ref, mask) == pytest.approx(-1.0, abs=1e-6)


def test_block_diff_sign_and_count():
    ref = smooth_field((60, 60), seed=1)
    noisy = ref + 3 * smooth_field((60, 60), sigma=1.0, seed=2)
    up = lambda x: np.kron(x, np.ones((2, 2), np.float32))
    mask = np.ones(ref.shape, bool)
    mean, se, n = evaluate.block_diff(up(noisy), up(ref), ref, mask, block=20)
    assert n == 9
    assert mean > 0 and np.isfinite(se)


def test_best_shift_and_mirror():
    ours = smooth_field((128, 128), sigma=2.0, seed=3)
    official = np.roll(ours, (10, -7), axis=(0, 1))
    score, di, dj = evaluate.best_shift(ours, official, max_shift=30)
    assert (di, dj) == (10, -7) and score > 0.9
    mirrored = np.roll(ours[:, ::-1], (4, 5), axis=(0, 1))
    with_mirror = evaluate.similarity(ours, mirrored, max_shift=30)
    without = evaluate.similarity(ours, mirrored, max_shift=30, mirror=False)
    assert with_mirror > 0.9 and without < 0.5


def test_zscore_ensemble_and_geometric_pair():
    mask = np.ones((20, 20), bool)
    a = smooth_field((20, 20), seed=4).astype(np.uint8)
    b = smooth_field((20, 20), seed=5).astype(np.uint8)
    za, zb = evaluate.zscore_ensemble([(a, b), (a, b)], mask)
    assert za[mask].mean() == pytest.approx(0, abs=1e-5) and za[mask].std() == pytest.approx(1, abs=1e-4)
    assert zb.shape == a.shape
    g = evaluate.geometric_pair(a, a)
    assert np.allclose(g, a / 255.0, atol=1e-6)


def test_stroke_width_of_a_bar():
    img = np.zeros((200, 200), np.uint8)
    img[20:180, 20:180] = 60                                     # papyrus
    img[40:160, 90:110] = 250                                    # a 20 px wide stroke
    w = evaluate.stroke_width(img, um=10.0, min_area_mm2=0.01)
    assert 180 <= w <= 240
    assert evaluate.edge_spread(img, um=10.0, min_area_mm2=0.01) > 0


def flat_mesh(step=20, n=12, z=50.0):
    a, b = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    return np.stack([np.full_like(a, z), a * step, b * step]), np.ones((n, n), bool)


def our_grid(h=60, w=60, z=50.0, y0=10, x0=10):
    p, q = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    return np.stack([np.full_like(p, z), y0 + 2 * p, x0 + 2 * q]).astype(np.float32)


@pytest.mark.parametrize("axis", [0, 1])
def test_reference_on_grid_flat_pair(axis):
    nodes, valid = flat_mesh()
    yy, xx = np.mgrid[0:240, 0:240].astype(np.float32)
    pred = yy if axis == 0 else xx                               # official reading = its own row (or column) index
    P = our_grid()
    present = np.ones(P.shape[1:], bool)
    ref, good, near = evaluate.reference_on_grid((nodes, valid), pred, P, present, window=150, node_step=20)
    k = HALF_OFFSET                                              # reading pixel p sits on P[:, p + k]
    expected = (10 + 2 * (np.arange(60 - k) + k)).astype(np.float32)
    got = ref[:60 - k, :60 - k]
    exp = expected[:, None] if axis == 0 else expected[None, :]
    assert np.abs(got - exp).max() <= 1.0                       # int truncation of node * step can lose one pixel
    assert good[:60 - k, :60 - k].all() and not good[60 - k:].any() and not good[:, 60 - k:].any()
    assert (near == good).all()


def test_reference_on_grid_off_mesh_is_not_near():
    nodes, valid = flat_mesh()
    pred = np.ones((240, 240), np.float32)
    P = our_grid(z=60.0)                                         # 10 voxels off the official mesh along its normal
    ref, good, near = evaluate.reference_on_grid((nodes, valid), pred, P, np.ones(P.shape[1:], bool), window=150, node_step=20)
    assert good.any() and not near.any()


def test_mask_off_surface_post_hoc():
    from flfn.ink import mask_off_surface, selected_layers
    ct = np.zeros((31, 8, 8), np.uint8)
    ct[:, :4] = 100
    ct[0, 6] = 100                                               # only outside the model's centre window
    reading = np.full((8, 8), 200, np.uint8)
    out = mask_off_surface(reading, ct, model_depth=17)
    assert (out[:4] == 200).all() and (out[4:] == 0).all()
    assert (mask_off_surface(reading, ct)[6] == 200).all()      # all layers selected: row 6 has data
    assert list(selected_layers(31, None, 17)) == list(range(7, 24))
    assert list(selected_layers(31, (5, 22))) == list(range(5, 22))
