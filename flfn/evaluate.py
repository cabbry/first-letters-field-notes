"""Scoring readings: against a known reading on another mesh, between models, and without ground truth.

- ``reference_on_grid`` carries an official reading (on its own tifxyz mesh) onto our half-resolution surface grid.
- ``correlate`` / ``block_diff`` score a full-resolution reading against that reference (smoothed Pearson correlation; paired per-block
  differences with a standard error).
- ``zscore_ensemble`` / ``geometric_pair`` combine model families.
- ``best_shift`` / ``similarity`` compare two readings of the same place up to a shift and a left-right mirror.
- ``stroke_width``, ``edge_spread``, ``stroke_stats`` and ``local_focus`` measure sharpness and depth without ground truth.
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from flfn.mesh import pixel_to_node, read_tifxyz

_g = ndimage.gaussian_filter


def half_grid(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Every second pixel of a full-resolution image, zero-padded or cropped to ``shape`` (the half-resolution grid of P)."""
    h, w = shape
    return np.pad(x[::2, ::2], ((0, h), (0, w)))[:h, :w].astype(np.float32)


def _shift_to_reading(a: np.ndarray, offset: int | None) -> np.ndarray:
    """Values on the P grid -> values on the half-resolution reading grid (half-resolution pixel p sits on node p + offset)."""
    h, w = a.shape
    if offset is None:
        ni, nj = pixel_to_node(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), half=True)
        ni, nj = np.rint(np.asarray(ni)).astype(int), np.rint(np.asarray(nj)).astype(int)
    else:
        ni, nj = np.arange(h) + offset, np.arange(w) + offset
    vi, vj = (ni >= 0) & (ni < h), (nj >= 0) & (nj < w)
    out = np.zeros_like(a)
    out[np.ix_(vi, vj)] = a[np.ix_(ni[vi], nj[vj])]
    return out


def reference_on_grid(official_tifxyz, official_reading, P: np.ndarray, present: np.ndarray, offset: int | None = None, max_lateral: float = 3,
                      max_normal: float = 3, window: int = 1400, node_step: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official reading carried onto our surface grid, aligned with our half-resolution readings (``reading[::2, ::2]``).

    official_tifxyz: tifxyz folder (or ``(nodes (3, h, w) zyx, present)``) of the mesh the official reading was rendered on;
    official_reading: that reading (array or tif path), one pixel per voxel along the mesh, node n at pixel ``n * node_step``;
    P, present: our surface (3, H, W) zyx at half resolution.
    The official mesh is resampled every 2 voxels within ``window`` voxels of the node nearest to our centre; each point of P takes the
    reading of the nearest resampled point if it lies within ``max_lateral`` voxels sideways. Returns (ref float32, good = comparable and
    present, near = good and within ``max_normal`` voxels of the official mesh along its normal), shifted onto the reading grid
    (``mesh.pixel_to_node``; or by ``offset`` nodes if given)."""
    if isinstance(official_tifxyz, (str, os.PathLike)):
        nodes, valid, meta = read_tifxyz(official_tifxyz)
        if node_step is None and meta and "scale" in meta:
            node_step = float(round(1.0 / float(meta["scale"][0])))
    else:
        nodes, valid = official_tifxyz[:2]
    node_step = 20.0 if node_step is None else node_step
    valid = np.asarray(valid, bool)
    xyz = [np.asarray(c, np.float32) for c in nodes]
    pred = tifffile.imread(official_reading) if isinstance(official_reading, (str, os.PathLike)) else np.asarray(official_reading)
    gi, gj = np.nonzero(valid)
    coarse = cKDTree(np.stack([a[valid] for a in xyz], 1))
    h, w = present.shape
    _, n0 = coarse.query(P[:, h // 2, w // 2])
    i, j = gi[n0], gj[n0]
    rr, cc = np.meshgrid(i + np.arange(-window, window, 2) / node_step, j + np.arange(-window, window, 2) / node_step, indexing="ij")
    ok = (rr >= 0) & (cc >= 0) & (rr < xyz[0].shape[0] - 1) & (cc < xyz[0].shape[1] - 1)
    M = np.stack([ndimage.map_coordinates(a, [rr, cc], order=1) for a in xyz])
    ok &= ndimage.map_coordinates(valid.astype(np.float32), [rr, cc], order=0) > 0
    nrm = np.cross(np.gradient(M, axis=1), np.gradient(M, axis=2), axis=0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=0), 1e-6)
    keep = ok.ravel()
    Mf, nf = M.reshape(3, -1).T[keep], nrm.reshape(3, -1).T[keep]
    Q = P.reshape(3, -1).T
    dist, idx = cKDTree(Mf).query(Q)
    sd = ((Q - Mf[idx]) * nf[idx]).sum(1)
    lat = np.sqrt(np.maximum(dist ** 2 - sd ** 2, 0))
    pi, pj = (rr.ravel()[keep][idx] * node_step).astype(int), (cc.ravel()[keep][idx] * node_step).astype(int)
    ins = (pi >= 0) & (pj >= 0) & (pi < pred.shape[0]) & (pj < pred.shape[1]) & (lat < max_lateral)
    ref = np.where(ins, pred[np.clip(pi, 0, pred.shape[0] - 1), np.clip(pj, 0, pred.shape[1] - 1)], 0).reshape(h, w).astype(np.float32)
    good = ins.reshape(h, w) & present
    near = good & (np.abs(sd.reshape(h, w)) < max_normal)
    return _shift_to_reading(ref, offset), _shift_to_reading(good, offset), _shift_to_reading(near, offset)


def correlate(reading: np.ndarray, ref: np.ndarray, mask: np.ndarray, smooth: float = 2, half: bool = True) -> float:
    """Pearson correlation of the smoothed reading and reference over ``mask``. ``half``: the reading is full resolution, ref on the half grid."""
    x = half_grid(reading, ref.shape) if half else reading.astype(np.float32)
    return float(np.corrcoef(_g(x, smooth)[mask], _g(ref.astype(np.float32), smooth)[mask])[0, 1])


def block_correlations(reading: np.ndarray, ref: np.ndarray, mask: np.ndarray, block: int = 150, smooth: float = 2, half: bool = True,
                       min_ref_std: float = 1.0) -> np.ndarray:
    """Correlation in each ``block`` x ``block`` block (150 half-resolution pixels = 2.8 mm at 9.4 um) that is more than half covered by the
    mask and where the reference varies (std > ``min_ref_std``)."""
    h, w = mask.shape
    x = _g(half_grid(reading, ref.shape) if half else reading.astype(np.float32), smooth)
    rs = _g(ref.astype(np.float32), smooth)
    out = []
    for i0 in range(0, h - block + 1, block):
        for j0 in range(0, w - block + 1, block):
            s = np.s_[i0:i0 + block, j0:j0 + block]
            m = mask[s]
            if m.sum() > 0.5 * block * block and rs[s][m].std() > min_ref_std:
                out.append(np.corrcoef(x[s][m], rs[s][m])[0, 1])
    return np.array(out)


def block_diff(a: np.ndarray, b: np.ndarray, ref: np.ndarray, mask: np.ndarray, block: int = 150, **kwargs) -> tuple[float, float, int]:
    """Paired per-block difference of correlation with the reference, ``b - a``: (mean, standard error, number of blocks)."""
    d = block_correlations(b, ref, mask, block, **kwargs) - block_correlations(a, ref, mask, block, **kwargs)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int(len(d))


def _unit(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255 if np.issubdtype(x.dtype, np.integer) else x.astype(np.float32)


def zscore_ensemble(readings: Sequence, mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """Mean of per-family z-scores. Each item is one family's readings ``(A, B, ...)`` (or a single array); every direction is scaled with the
    mean and std of the family's first direction over ``mask``. Returns one ensemble per direction."""
    fams = [tuple(r) if isinstance(r, (tuple, list)) else (r,) for r in readings]
    zs = []
    for fam in fams:
        f = [_unit(x) for x in fam]
        mu, sd = f[0][mask].mean(), max(f[0][mask].std(), 1e-6)
        zs.append([(x - mu) / sd for x in f])
    return tuple(np.mean([z[k] for z in zs], 0) for k in range(min(len(z) for z in zs)))


def geometric_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geometric mean of two probability maps (0..1; uint8 maps are scaled by 1/255)."""
    return np.sqrt(_unit(a) * _unit(b))


def best_shift(ours: np.ndarray, official: np.ndarray, max_shift: int = 120, smooth: float = 4) -> tuple[float, int, int]:
    """Maximum normalised circular cross-correlation over shifts up to ``max_shift`` px: (score, di, dj), official ~ ours shifted by (di, dj)."""
    x = _g(official.astype(np.float32), smooth)
    y = _g(ours.astype(np.float32), smooth)
    x -= x.mean()
    y -= y.mean()
    c = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(x) * np.conj(np.fft.rfft2(y)), s=x.shape)) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9)
    mi, mj = x.shape[0] // 2, x.shape[1] // 2
    i0, j0 = max(mi - max_shift, 0), max(mj - max_shift, 0)
    win = c[i0:mi + max_shift + 1, j0:mj + max_shift + 1]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    return float(win.max()), int(i + i0 - mi), int(j + j0 - mj)


def similarity(ours: np.ndarray, official: np.ndarray, max_shift: int = 120, mirror: bool = True, smooth: float = 4) -> float:
    """Best shifted correlation of our reading with the official one (same size windows), also trying ours mirrored left-right."""
    cands = [ours, ours[:, ::-1]] if mirror else [ours]
    return max(best_shift(np.ascontiguousarray(o), official, max_shift, smooth)[0] for o in cands)


def _strokes(x: np.ndarray, threshold: float, min_px: int):
    m = x > 0
    bw = (x > threshold) & m
    lab, _ = ndimage.label(bw)
    size = np.bincount(lab.ravel())
    size[0] = 0
    return m, bw, (size >= min_px)[lab]


def _min_px(um: float, min_area_mm2: float) -> int:
    return int(round(min_area_mm2 * 1e6 / um ** 2))


def stroke_width(reading: np.ndarray, threshold: float = 127, um: float = 9.0, min_area_mm2: float = 0.09, min_pixels: int = 500) -> float:
    """Median stroke width in um: twice the distance to the edge, read on the skeleton of the marked components of at least
    ``min_area_mm2``. NaN if they cover fewer than ``min_pixels`` pixels. Needs scikit-image."""
    from skimage.morphology import skeletonize
    _, _, big = _strokes(reading.astype(np.float32), threshold, _min_px(um, min_area_mm2))
    if big.sum() <= min_pixels:
        return float("nan")
    return float(2 * np.median(ndimage.distance_transform_edt(big)[skeletonize(big)]) * um)


def edge_spread(reading: np.ndarray, threshold: float = 127, um: float = 9.0, min_area_mm2: float = 0.09, min_pixels: int = 500) -> float:
    """Distance in um over which the reading climbs from background to stroke at stroke edges: (95th - 5th percentile) / median gradient on
    the edge of the large strokes. A sharp edge is short. NaN if the strokes cover fewer than ``min_pixels`` pixels."""
    x = reading.astype(np.float32)
    m, _, big = _strokes(x, threshold, _min_px(um, min_area_mm2))
    if big.sum() <= min_pixels:
        return float("nan")
    lo, hi = np.percentile(x[m], [5, 95])
    gy, gx = np.gradient(_g(x, 1.0))
    edge = big & ~ndimage.binary_erosion(big)
    return float((hi - lo) / np.median(np.hypot(gy, gx)[edge]) * um)


def stroke_stats(reading: np.ndarray, mask: np.ndarray, um: float, min_px: int = 1000, min_marked: int = 2000) -> tuple[float, float, float]:
    """(% of the mask marked > 0.5, % of the marked area in strokes of at least ``min_px`` px, median stroke width in um); NaN when fewer
    than ``min_marked`` pixels are marked (or lie in strokes)."""
    from skimage.morphology import skeletonize
    bw = (reading > 127) & mask
    part = 100 * bw.sum() / mask.sum()
    if bw.sum() < min_marked:
        return float(part), float("nan"), float("nan")
    lab, _ = ndimage.label(bw)
    size = np.bincount(lab.ravel())
    size[0] = 0
    big = (size >= min_px)[lab]
    if big.sum() < min_marked:
        return float(part), float(100 * big.sum() / bw.sum()), float("nan")
    dt = ndimage.distance_transform_edt(big)
    return float(part), float(100 * big.sum() / bw.sum()), float(2 * np.median(dt[skeletonize(big)]) * um)


def local_focus(X: dict, Y: dict, mask: np.ndarray, shifts: Sequence[int], um: float, sig_mm: float = 1.0, q: int = 4
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local reading depth. ``X``, ``Y``: {layer shift: reading} for the inked and witness directions, consecutive ``shifts``.
    At each point, the shift maximising the local mean (Gaussian of ``sig_mm``) of X - Y; the map is smoothed (weighted by that maximum) and
    X is interpolated at that depth. Returns (image, depth map in layers, weighted histogram of the raw argmax in %)."""
    H, W = mask.shape
    h, w = H // q, W // q
    sig = sig_mm * 1000 / um / q
    red = lambda x: x[:h * q, :w * q].reshape(h, q, w, q).mean((1, 3))
    mm = red(mask.astype(np.float32))
    den = np.maximum(_g(mm, sig), 1e-3)
    sc = np.stack([_g(red((X[s].astype(np.float32) - Y[s]) * mask), sig) / den for s in shifts])
    k = sc.argmax(0)
    top = np.clip(sc.max(0), 0, None) * (mm > 0.5)
    histo = np.bincount(k.ravel(), weights=top.ravel(), minlength=len(shifts))
    histo = 100 * histo / max(histo.sum(), 1e-9)
    kl = _g(k * top, sig) / np.maximum(_g(top, sig), 1e-6)
    kl = np.pad(np.kron(kl, np.ones((q, q), np.float32)), ((0, H - h * q), (0, W - w * q)), mode="edge")
    kl = _g(kl, q)
    lo = np.clip(np.floor(kl).astype(int), 0, len(shifts) - 2)
    f = np.clip(kl - lo, 0, 1)
    st = np.stack([X[s] for s in shifts])
    comp = np.take_along_axis(st, lo[None], 0)[0] * (1 - f) + np.take_along_axis(st, lo[None] + 1, 0)[0] * f
    return comp.astype(np.float32), kl + shifts[0], histo
