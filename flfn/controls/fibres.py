"""Does the reading follow the papyrus texture (fibres, folds) rather than ink?

In the most marked 2 cm square: the scan texture on the surface (mean of the 5 middle layers of the render, local contrast) next to the
reading in the inked direction. Measures: period of the horizontal bands (autocorrelation of the vertical profile), anisotropy (energy of
vertical variations over horizontal ones), and the reading / texture correlation after band-pass filtering, for both directions.

Public data (16 December 2026): not validated on known ink; there is no reference value for what a reading of real ink gives here,
so its output is descriptive only.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from flfn import viz
from flfn.controls.scan_contrast import open_ct

g = ndimage.gaussian_filter


def band_pass(a: np.ndarray, lo: float = 4, hi: float = 40) -> np.ndarray:
    """Difference of Gaussians: structures from ~40 um to 0.4 mm half-width at about 9.4 um per pixel."""
    return g(a, lo) - g(a, hi)


def stripe_period(a: np.ndarray, ok: np.ndarray, um: float, detrend: float = 150, min_lag: int = 40, max_lag: int = 700,
                  min_ac: float = 0.1) -> tuple[float, float]:
    """Dominant period (mm) of horizontal bands: first maximum of the autocorrelation of the vertical profile (mean along rows).
    -> (period mm or NaN, autocorrelation at that lag)."""
    p = np.where(ok, a, 0).sum(1) / np.maximum(ok.sum(1), 1)
    p = p - g(p, detrend)
    ac = np.correlate(p, p, "full")[len(p) - 1:]
    ac /= ac[0]
    k = [q for q in range(min_lag, min(max_lag, len(ac) - 1)) if ac[q] > ac[q - 1] and ac[q] >= ac[q + 1] and ac[q] > min_ac]
    return (k[0] * um / 1000, float(ac[k[0]])) if k else (float("nan"), 0.0)


def anisotropy(a: np.ndarray, ok: np.ndarray, sigma: float = 4) -> float:
    """Mean |d/drow| over mean |d/dcol| of the smoothed image inside ok."""
    gy, gx = np.gradient(g(a, sigma))
    return float(np.abs(gy[ok]).mean() / np.abs(gx[ok]).mean())


def fibre_test(inked: np.ndarray, witness: np.ndarray, ct, um: float, side_mm: float = 20.0, texture_half: int = 2, erosion: int = 40,
               path: str | None = None, mirror: bool = True) -> dict:
    """Reading versus papyrus texture on the most marked square of side_mm.

    inked, witness: full-resolution readings of the two directions; ct: render (layers, H, W) or ct.zarr path.
    -> dict(window (row, col, h, w), per image (inked / witness / texture): period_mm, autocorr, anisotropy; corr_inked, corr_witness
    (band-passed correlation with the texture); texture_marked, texture_unmarked, texture_std). With `path`, a two-panel board
    (texture, reading; mirrored left-right when `mirror`)."""
    V = open_ct(ct)
    M = V.shape[0] // 2
    E = np.asarray(inked).astype(np.float32)
    T = np.asarray(witness).astype(np.float32)
    m = np.asarray(V[M]) > 0
    tex = np.mean([np.asarray(V[k]).astype(np.float32) for k in range(M - texture_half, M + texture_half + 1)], 0)
    i, j, h, w = viz.densest_window(E, m, side=int(round(side_mm * 1000 / um)))
    sl = (slice(i, i + h), slice(j, j + w))
    e, t, x, mm = E[sl], T[sl], tex[sl], m[sl]
    eb, tb, xb = band_pass(e), band_pass(t), band_pass(x)
    ok = ndimage.binary_erosion(mm, iterations=erosion)
    res = dict(window=(i, j, h, w))
    for name, a in (("inked", e), ("witness", t), ("texture", x)):
        pm, pa = stripe_period(a, ok, um)
        res[name] = dict(period_mm=pm, autocorr=pa, anisotropy=anisotropy(a, ok))
    res["corr_inked"] = float(np.corrcoef(eb[ok], xb[ok])[0, 1])
    res["corr_witness"] = float(np.corrcoef(tb[ok], xb[ok])[0, 1])
    mk = ok & (e > 127)
    res["texture_marked"] = float(x[mk].mean()) if mk.any() else float("nan")
    res["texture_unmarked"] = float(x[ok & (e <= 127)].mean())
    res["texture_std"] = float(x[ok].std())
    if path:
        lo, hi = np.percentile(np.concatenate([E[m], T[m]]), [35, 99.8])
        ve = (np.clip((e - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype(np.uint8)
        xl = x - g(x, 60)
        a_, b_ = np.percentile(xl[ok], [1, 99])
        vx = (np.clip((xl - a_) / (b_ - a_), 0, 1) * 255 * mm).astype(np.uint8)
        red = lambda v: np.asarray(Image.fromarray(v[:, ::-1] if mirror else v).resize((w // 2, h // 2), Image.LANCZOS))
        viz.board([red(vx), red(ve)], ["scan texture on the surface (layers %d to %d)" % (M - texture_half, M + texture_half), "reading, inked direction"],
                  columns=2, path=path)
    return res
