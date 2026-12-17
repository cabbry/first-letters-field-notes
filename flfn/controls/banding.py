"""Writing-line test: is the marking arranged in bands, whatever their direction?

Ratio between the contrast of the marking profile across the lines and along them (bins of `step` half-resolution pixels, i.e. 100
voxels; threshold 127 on 0..255), with the "across" direction swept from -40 to +40 degrees around the direction of scan z in the flat
image (step 5 degrees): writing lines should give a clear peak at one angle, islands a flat curve. The witness direction goes through the
same measurement: the maximum of a sweep is biased upwards, for it too. Optionally, the angle predicted by an umbilicus (direction, in the
image, of the height along the local winding axis).

Public data (measured 16 December 2026, ratio at 0 degrees, inked / witness):
  - w035, reader-v3: 2.41 / 1.06;
  - PHerc. 306B prize segment, Argus V3 / reader-v3: 1.29 / 1.41; PHerc. 343 prize segment: 1.32 / 1.53;
  - PHerc. 846B, 4 cm2 prize window, Argus V3 / reader-v3: 0.80 / 0.78 (1.76 / 1.47 at -10 degrees); witness 0.78 / 0.96;
  - one published PHerc. 0800 segment (false positive): 1.73 (3.09 at -40 degrees), witness 0.95; the other 0800 and 1203 segments:
    0.52 to 0.95, witness 0.34 to 0.79.
  It did NOT separate known ink from the public false positives: one false positive scores above the prize-winning writing of 306B and 343.
"""
from __future__ import annotations

import json
import os

import numpy as np
import tifffile
from scipy import ndimage

ANGLES = tuple(range(-40, 41, 5))


def contrast(m: np.ndarray, ok: np.ndarray, coord: np.ndarray, step: float = 50) -> float:
    """Coefficient of variation of the marked percentage in bins of `step` along `coord` (bins with fewer than half the median count
    dropped; NaN with fewer than 6 bins)."""
    k = np.floor((coord - coord[ok].min()) / step).astype(int)
    n = np.bincount(k[ok])
    s = np.bincount(k[ok], weights=m[ok].astype(float))
    g = n > 0.5 * np.median(n[n > 0])
    p = 100 * s[g] / n[g]
    return float(p.std() / max(p.mean(), 1e-9)) if len(p) >= 6 else float("nan")


def load_geometry(geometry: str, h: int, w: int, offset: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scan points (3, h', w') in (z, y, x) at each pixel of a half-resolution reading (h, w), and the mask of covered pixels.

    geometry: a folder with P.npy and present.npy (half-resolution grid; half-resolution pixel p on node p + offset, default from
    `flfn.mesh.pixel_to_node`), or a tifxyz folder
    (x/y/z.tif and meta.json with "scale" = nodes per full-resolution pixel), upsampled bilinearly."""
    if os.path.exists(os.path.join(geometry, "P.npy")):
        if offset is None:
            from flfn.mesh import pixel_to_node
            offset = int(pixel_to_node(0, 0)[0])
        P = np.load(os.path.join(geometry, "P.npy"))
        pr = np.load(os.path.join(geometry, "present.npy")).astype(bool)
        hh, ww = min(P.shape[1] - offset, h), min(P.shape[2] - offset, w)
        return P[:, offset:offset + hh, offset:offset + ww].astype(np.float64), pr[offset:offset + hh, offset:offset + ww]
    Z, Y, X = (tifffile.imread(os.path.join(geometry, c + ".tif")).astype(np.float64) for c in "zyx")
    with open(os.path.join(geometry, "meta.json"), encoding="utf-8") as fh:
        sc = json.load(fh)["scale"][0]
    ok = Z > 0
    f = 1.0 / sc / 2.0                       # half-resolution pixels per node
    Q = np.stack([ndimage.zoom(np.where(ok, c, 0), f, order=1)[:h, :w] for c in (Z, Y, X)])
    oo = ndimage.zoom(ok.astype(np.float32), f, order=1)[:h, :w] > 0.99
    return Q, oo


def gradient_direction(v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Unit direction (row, col) of the gradient of a plane fitted to v over ok."""
    ii, jj = np.mgrid[0:v.shape[0], 0:v.shape[1]].astype(np.float64)
    A = np.stack([ii[ok], jj[ok], np.ones(int(ok.sum()))], 1)
    co = np.linalg.lstsq(A, v[ok], rcond=None)[0]
    return co[:2] / np.linalg.norm(co[:2])


def angle_sweep(reading_half: np.ndarray, ok: np.ndarray, u: np.ndarray, thr: float = 127, angles=ANGLES, step: float = 50) -> tuple[float, np.ndarray]:
    """Contrast ratio across / along for each angle around direction u (row, col).

    -> (marked percentage inside ok, ratios (len(angles),))."""
    ii, jj = np.mgrid[0:ok.shape[0], 0:ok.shape[1]].astype(np.float64)
    m = np.asarray(reading_half) > thr
    r = []
    for th in np.radians(np.asarray(angles, float)):
        v = np.array([u[0] * np.cos(th) - u[1] * np.sin(th), u[0] * np.sin(th) + u[1] * np.cos(th)])
        ct = contrast(m, ok, ii * v[0] + jj * v[1], step)
        cl = contrast(m, ok, -ii * v[1] + jj * v[0], step)
        r.append(ct / cl if cl > 0 else np.nan)
    return float(100 * m[ok].mean()), np.array(r)


def umbilicus_angle(Q: np.ndarray, ok: np.ndarray, u: np.ndarray, umbilicus: str, window: float = 600, min_points: int = 6) -> tuple[float, float] | None:
    """Angle (degrees, relative to u) of the height along the local winding axis: line fitted to the umbilicus points within +-window
    of the mean z of the surface. umbilicus: json file with "control_points": [{"z", "y", "x"}, ...].
    -> (predicted angle, axis tilt in degrees) or None when the umbilicus does not cover the surface."""
    with open(umbilicus, encoding="utf-8") as fh:
        U = np.array([[p["z"], p["y"], p["x"]] for p in json.load(fh)["control_points"]], float)
    zm = Q[0][ok].mean()
    s = np.abs(U[:, 0] - zm) <= window
    if s.sum() < min_points:
        return None
    A = np.stack([U[s, 0], np.ones(int(s.sum()))], 1)
    cy = np.linalg.lstsq(A, U[s, 1], rcond=None)[0][0]
    cx = np.linalg.lstsq(A, U[s, 2], rcond=None)[0][0]
    axis = np.array([1, cy, cx]) / np.sqrt(1 + cy * cy + cx * cx)
    uh = gradient_direction(np.tensordot(axis, Q, 1), ok)
    return float(np.degrees(np.arctan2(u[0] * uh[1] - u[1] * uh[0], u @ uh))), float(np.degrees(np.arccos(axis[0])))


def _half(img: np.ndarray) -> np.ndarray:
    E = np.asarray(img)
    E = E[::2, ::2] if E.ndim == 2 else E[0, ::2, ::2]
    if E.dtype != np.uint8:
        E = (255 * (E.astype(np.float32) / max(float(E.max()), 1e-9))).astype(np.uint8)
    return E


def line_test(geometry: str, inked: np.ndarray, witness: np.ndarray | None = None, thr: float = 127, umbilicus: str | None = None,
              angles=ANGLES, step: float = 50, offset: int | None = None) -> dict:
    """Writing-line test on full-resolution readings (halved here) with the geometry of `load_geometry`.

    -> dict(area_px (half-resolution pixels), angles, predicted (umbilicus angle and tilt, or None), inked / witness: dict(marked_pct,
    ratio_0, max, angle_max, curve))."""
    E = _half(inked)
    Q, ok = load_geometry(geometry, *E.shape, offset=offset)
    h, w = ok.shape
    E = E[:h, :w]
    ok = ok & (E > 0)
    u = gradient_direction(Q[0], ok)
    angles = np.asarray(angles)
    out = dict(area_px=int(ok.sum()), angles=angles.tolist(), predicted=umbilicus_angle(Q, ok, u, umbilicus) if umbilicus else None)
    for name, img in (("inked", E), ("witness", None if witness is None else _half(witness)[:h, :w])):
        if img is None:
            continue
        pct, r = angle_sweep(img, ok, u, thr, angles, step)
        k = int(np.nanargmax(r))
        out[name] = dict(marked_pct=pct, ratio_0=float(r[len(r) // 2]), max=float(r[k]), angle_max=int(angles[k]), curve=r.tolist())
    return out
