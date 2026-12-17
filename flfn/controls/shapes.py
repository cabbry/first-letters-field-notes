"""Connected shapes of a reading, the strict size rule, the best 4 cm2 square, rows of aligned shapes and cross-surface matching.

Strict counting rule (what compares with the ten letters of the First Letters prize): a shape of the inked direction (reading > 190) is kept
when
  - its long side is between 1.5 and 4.5 mm and its area between 1 and 8 mm2 (letter size; larger masses marked in both directions
    used to count as letters),
  - less than 20 % of it is also marked (> 190) by the witness direction at the same place (`flfn.controls.witness`),
  - its scan control is green or orange (`flfn.controls.scan_contrast`: above -5 %).
Sizes are in real mm (um per pixel is an argument). Nothing is named: these are shapes, not letters.

Public data (measured 16 December 2026): calibrated on 4 cm2 of prize-winning writing of PHerc. 846B (16 strict shapes in the best 4 cm2
square), the size rule together with the witness separated known ink from the public false positives of PHerc. 0800 and 1203 (on one
1203 segment, masses of 10 to 53 mm2 marked in both directions were what the looser count took for letters). On 846B, 23 % of the real
ink area is "orange" at the scan control, which is why orange is kept.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from flfn.controls.scan_contrast import open_ct, ring_contrast, surface_scan


def size_rule(long_mm: float, mm2: float, min_long: float = 1.5, max_long: float = 4.5, min_mm2: float = 1.0, max_mm2: float = 8.0) -> bool:
    """Letter size: long side in [min_long, max_long] mm and area in [min_mm2, max_mm2] mm2."""
    return bool(min_long <= long_mm <= max_long and min_mm2 <= mm2 <= max_mm2)


def find_shapes(reading: np.ndarray, um: float, scan: np.ndarray | None = None, witness: np.ndarray | None = None, thr: float = 190,
                min_mm2: float = 0.25, margin: int = 70, ring: int = 60, exclude: int = 20, exclude_drop: float = 40, min_ring: int = 500,
                max_witness_pct: float = 20, min_scan_pct: float = -5, band_mm: float = 3.5,
                require_scan: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Shapes of `reading` (> thr, at least min_mm2) with their measurements.

    scan: surface scan (H, W) (`scan_contrast.surface_scan`), for the per-shape scan control; witness: the reverse-direction reading.
    require_scan: a shape without a scan measurement cannot be strict (default). With require_scan=False and no scan, the strict rule is
    size + witness only (what `flfn.triage` uses when no render is given).
    -> (labels, shapes). Each shape: label, number (reading order: bands of band_mm, then columns), box [r0, r1, c0, c1], mm2,
    long_mm, scan_pct (None if unmeasured), witness_pct (None without witness), letter (letter size, lower bounds only), strict."""
    A = np.asarray(reading)
    H, W = A.shape
    ok = A > 0
    if scan is not None:
        ok &= np.asarray(scan)[:H, :W] > 0
    lab, _ = ndimage.label((A > thr) & ok)
    excl = ndimage.binary_dilation(A > thr - exclude_drop, iterations=exclude)
    out = []
    for i, o in enumerate(ndimage.find_objects(lab), 1):
        if o is None or (o[0].stop - o[0].start) * (o[1].stop - o[1].start) * um ** 2 / 1e6 < min_mm2:
            continue
        a0, a1, b0, b1 = max(o[0].start - margin, 0), min(o[0].stop + margin, H), max(o[1].start - margin, 0), min(o[1].stop + margin, W)
        f = lab[a0:a1, b0:b1] == i
        area = float(f.sum() * um ** 2 / 1e6)
        if area < min_mm2:
            continue
        e = None if scan is None else ring_contrast(np.asarray(scan)[a0:a1, b0:b1], f, excl[a0:a1, b0:b1], ok[a0:a1, b0:b1], ring, min_ring)
        tm = None if witness is None else float(100 * (np.asarray(witness)[a0:a1, b0:b1][f] > thr).mean())
        gc = max(o[0].stop - o[0].start, o[1].stop - o[1].start) * um / 1000
        letter = bool(gc >= 1.5 and area >= 1.0)
        scan_ok = (e > min_scan_pct) if e is not None else not require_scan
        strict = bool(size_rule(gc, area) and tm is not None and tm < max_witness_pct and scan_ok)
        out.append(dict(label=i, box=[int(o[0].start), int(o[0].stop), int(o[1].start), int(o[1].stop)], mm2=round(area, 2), long_mm=round(float(gc), 1),
                        scan_pct=None if e is None else round(e, 1), witness_pct=None if tm is None else round(tm, 1), letter=letter, strict=strict))
    band = max(int(round(band_mm * 1000 / um)), 1)
    out.sort(key=lambda t: (t["box"][0] // band, t["box"][2]))
    for k, t in enumerate(out, 1):
        t["number"] = k
    return lab, out


def _centers(shapes: list[dict]) -> np.ndarray:
    return np.array([[(t["box"][0] + t["box"][1]) / 2, (t["box"][2] + t["box"][3]) / 2] for t in shapes], np.float64).reshape(-1, 2)


def best_square(shapes: list[dict], shape_hw: tuple[int, int], um: float, side_mm: float = 20.0, step_mm: float = 1.0) -> dict:
    """Square of side_mm (4 cm2 by default) slid by step_mm holding the most shape centres. -> dict(count, row, col, side_px, numbers)."""
    H, W = shape_hw
    side = side_mm * 1000.0 / um
    best = (0, 0, 0, [])
    if shapes:
        c = _centers(shapes)
        step = step_mm * 1000.0 / um
        for a in np.arange(min(0.0, H - side), max(H - side, 0.0) + 1, step):
            for b in np.arange(min(0.0, W - side), max(W - side, 0.0) + 1, step):
                m = (c[:, 0] >= a) & (c[:, 0] < a + side) & (c[:, 1] >= b) & (c[:, 1] < b + side)
                if m.sum() > best[0]:
                    best = (int(m.sum()), int(a), int(b), [shapes[k]["number"] for k in np.flatnonzero(m)])
    return dict(count=best[0], row=best[1], col=best[2], side_px=int(side), numbers=best[3])


def strict_count(reading: np.ndarray, witness: np.ndarray, ct, um: float, thr: float = 190, scan: np.ndarray | None = None, **kw) -> dict:
    """Strict count of one reading: shapes, letter-size shapes, healthy ones (scan > -2 %), strict ones, and the best 4 cm2 square of the
    healthy and of the strict shapes. ct: render (layers, H, W) array or ct.zarr path (ignored when `scan` is given).
    Extra keywords go to `find_shapes`. -> dict(labels, shapes, n_shapes, letter_size, healthy, strict, best_square, best_square_strict)."""
    if scan is None:
        scan = surface_scan(open_ct(ct))
    H, W = min(reading.shape[0], scan.shape[0]), min(reading.shape[1], scan.shape[1])
    lab, F = find_shapes(reading[:H, :W], um, scan=scan[:H, :W], witness=witness[:H, :W], thr=thr, **kw)
    L = [t for t in F if t["letter"]]
    healthy = [t for t in L if t["scan_pct"] is not None and t["scan_pct"] > -2]
    strict = [t for t in F if t["strict"]]
    return dict(labels=lab, shapes=F, n_shapes=len(F), letter_size=len(L), healthy=len(healthy), strict=len(strict),
                best_square=best_square(healthy, (H, W), um), best_square_strict=best_square(strict, (H, W), um))


def predicted_line_angle(z: np.ndarray, ok: np.ndarray | None = None) -> float | None:
    """Predicted writing-line direction in the unflipped image (degrees; columns to the right, rows down): where the scan z does not vary,
    from a plane fit of z over the grid (tifxyz z.tif or P[0]). An approximation when no umbilicus is used. None if too few points."""
    z = np.asarray(z, np.float64)
    ok = (z > 0) if ok is None else np.asarray(ok, bool)
    if ok.sum() < 20:
        return None
    ii, jj = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    co = np.linalg.lstsq(np.stack([ii[ok], jj[ok], np.ones(int(ok.sum()))], 1).astype(np.float64), z[ok], rcond=None)[0][:2]
    uh = co / np.linalg.norm(co)
    return float((np.degrees(np.arctan2(-uh[1], uh[0])) + 90) % 180 - 90)


def rows(shapes: list[dict], angle_deg: float | None, um: float, tol_deg: float = 10.0, step_deg: float = 0.5, band_mm: float = 0.5,
         gap_mm: float = 6.0, min_count: int = 3, min_mm2: float = 0.8, min_scan_pct: float = -2, max_rows: int = 6) -> list[dict]:
    """Rows of aligned shapes, like a writing line, without naming anything.

    Shapes with a healthy scan (> min_scan_pct) of at least min_mm2; every line within tol_deg of `angle_deg` is tried; groups of at least
    min_count shapes whose centres lie within band_mm of the line and whose neighbours are at most gap_mm apart are kept, best first,
    a row found is not counted again. -> list of dict(numbers, length_mm, offset_deg, band_mm)."""
    F = [t for t in shapes if t.get("scan_pct") is not None and t["scan_pct"] > min_scan_pct and t["mm2"] >= min_mm2]
    if len(F) < min_count or angle_deg is None:
        return []
    c = _centers(F) * um / 1000
    found, taken = [], set()
    for _ in range(max_rows):
        best = None
        for da in np.arange(-tol_deg, tol_deg + 0.01, step_deg):
            th = np.radians(angle_deg + da)
            u = np.array([np.sin(th), np.cos(th)])
            v = np.array([np.cos(th), -np.sin(th)])
            s, d = c @ u, c @ v                       # s: along the line; d: across
            for i in range(len(F)):
                if i in taken:
                    continue
                g = sorted((k for k in range(len(F)) if k not in taken and abs(d[k] - d[i]) < band_mm), key=lambda k: s[k])
                grp, cur = [], [g[0]]
                for k in g[1:]:
                    if s[k] - s[cur[-1]] <= gap_mm:
                        cur.append(k)
                    else:
                        grp.append(cur)
                        cur = [k]
                grp.append(cur)
                gi = max((x for x in grp if i in x), key=len)
                if len(gi) >= min_count and (best is None or (len(gi), -np.ptp(d[gi])) > (len(best[0]), -best[2])):
                    best = (gi, float(da), float(np.ptp(d[gi])), float(np.ptp(s[gi])))
        if best is None:
            break
        gi, da, ep, lg = best
        taken.update(gi)
        found.append(dict(numbers=[F[k]["number"] for k in gi], length_mm=round(lg, 1), offset_deg=da, band_mm=round(ep, 2)))
    return found


def match_reference(labels: np.ndarray, shapes: list[dict], P: np.ndarray, P_ref: np.ndarray, present_ref: np.ndarray, ref_shapes: list[dict],
                    same_sheet: float = 6.0, neighbour: float = 40.0, pad: int = 10, min_vote: float = 0.3,
                    max_points: int = 300) -> dict:
    """Match each shape to the shapes of an already reviewed reference surface, in the scan, so that the same ink is not counted twice.

    P, P_ref: half-resolution point grids (3, h, w) of this surface and of the reference (pixel <-> node by `flfn.mesh.pixel_to_node`).
    ref_shapes: reference shapes with "box" (unflipped reading pixels) and "number".
    -> {label: dict(distance (median, voxels), ref_number or None, verdict)} with verdict "same" (same sheet, inside a numbered reference
    box), "same sheet, nothing read there" (< same_sheet voxels), "neighbouring sheet" (< neighbour voxels) or "new"."""
    from scipy.spatial import cKDTree
    from flfn.mesh import node_to_pixel, pixel_to_node
    ir = np.argwhere(present_ref)
    tree = cKDTree(P_ref[:, present_ref].T)
    out = {}
    for t in shapes:
        yy, xx = np.nonzero(labels == t["label"])
        s = np.linspace(0, len(yy) - 1, min(len(yy), max_points)).astype(int)
        a_, b_ = (np.floor(v).astype(int) for v in pixel_to_node(yy[s], xx[s], half=False))
        a_, b_ = np.clip(a_, 0, P.shape[1] - 1), np.clip(b_, 0, P.shape[2] - 1)
        d, k = tree.query(P[:, a_, b_].T)
        py, px = node_to_pixel(ir[k, 0], ir[k, 1], half=False)
        dm = float(np.median(d))
        votes = {}
        for f in ref_shapes:
            y0, y1, x0, x1 = f["box"]
            v = ((py >= y0 - pad) & (py <= y1 + pad) & (px >= x0 - pad) & (px <= x1 + pad) & (d < same_sheet)).mean()
            if v > min_vote:
                votes[f["number"]] = v
        ref = max(votes, key=votes.get) if votes else None
        verdict = "same" if ref else ("same sheet, nothing read there" if dm < same_sheet else ("neighbouring sheet" if dm < neighbour else "new"))
        out[t["label"]] = dict(distance=dm, ref_number=ref, verdict=verdict)
    return out
