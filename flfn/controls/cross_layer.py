"""Cross-layer test: is a shape read on one sheet read again at the same place by surfaces passing above or below it, and at what height?

Ink sits on one sheet: it can be read again by a surface whose reading window (31 layers, +-15 voxels) still touches that sheet, not
beyond. A shape that comes back at the same place 60 or 100 voxels away (sheets more than 30 voxels apart) is not ink lying on a sheet.
For each reference shape and each surface covering it (at least 60 % of its points project into the surface): the signed height along
the reference normal, the share of the shape's points falling on marked pixels (> 190) in the surface's inked direction, and the rank of
that share among 200 random shifts of the shape within the same reading (p: share of shifts doing at least as well).

Public data (16 December 2026): not validated on known ink; how real ink behaves under this test has not been measured, so its output is
descriptive only.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

HEIGHT_BINS = ((0, 8), (8, 16), (16, 30), (30, 60), (60, 120), (120, 260))


def surface_normal(Q: np.ndarray, m: np.ndarray, ca: int, cb: int, w: int = 10, min_points: int = 20) -> np.ndarray | None:
    """Unit normal (row x column direction) of a plane fitted to the grid Q (3, h, w) around node (ca, cb), +-w nodes; None if too few."""
    a0, a1, b0, b1 = max(ca - w, 0), min(ca + w + 1, Q.shape[1]), max(cb - w, 0), min(cb + w + 1, Q.shape[2])
    aa, bb = np.mgrid[a0:a1, b0:b1]
    ok = m[a0:a1, b0:b1]
    if ok.sum() < min_points:
        return None
    X = np.stack([aa[ok], bb[ok], np.ones(int(ok.sum()))], 1).astype(np.float64)
    co = np.linalg.lstsq(X, Q[:, a0:a1, b0:b1][:, ok].T.astype(np.float64), rcond=None)[0]
    n = np.cross(co[0], co[1])
    return n / np.linalg.norm(n)


def _to_nodes(yy, xx, surface_grid: bool):
    """Full-resolution reading pixels -> integer grid nodes: mesh convention for surfaces/<name>/P.npy, plain halving for tile grids."""
    if surface_grid:
        from flfn.mesh import pixel_to_node
        a, b = pixel_to_node(yy, xx, half=False)
        return np.floor(a).astype(int), np.floor(b).astype(int)
    return np.asarray(yy) // 2, np.asarray(xx) // 2


def _to_pixels(a, b, surface_grid: bool):
    if surface_grid:
        from flfn.mesh import node_to_pixel
        y, x = node_to_pixel(a, b, half=False)
        return np.asarray(y).astype(int), np.asarray(x).astype(int)
    return np.asarray(a) * 2, np.asarray(b) * 2


def _shape_points(yy, xx, P, present, surface_grid, max_points, min_points):
    s = np.linspace(0, len(yy) - 1, min(len(yy), max_points)).astype(int)
    pa, pb = _to_nodes(yy[s], xx[s], surface_grid)
    pa, pb = np.clip(pa, 0, P.shape[1] - 1), np.clip(pb, 0, P.shape[2] - 1)
    ok = present[pa, pb]
    ca, cb = _to_nodes(np.array([yy.mean()]), np.array([xx.mean()]), surface_grid)
    n = surface_normal(P, present, int(np.clip(ca[0], 0, P.shape[1] - 1)), int(np.clip(cb[0], 0, P.shape[2] - 1)))
    if ok.sum() < min_points or n is None:
        return None
    return P[:, pa[ok], pb[ok]].T.astype(np.float64), n


def reference_shapes(reading: np.ndarray, shapes: list[dict], P: np.ndarray, present: np.ndarray, source: str, thr: float = 190,
                     surface_grid: bool = True, max_points: int = 400, min_points: int = 30) -> list[dict]:
    """Numbered shapes of a reviewed reading as scan points: in each shape box ("box", unflipped pixels, and "number"), the largest
    component above thr. -> list of dict(name "<source>:<number>", source, pts (N, 3) zyx, normal, mm2, scan_pct)."""
    out = []
    for f in shapes:
        y0, y1, x0, x1 = f["box"]
        lab, nb = ndimage.label(np.asarray(reading)[y0:y1 + 1, x0:x1 + 1] > thr)
        if nb == 0:
            continue
        g = lab == (1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, nb + 1)))))
        yy, xx = np.nonzero(g)
        r = _shape_points(yy + y0, xx + x0, P, present, surface_grid, max_points, min_points)
        if r is None:
            continue
        sp = f.get("scan_pct")
        out.append(dict(name="%s:%d" % (source, f["number"]), source=source, pts=r[0], normal=r[1], mm2=float(f.get("mm2", 0.0)),
                        scan_pct=float("nan") if sp is None else float(sp)))
    return out


def tile_shapes(reading: np.ndarray, P: np.ndarray, present: np.ndarray, um: float, source: str, thr: float = 190, min_mm2: float = 0.25,
                surface_grid: bool = False, max_points: int = 400, min_points: int = 30) -> list[dict]:
    """Shapes of a reading (> thr, at least min_mm2) as scan points, numbered by decreasing area ("<source>.<k>")."""
    lab, nb = ndimage.label(np.asarray(reading) > thr)
    areas = np.asarray(ndimage.sum(np.ones_like(lab), lab, range(1, nb + 1))) if nb else np.zeros(0)
    out, k = [], 0
    for i in [1 + int(v) for v in np.argsort(-areas)]:
        area = areas[i - 1] * um ** 2 / 1e6
        if area < min_mm2:
            break
        yy, xx = np.nonzero(lab == i)
        r = _shape_points(yy, xx, P, present, surface_grid, max_points, min_points)
        if r is None:
            continue
        k += 1
        out.append(dict(name="%s.%d" % (source, k), source=source, pts=r[0], normal=r[1], mm2=float(area), scan_pct=float("nan"),
                        size_mm=((yy.max() - yy.min() + 1) * um / 1000, (xx.max() - xx.min() + 1) * um / 1000), center=(float(yy.mean()), float(xx.mean()))))
    return out


def reread(ref: dict, tree, nodes: np.ndarray, idx: np.ndarray, inked: np.ndarray, witness: np.ndarray, rng: np.random.Generator,
           surface_grid: bool = False, thr: float = 190, n_shifts: int = 200, lateral: float = 10, lateral_slope: float = 0.15,
           max_dist: float = 250, min_inside: float = 0.6, min_cover: float = 0.8, min_null: int = 50) -> dict | None:
    """Is the reference shape read again on this surface? tree: cKDTree of the surface points `nodes` (N, 3); idx: their grid indices.

    -> dict(height (median signed height along the reference normal, voxels), read190, read127, witness190 (% of the shape's points),
    base (% of the whole reading > thr), p) or None when the surface does not cover the shape."""
    dq, kk = tree.query(ref["pts"])
    w = nodes[kk] - ref["pts"]
    hn = w @ ref["normal"]
    lat = np.linalg.norm(w - hn[:, None] * ref["normal"][None], axis=1)
    ins = (lat < lateral + lateral_slope * np.abs(hn)) & (dq < max_dist)
    if ins.mean() < min_inside:
        return None
    i, j = _to_pixels(idx[kk[ins], 0], idx[kk[ins], 1], surface_grid)
    H, W = inked.shape
    i, j = np.clip(i, 0, H - 1), np.clip(j, 0, W - 1)
    M = inked > thr
    lu = inked > 0
    obs = M[i, j].mean()
    di, dj = rng.integers(0, H, n_shifts), rng.integers(0, W, n_shifts)
    ii, jj = (i[None] + di[:, None]) % H, (j[None] + dj[:, None]) % W
    good = lu[ii, jj].mean(1) > min_cover
    null = M[ii, jj].mean(1)[good]
    p = (1 + (null >= obs).sum()) / (1 + len(null)) if len(null) >= min_null else float("nan")
    return dict(height=float(np.median(hn[ins])), read190=float(100 * obs), read127=float(100 * (inked[i, j] > 127).mean()),
                witness190=float(100 * (witness[i, j] > thr).mean()), base=float(100 * M[lu].mean()) if lu.any() else 0.0, p=float(p))


def cross_layer_test(refs: list[dict], surfaces: list[dict], margin: float = 250, min_present: int = 500, seed: int = 0, **kw) -> dict:
    """Compare every reference shape with every surface whose bounding box (+-margin voxels) holds its centre.

    surfaces: dicts with name, P (3, h, w), present, inked, witness (full-resolution readings) and optionally surface_grid (bool, default
    False: tile grid). A reference is not compared with its own source. Extra keywords go to `reread`.
    -> {reference name: list of dict(surface, ...reread fields) sorted by height}."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    C = [r["pts"].mean(0) for r in refs]
    res = {r["name"]: [] for r in refs}
    for s in surfaces:
        m = np.asarray(s["present"], bool)
        if m.sum() < min_present:
            continue
        v = s["P"][:, m].astype(np.float64)
        lo, hi = v.min(1) - margin, v.max(1) + margin
        cand = [k for k in range(len(refs)) if (C[k] >= lo).all() and (C[k] <= hi).all() and refs[k]["source"] != s["name"]]
        if not cand:
            continue
        tree = cKDTree(v.T)
        idx = np.argwhere(m)
        for k in cand:
            r = reread(refs[k], tree, v.T, idx, s["inked"], s["witness"], rng, surface_grid=s.get("surface_grid", False), **kw)
            if r is not None:
                res[refs[k]["name"]].append(dict(surface=s["name"], **r))
    for k in res:
        res[k].sort(key=lambda t: t["height"])
    return res


def height_summary(results: dict, refs: list[dict] | None = None, min_mm2: float = 0.0, bins=HEIGHT_BINS, alpha: float = 0.05) -> list[dict]:
    """Per bin of absolute height: number of shape-surface pairs, how many beat chance (p <= alpha; 5 % expected by chance), how many are
    read again on at least 30 % and 50 % of their points."""
    area = {r["name"]: r["mm2"] for r in refs} if refs else {}
    L = [(abs(t["height"]), t["read190"], t["p"]) for name, rs in results.items() if area.get(name, np.inf) >= min_mm2 for t in rs if not np.isnan(t["p"])]
    out = []
    for h0, h1 in bins:
        S = [(a, p) for h, a, p in L if h0 <= h < h1]
        if S:
            out.append(dict(h0=h0, h1=h1, pairs=len(S), significant=sum(p <= alpha for _, p in S), significant_pct=float(100 * np.mean([p <= alpha for _, p in S])),
                            read30=sum(a >= 30 for a, _ in S), read30_pct=float(100 * np.mean([a >= 30 for a, _ in S])), read50=sum(a >= 50 for a, _ in S)))
    return out
