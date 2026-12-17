"""Local frames and trilinear sampling of a (remote) volume.

A "level" is anything with ``.shape``, ``.chunks``, ``.dtype`` and ``.read(z0, z1, y0, y1, x0, x1)`` (``remote.Level`` or an in-memory stand-in).
All points and vectors are (z, y, x) in voxels.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

from . import config


def _reject(reasons: dict | None, why: str):
    if reasons is not None:
        reasons[why] = reasons.get(why, 0) + 1
    return None


def fit_tile(level, center, tile: int = 256, half_cube: int = 152, min_cover: float = 0.70, right_handed: bool = False,
             reasons: dict | None = None) -> dict | None:
    """Local frame and height map of the predicted sheet around `center` (z, y, x), read in a cube of side 2 * half_cube of the surface
    prediction (values > 127 = sheet). Returns None if the sheet is not clean there (the reason is counted in `reasons`).

    Frame: `normal` points towards the volume's vertical axis, e1 = the z axis projected on the sheet, e2 = cross(normal, e1).
    MIRROR CAVEAT: the cross product is taken on (z, y, x) vectors, a left-handed order, so with the default ``right_handed=False`` the
    frame (e1, e2, normal) is left-handed and images sampled as (e1 rows, e2 columns) seen from the normal side are left-right mirrored.
    This is the historical behaviour, kept so that results reproduce; ``right_handed=True`` flips e2 (unmirrored images).

    Returned dict: normal, e1, e2, height (tile, tile) offset along the normal, cover, gu, gv (grid), flat, center (moved onto the sheet).
    """
    T, H = tile, tile // 2
    lo = [max(0, int(c) - half_cube) for c in center]
    hi = [min(s, int(c) + half_cube) for c, s in zip(center, level.shape)]
    if min(h - l for l, h in zip(lo, hi)) < 2 * half_cube:
        return _reject(reasons, "edge")
    cube = level.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]) > 127
    lab, n = ndimage.label(cube)
    if n == 0:
        return _reject(reasons, "empty")
    pts_all = np.argwhere(cube)
    d2 = ((pts_all - half_cube) ** 2).sum(1)
    if d2.min() > 144:
        return _reject(reasons, "far")
    shift = (pts_all[np.argmin(d2)] - half_cube).astype(np.float32)   # centre moved onto the nearest sheet
    comp = lab[tuple(pts_all[np.argmin(d2)])]
    pts = np.argwhere(lab == comp).astype(np.float32) - half_cube
    # robust normal: local plane around the centre, widened keeping only points close to the plane (drops touching neighbour sheets)
    rel = pts - shift
    r2 = (rel ** 2).sum(1)
    near = rel[r2 < 20 ** 2]
    if len(near) < 100:
        return _reject(reasons, "few")
    for radius in (20, 35, 60, 60):
        m = near.mean(0)
        w, v = np.linalg.eigh(np.cov((near - m).T))
        normal = v[:, 0]
        near = rel[(r2 < radius ** 2) & (np.abs((rel - m) @ normal) < 5)]
        if len(near) < 100:
            return _reject(reasons, "few")
    w, v = np.linalg.eigh(np.cov((near - near.mean(0)).T))
    normal = v[:, 0]
    if len(near) < 500:
        return _reject(reasons, "few")
    if w[0] / w[1] > 0.08 or w[1] / w[2] < 0.3:   # not a sheet
        return _reject(reasons, "not_flat")
    center = tuple(float(c) + float(d) for c, d in zip(center, shift))
    pts = rel
    to_axis = np.array([0.0, level.shape[1] / 2 - center[1], level.shape[2] / 2 - center[2]])
    if normal @ to_axis < 0:
        normal = -normal
    if abs(normal[0]) > 0.8:        # nearly horizontal sheet: frame ill-defined
        return _reject(reasons, "horizontal")
    e1 = np.array([1.0, 0, 0]) - normal[0] * normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, normal) if right_handed else np.cross(normal, e1)
    u, vv, ww = pts @ e1, pts @ e2, pts @ normal
    # robust quadratic surface, then smoothed residual
    keep = (np.abs(u) < H + 8) & (np.abs(vv) < H + 8) & (np.abs(ww) < 40)
    A = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 1)
    coef = np.zeros(6)
    for tol in (40, 12, 6):
        sel = keep & (np.abs(ww - A(u, vv) @ coef) < tol)
        if sel.sum() < 2000:
            return _reject(reasons, "fit")
        coef = np.linalg.lstsq(A(u[sel], vv[sel]), ww[sel], rcond=None)[0]
    res = ww - A(u, vv) @ coef
    sel = keep & (np.abs(res) < 5)
    iu = np.clip(np.round(u[sel] + H + 8).astype(int), 0, T + 15)
    iv = np.clip(np.round(vv[sel] + H + 8).astype(int), 0, T + 15)
    num = np.zeros((T + 16, T + 16), np.float32)
    den = np.zeros_like(num)
    np.add.at(num, (iu, iv), res[sel])
    np.add.at(den, (iu, iv), 1)
    cover = float((den[8:-8, 8:-8] > 0).mean())
    if cover < min_cover:
        return _reject(reasons, "cover")
    sm = ndimage.gaussian_filter(num, 6) / np.maximum(ndimage.gaussian_filter(den, 6), 1e-3)
    gu, gv = np.meshgrid(np.arange(T) - H + 0.5, np.arange(T) - H + 0.5, indexing="ij")
    height = (A(gu.ravel(), gv.ravel()) @ coef).reshape(T, T) + sm[8:-8, 8:-8]
    if np.abs(height).max() > 60:
        return _reject(reasons, "height")
    return {"normal": normal, "e1": e1, "e2": e2, "height": height.astype(np.float32), "cover": cover,
            "gu": gu, "gv": gv, "flat": float(w[0] / w[1]), "center": center}


def fit_frame(level, center, right_handed: bool = False, **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """(center on the sheet, e1, e2, normal) as float32 from `fit_tile`, or None. See `fit_tile` for the mirror caveat."""
    f = fit_tile(level, center, right_handed=right_handed, **kw)
    if f is None:
        return None
    return (np.array(f["center"], np.float32), f["e1"].astype(np.float32), f["e2"].astype(np.float32), f["normal"].astype(np.float32))


def read_frame(level, c0, e_u, e_v, n, us, vs, ws, off: np.ndarray | None = None) -> np.ndarray:
    """Trilinear resampling at c0 + u e_u + v e_v + (w + off[u, v]) n -> float32 array (U, V, W). Reads the bounding box of the frame.
    `off` (U, V) shifts the height point by point (curved frame following the sheet)."""
    omin, omax = (0.0, 0.0) if off is None else (float(off.min()), float(off.max()))
    corners = np.array([c0 + a * e_u + b * e_v + c * n for a in (us[0], us[-1]) for b in (vs[0], vs[-1]) for c in (ws[0] + omin, ws[-1] + omax)])
    lo = np.maximum(np.floor(corners.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(corners.max(0)).astype(int) + 3, level.shape)
    cube = level.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    out = np.zeros((len(us), len(vs), len(ws)), np.float32)
    for a in range(0, len(us), 32):                      # by slabs, to bound memory
        uu, vv, ww = np.meshgrid(us[a:a + 32], vs, ws, indexing="ij")
        if off is not None:
            ww = ww + off[a:a + 32, :, None]
        co = (c0[:, None, None, None] + e_u[:, None, None, None] * uu + e_v[:, None, None, None] * vv + n[:, None, None, None] * ww) - lo[:, None, None, None]
        out[a:a + 32] = ndimage.map_coordinates(cube, co, order=1, output=np.float32, mode="constant")
    return out


def chunks_crossed(level, points: np.ndarray, mask: np.ndarray | None = None) -> set[tuple[int, int, int]]:
    """Chunk indices touched by trilinear interpolation at `points` (3, ...) (the 8 neighbours of each point), inside the array.
    `mask` (points.shape[1:]) restricts to some points."""
    pts = points[:, mask] if mask is not None else points
    f = np.floor(pts.reshape(3, -1)).astype(np.int64)
    ch = np.array(level.chunks, np.int64)[:, None]
    nch = (np.array(level.shape, np.int64) - 1) // ch[:, 0] + 1
    k0, k1 = f // ch, (f + 1) // ch
    s = set()
    for cz in (k0[0], k1[0]):
        for cy in (k0[1], k1[1]):
            for cx in (k0[2], k1[2]):
                ok = (cz >= 0) & (cy >= 0) & (cx >= 0) & (cz < nch[0]) & (cy < nch[1]) & (cx < nch[2])
                u = np.unique(np.stack([cz[ok], cy[ok], cx[ok]], 1), axis=0)
                s.update(tuple(int(v) for v in row) for row in u)
    return s


def read_points(level, points: np.ndarray, count_only: bool = False, mask: np.ndarray | None = None,
                threads: int = 16) -> tuple[np.ndarray | None, int]:
    """Trilinear values at `points` (3, ...) reading only the chunks the points cross, not their bounding box (an oblique thin slab
    crosses 5-10 times fewer chunks). -> (float32 values of shape points.shape[1:], or None if count_only; number of chunks).
    Values equal those of a bounding-box read: chunks not read are never sampled. With `mask`, values off the mask are undefined."""
    ids = sorted(chunks_crossed(level, points, mask))
    if count_only:
        return None, len(ids)
    if not ids:
        return np.zeros(points.shape[1:], np.float32), 0
    fl = (points[:, mask] if mask is not None else points).reshape(3, -1)
    ch, sh = np.array(level.chunks), np.array(level.shape)
    lo = np.maximum(np.floor(fl.min(1)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(fl.max(1)).astype(int) + 3, sh)
    cube = np.zeros(hi - lo, level.dtype)

    def one(idx):
        a0 = np.maximum(np.array(idx) * ch, lo)
        a1 = np.minimum((np.array(idx) + 1) * ch, hi)
        if (a1 <= a0).any():
            return
        cube[a0[0] - lo[0]:a1[0] - lo[0], a0[1] - lo[1]:a1[1] - lo[1], a0[2] - lo[2]:a1[2] - lo[2]] = \
            level.read(int(a0[0]), int(a1[0]), int(a0[1]), int(a1[1]), int(a0[2]), int(a1[2]))

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, ids))
    vals = ndimage.map_coordinates(cube, points - lo.reshape((3,) + (1,) * (points.ndim - 1)).astype(points.dtype), order=1,
                                   output=np.float32, mode="constant")
    return vals, len(ids)


def layer_points(P: np.ndarray, normals: np.ndarray, layers: int = config.LAYERS) -> np.ndarray:
    """(3, layers, H, W) points P + k n, k = -layers//2 .. layers//2."""
    kk = np.arange(layers) - layers // 2
    return P[:, None] + normals[:, None] * kk[None, :, None, None]


def sample_tile(level, P: np.ndarray, normals: np.ndarray, present: np.ndarray, layers: int = config.LAYERS,
                exact: bool = False) -> np.ndarray | None:
    """uint8 (layers, H, W) along the normals of a traced patch, zero off the sheet. Box mode: None if the box leaves the volume.
    Exact mode: reads only the crossed chunks of the present points; None if there are none."""
    coords = layer_points(P, normals, layers)
    if exact:
        if not present.any():
            return None
        vals, n = read_points(level, coords, mask=None if present.all() else np.broadcast_to(present, coords.shape[1:]))
        if n == 0:
            return None
        tile = np.clip(vals, 0, 255).astype(np.uint8)
    else:
        lo = np.floor(coords.reshape(3, -1).min(1)).astype(int) - 1
        hi = np.ceil(coords.reshape(3, -1).max(1)).astype(int) + 2
        if (lo < 0).any() or (hi > np.array(level.shape)).any():
            return None
        cube = level.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        tile = np.clip(ndimage.map_coordinates(cube, coords - lo[:, None, None, None], order=1, output=np.float32), 0, 255).astype(np.uint8)
    tile[:, ~present] = 0
    return tile


def sample_layers(level, P: np.ndarray, normals: np.ndarray, layers: int = config.LAYERS, block: int = 768,
                  present: np.ndarray | None = None, exact: bool = False) -> np.ndarray:
    """uint8 (layers, H, W) for full-resolution points P and unit normals (3, H, W), sampled by blocks of `block` pixels (each block reads
    only its own box, or only its crossed chunks if exact). Blocks leaving the volume stay zero."""
    present = np.ones(P.shape[1:], bool) if present is None else present
    H, W = present.shape
    out = np.zeros((layers, H, W), np.uint8)
    for a in range(0, H, block):
        for b in range(0, W, block):
            s = np.s_[a:a + block, b:b + block]
            if not present[s].any():
                continue
            t = sample_tile(level, P[(slice(None),) + s], normals[(slice(None),) + s], present[s], layers, exact)
            if t is not None:
                out[:, a:a + t.shape[1], b:b + t.shape[2]] = t
    return out
