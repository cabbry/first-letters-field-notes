"""Surface meshes: tifxyz read/write, the pixel <-> grid convention, isometric flattening, distance between meshes, cropping.

Grid convention (the only place the half-resolution offset is implemented):
  P.npy is the half-resolution grid of a surface (one point every 2 voxels along the sheet). A rendered image has full resolution; its
  pixel (i, j) sits at P[:, HALF_OFFSET + i / 2, HALF_OFFSET + j / 2]. Equivalently pixel p of the half-resolution image ``img[::2, ::2]``
  sits at P[p + HALF_OFFSET]. tifxyz nodes are written every NODE_STEP voxels, node n = P[HALF_OFFSET + n * NODE_STEP / 2] = full pixel
  n * NODE_STEP. Use `pixel_to_node` / `node_to_pixel` and `nodes_from_grid` instead of re-deriving the offset.
"""
from __future__ import annotations

import json
import os
import uuid as _uuid

import numpy as np
import tifffile
from scipy import ndimage, optimize
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from . import config


# ---------------------------------------------------------------- grid convention

def pixel_to_node(i, j, half: bool = True):
    """Image pixel -> fractional index into the half-resolution grid P. `half`: (i, j) is a pixel of the half-resolution image
    (img[::2, ::2]); otherwise of the full-resolution render."""
    s = 1.0 if half else 0.5
    return (np.asarray(i) * s + config.HALF_OFFSET, np.asarray(j) * s + config.HALF_OFFSET)


def node_to_pixel(a, b, half: bool = True):
    """Inverse of `pixel_to_node`: fractional index (a, b) into P -> image pixel (half- or full-resolution image)."""
    s = 1.0 if half else 2.0
    return ((np.asarray(a) - config.HALF_OFFSET) * s, (np.asarray(b) - config.HALF_OFFSET) * s)


def _node_slice(node_step: int = config.NODE_STEP) -> slice:
    start = int(pixel_to_node(0, 0, half=False)[0])
    return slice(start, None, node_step // 2)


def nodes_from_grid(P: np.ndarray, present: np.ndarray, node_step: int = config.NODE_STEP) -> tuple[np.ndarray, np.ndarray]:
    """tifxyz nodes (3, h, w) and their presence taken from a half-resolution grid P (3, H, W): node n = full-resolution pixel n * node_step."""
    s = _node_slice(node_step)
    return P[:, s, s], present[s, s]


def node_to_grid(n, node_step: int = config.NODE_STEP):
    """Fractional tifxyz node index -> fractional index into P."""
    return pixel_to_node(np.asarray(n) * node_step, 0, half=False)[0]


# ---------------------------------------------------------------- tifxyz

def read_tifxyz(d: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """-> (nodes (3, h, w) float32 in (z, y, x), present (x > 0, as the official meshes mark missing nodes with -1), meta dict)."""
    xyz = np.stack([tifffile.imread(os.path.join(d, c + ".tif")).astype(np.float32) for c in "zyx"])
    meta = {}
    if os.path.exists(os.path.join(d, "meta.json")):
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    return xyz, xyz[2] > 0, meta


def write_tifxyz(d: str, nodes: np.ndarray, present: np.ndarray, meta: dict | None = None, node_step: int = config.NODE_STEP) -> None:
    """Write x/y/z.tif (float32, -1 where absent) and meta.json (format, type, scale and bbox in (x, y, z) are filled in)."""
    os.makedirs(d, exist_ok=True)
    for k, c in ((2, "x"), (1, "y"), (0, "z")):
        tifffile.imwrite(os.path.join(d, c + ".tif"), np.where(present, nodes[k], -1).astype(np.float32))
    m = dict(meta or {})
    if present.any():
        lo, hi = nodes[:, present].min(1), nodes[:, present].max(1)
        m.setdefault("bbox", [[float(lo[2]), float(lo[1]), float(lo[0])], [float(hi[2]), float(hi[1]), float(hi[0])]])
    m.setdefault("format", "tifxyz")
    m.setdefault("scale", [1.0 / node_step, 1.0 / node_step])
    m.setdefault("type", "seg")
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)


def write_surface(d: str, P_half: np.ndarray, present_half: np.ndarray, meta: dict | None = None) -> str:
    """Write a surface folder: P.npy, present.npy (half resolution) and the tifxyz nodes."""
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "P.npy"), P_half.astype(np.float32))
    np.save(os.path.join(d, "present.npy"), present_half.astype(bool))
    g, ok = nodes_from_grid(P_half, present_half)
    write_tifxyz(d, g, ok, meta)
    return d


def _voxel_cm(meta: dict) -> float | None:
    v = meta.get("volume", {}).get("voxel_um")
    return None if v is None else float(v) * 1e-4


# ---------------------------------------------------------------- flattening

def _edges(ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n1, n2 = ok.shape
    idx = -np.ones(ok.shape, int)
    idx[ok] = np.arange(ok.sum())
    E = []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)):   # edges, diagonals, and 2-steps (bending stiffness)
        a = idx[max(0, -di):n1 - max(0, di), max(0, -dj):n2 - max(0, dj)]
        b = idx[max(0, di):, max(0, dj):][:a.shape[0], :a.shape[1]] if dj >= 0 else idx[di:, :n2 + dj][:a.shape[0], :a.shape[1]]
        if dj < 0:
            a = idx[:n1 - di, -dj:]
        m = (a >= 0) & (b >= 0)
        E.append(np.stack([a[m], b[m]], 1))
    return np.concatenate(E), idx


def _ratio_stats(X, E, L) -> dict:
    ratio = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) / L
    return {"median": float(np.median(ratio)), "p5": float(np.percentile(ratio, 5)), "p95": float(np.percentile(ratio, 95)),
            "std": float(ratio.std()), "over_5pct": float((np.abs(ratio - 1) > 0.05).mean())}


def flatten_grid(P: np.ndarray, pr: np.ndarray, smoothing: float = 8.0, node_step: int = config.NODE_STEP, maxiter: int = 3000,
                 maxfun: int = 4000) -> tuple[np.ndarray, np.ndarray, dict]:
    """Isometric flattening of a half-resolution grid (P (3, H, W), present). Each node (every node_step voxels) gets a 2D position whose
    distances to its neighbours (edges, diagonals, 2-steps) equal the 3D distances on the sheet smoothed by `smoothing` (springs, L-BFGS);
    the surface is then resampled on a regular grid of that plane (2 voxels per pixel). -> (P_flat, present_flat, stats)."""
    P = P.astype(np.float64)
    k = node_step // 2
    wgt = ndimage.gaussian_filter(pr.astype(np.float64), smoothing)
    Psm = np.stack([ndimage.gaussian_filter(P[c] * pr, smoothing) / np.maximum(wgt, 1e-3) for c in range(3)]) if smoothing > 0 else P
    s = _node_slice(node_step)
    G = Psm[:, s, s]
    ok = pr[s, s] & (wgt[s, s] > 0.3)
    lab, nl = ndimage.label(ok)                     # largest connected component of valid nodes
    ok = lab == (1 + np.argmax(ndimage.sum(ok, lab, range(1, nl + 1))))
    N = int(ok.sum())
    E, _ = _edges(ok)
    pts = G[:, ok].T
    L = np.linalg.norm(pts[E[:, 0]] - pts[E[:, 1]], axis=1)
    ii, jj = np.nonzero(ok)
    X0 = np.stack([ii, jj], 1).astype(np.float64) * node_step

    def energy(x):
        X = x.reshape(N, 2)
        dvec = X[E[:, 0]] - X[E[:, 1]]
        ln = np.maximum(np.linalg.norm(dvec, axis=1), 1e-9)
        r = ln - L
        g = np.zeros((N, 2))
        c = (2 * r / ln)[:, None] * dvec
        np.add.at(g, E[:, 0], c)
        np.add.at(g, E[:, 1], -c)
        return float((r * r).sum()), g.ravel()

    stats = {"before": _ratio_stats(X0, E, L)}
    res = optimize.minimize(energy, X0.ravel(), jac=True, method="L-BFGS-B",
                            options={"maxiter": maxiter, "maxfun": maxfun, "ftol": 1e-12, "gtol": 1e-8})
    X = res.x.reshape(N, 2)
    # gauge: same orientation as the original grid (rotation + translation, no scaling)
    A, B = X - X.mean(0), X0 - X0.mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1
        Rm = U @ Vt
    X = A @ Rm
    X -= X.min(0)
    stats["after"] = _ratio_stats(X, E, L)
    stats["iterations"] = int(res.nit)
    stats["plane_size_vox"] = [float(v) for v in X.max(0)]
    # resample on a regular grid of the plane: (s, t) -> fractional node indices (i, j) -> 3D point
    f = LinearNDInterpolator(X, np.stack([ii, jj], 1).astype(np.float64))
    S, Tt = int(np.ceil(X[:, 0].max() / 2)) + 1, int(np.ceil(X[:, 1].max() / 2)) + 1
    ss, tt = np.meshgrid(np.arange(S) * 2.0, np.arange(Tt) * 2.0, indexing="ij")
    ijf = f(np.stack([ss.ravel(), tt.ravel()], 1)).reshape(S, Tt, 2)
    val = ~np.isnan(ijf[..., 0])
    ijf = np.nan_to_num(ijf)
    co = [node_to_grid(ijf[..., 0], node_step), node_to_grid(ijf[..., 1], node_step)]
    Pf = np.stack([ndimage.map_coordinates(P[c], co, order=1, mode="nearest") for c in range(3)]).astype(np.float32)
    prf = val & (ndimage.map_coordinates(pr.astype(np.float32), co, order=1, mode="constant") > 0.5)
    g, okg = nodes_from_grid(Pf, prf, node_step)
    dh = np.linalg.norm(g[:, 1:, :] - g[:, :-1, :], axis=0)[okg[1:, :] & okg[:-1, :]]
    dv = np.linalg.norm(g[:, :, 1:] - g[:, :, :-1], axis=0)[okg[:, 1:] & okg[:, :-1]]
    dd = np.concatenate([dh, dv]) / node_step
    if dd.size:
        stats["written_node_spacing"] = {"median": float(np.median(dd)), "p5": float(np.percentile(dd, 5)), "p95": float(np.percentile(dd, 95))}
    return Pf, prf, stats


def flatten_dir(src: str, dst: str, smoothing: float = 8.0, verbose: bool = False) -> str:
    """Flatten the surface folder `src` (P.npy, present.npy, meta.json) into `dst` (same layout)."""
    P = np.load(os.path.join(src, "P.npy"))
    pr = np.load(os.path.join(src, "present.npy"))
    meta_src = {}
    if os.path.exists(os.path.join(src, "meta.json")):
        with open(os.path.join(src, "meta.json"), encoding="utf-8") as f:
            meta_src = json.load(f)
    Pf, prf, stats = flatten_grid(P, pr, smoothing)
    if verbose:
        for k in ("before", "after"):
            s = stats[k]
            print("%s: in-plane / on-sheet length ratio median %.3f, p5/p95 %.3f/%.3f, std %.3f, edges > 5%% off %.1f %%"
                  % (k, s["median"], s["p5"], s["p95"], s["std"], 100 * s["over_5pct"]), flush=True)
    meta = {"area_vx2": float(prf.sum() * 4), "source": "piecewise tracking + isometric flattening (flfn.mesh.flatten)",
            "uuid": os.path.basename(os.path.normpath(dst)), "flatten": {"smoothing": smoothing, **stats}}
    vcm = _voxel_cm(meta_src)
    if vcm is not None:
        meta["area_cm2"] = float(prf.sum() * 4 * vcm ** 2)
    if "volume" in meta_src:
        meta["volume"] = meta_src["volume"]
    return write_surface(dst, Pf, prf, meta)


def flatten(name: str, smoothing: float = 8.0, verbose: bool = False) -> str:
    """Isometric flattening of surfaces/<name> -> surfaces/<name>_flat (see `flatten_grid`)."""
    src = os.path.join(config.DATA, "surfaces", name)
    return flatten_dir(src, config.out_dir("surfaces", name + "_flat"), smoothing, verbose)


# ---------------------------------------------------------------- distance to another mesh

def mesh_gap_arrays(P: np.ndarray, present: np.ndarray, xyz: np.ndarray, i: float, j: float, window: int = 640,
                    stride: int = 3, max_lateral: float = 3.0, node_step: int = config.NODE_STEP) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance (voxels, along the other mesh's normal) from P[:, ::stride, ::stride] to the tifxyz mesh `xyz` (3, h, w) zyx,
    densified every 2 voxels within +-window voxels of its node (i, j). -> (gap, valid) where valid = present and lateral offset < max_lateral."""
    off = np.arange(-window, window, 2) / float(node_step)
    rr, cc = np.meshgrid(i + off, j + off, indexing="ij")
    ok = (rr >= 0) & (cc >= 0) & (rr < xyz[0].shape[0] - 1) & (cc < xyz[0].shape[1] - 1)
    M = np.stack([ndimage.map_coordinates(a, [rr, cc], order=1) for a in xyz])
    valid = ndimage.map_coordinates((xyz[2] > 0).astype(np.float32), [rr, cc], order=0) > 0
    n = np.cross(np.gradient(M, axis=1), np.gradient(M, axis=2), axis=0)
    n = np.stack([ndimage.gaussian_filter(x, 5) for x in n])
    n /= np.linalg.norm(n, axis=0)
    keep = (ok & valid).ravel()
    Mf, nf = M.reshape(3, -1).T[keep], n.reshape(3, -1).T[keep]
    Q = P[:, ::stride, ::stride]
    pr = present[::stride, ::stride]
    d, idx = cKDTree(Mf).query(Q.reshape(3, -1).T)
    sd = ((Q.reshape(3, -1).T - Mf[idx]) * nf[idx]).sum(1).reshape(pr.shape)
    lat = np.sqrt(np.maximum(d.reshape(pr.shape) ** 2 - sd ** 2, 0))
    return sd, pr & (lat < max_lateral)


def mesh_gap(P: np.ndarray, other_tifxyz_dir: str, present: np.ndarray | None = None, ij: tuple[float, float] | None = None,
             **kw) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each point of P (3, H, W) to the tifxyz mesh in `other_tifxyz_dir`; see `mesh_gap_arrays`. The window is centred on
    node `ij`, by default the node nearest to the centre of P."""
    xyz, val, meta = read_tifxyz(other_tifxyz_dir)
    present = np.ones(P.shape[1:], bool) if present is None else present
    if ij is None:
        gi, gj = np.nonzero(val)
        _, n0 = cKDTree(xyz[:, val].T).query(P[:, P.shape[1] // 2, P.shape[2] // 2])
        ij = (float(gi[n0]), float(gj[n0]))
    step = int(round(1.0 / meta["scale"][0])) if meta.get("scale") else config.NODE_STEP
    return mesh_gap_arrays(P, present, xyz, ij[0], ij[1], node_step=step, **kw)


# ---------------------------------------------------------------- cropping

def crop_tifxyz(src: str, dst: str, rows: tuple[int, int], cols: tuple[int, int]) -> str:
    """Copy the node window [rows[0]:rows[1], cols[0]:cols[1]] of a tifxyz mesh to `dst`. meta.json gains "offset_px": pixel (r, c) of
    a render of the crop is pixel (r + offset[0], c + offset[1]) of a render of the source."""
    os.makedirs(dst, exist_ok=True)
    (l0, l1), (c0, c1) = rows, cols
    for c in "xyz":
        a = tifffile.imread(os.path.join(src, c + ".tif"))
        tifffile.imwrite(os.path.join(dst, c + ".tif"), a[l0:l1, c0:c1].astype(np.float32))
    meta = {}
    if os.path.exists(os.path.join(src, "meta.json")):
        with open(os.path.join(src, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    step = int(round(1.0 / meta["scale"][0])) if meta.get("scale") else config.NODE_STEP
    meta["source"] = "window [%d:%d, %d:%d] of %s" % (l0, l1, c0, c1, os.path.basename(os.path.normpath(src)))
    meta["offset_px"] = [step * l0, step * c0]
    with open(os.path.join(dst, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return dst


def new_uuid(name: str) -> str:
    return name + "-" + str(_uuid.uuid4())[:8]
