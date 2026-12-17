"""Tracking one papyrus sheet in a surface-prediction volume.

The prediction is resampled in a local frame (rows u, columns v every 2 voxels, depth w every voxel), giving S (U, V, W). `track_ridge`
follows the sheet in S: strict neighbour-to-neighbour growth on clean ridges, welded zones (two touching sheets) crossed along their
continuous edge, holes filled from their whole border, and detached pieces re-attached after a vote. `track` wraps it with frame
re-fitting, an optional curved (quadratic) frame, height smoothing and normals.
"""
from __future__ import annotations

import heapq
import json
import os
from collections import deque

import numpy as np
from scipy import ndimage

from . import config, mesh, remote
from .sampling import fit_frame, read_frame

GRID = 2            # voxels between samples along the sheet in S
THR = 50.0          # prediction level of a "strong" sample (greedy method)


# ---------------------------------------------------------------- slopes and ridge following

def structure_slopes(S: np.ndarray, sig: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slopes dh/du, dh/dv (per lateral voxel) of the sheet at every sample of S (U, V, W) from the structure tensor (grid step 2 in u, v),
    and the Jww component. The normal is the dominant eigenvector, approximated by 3 power iterations from (Juw, Jvw, Jww)."""
    g = [ndimage.gaussian_filter1d(S, 1.5, axis=a, order=1) for a in range(3)]
    g[0] /= 2.0
    g[1] /= 2.0                                  # step-2 grid -> per voxel
    f = lambda x: ndimage.gaussian_filter(x, (sig / 2, sig / 2, sig))
    Juw, Jvw, Jww = f(g[0] * g[2]), f(g[1] * g[2]), f(g[2] * g[2])
    Juu, Jvv, Juv = f(g[0] * g[0]), f(g[1] * g[1]), f(g[0] * g[1])
    n = np.stack([Juw, Jvw, Jww])
    for _ in range(3):
        n = np.stack([Juu * n[0] + Juv * n[1] + Juw * n[2], Juv * n[0] + Jvv * n[1] + Jvw * n[2], Juw * n[0] + Jvw * n[1] + Jww * n[2]])
        n /= np.maximum(np.linalg.norm(n, axis=0), 1e-6)
    nw = np.where(np.abs(n[2]) < 0.2, np.sign(n[2]) * 0.2 + (n[2] == 0) * 0.2, n[2])
    return (-n[0] / nw).astype(np.float32), (-n[1] / nw).astype(np.float32), Jww


def _runlen(B):
    c = np.cumsum(B, axis=2, dtype=np.int16)
    fwd = c - np.maximum.accumulate(np.where(~B, c, 0), axis=2)
    Br = B[:, :, ::-1]
    c2 = np.cumsum(Br, axis=2, dtype=np.int16)
    bwd = (c2 - np.maximum.accumulate(np.where(~Br, c2, 0), axis=2))[:, :, ::-1]
    return np.where(B, fwd + bwd - 1, 0)


def _find_run(col, h0, tol):
    """Centre of the True run of `col` nearest to h0 (centre within tol), or None."""
    W = len(col)
    i0 = int(round(h0))
    best = None
    for d in range(0, int(tol) + 4):
        for i in ((i0 + d, i0 - d) if d else (i0,)):
            if 0 <= i < W and col[i]:
                a = i
                while a > 0 and col[a - 1]:
                    a -= 1
                b = i
                while b < W - 1 and col[b + 1]:
                    b += 1
                c = (a + b) / 2.0
                if abs(c - h0) <= tol and (best is None or abs(c - h0) < abs(best - h0)):
                    best = c
        if best is not None:
            return best
    return None


def _thick_edge(col, h0, th, tol):
    """Inside a thick run (welded sheets): centre of our sheet from the edge that stayed continuous, or None."""
    W = len(col)
    i0 = int(round(h0))
    if not (0 <= i0 < W):
        return None
    if not col[i0]:
        for d in (1, -1, 2, -2):
            if 0 <= i0 + d < W and col[i0 + d]:
                i0 += d
                break
        else:
            return None
    a = i0
    while a > 0 and col[a - 1]:
        a -= 1
    b = i0
    while b < W - 1 and col[b + 1]:
        b += 1
    lo, hi = a - 0.5 + th / 2, b + 0.5 - th / 2                # centre if our sheet is at the bottom / top of the run
    cl, ch = abs(lo - h0), abs(hi - h0)
    if min(cl, ch) > tol:
        return None
    return lo if cl <= ch else hi


def _grow(C, B, su, sv, h, q, seeds, tol, th=4.0):
    """Strict growth from fixed pixels in order of path length. Clean ridges first (q = 1); welded zones (q = 2) only afterwards,
    following their continuous edge."""
    U = C.shape[0]
    dq = deque(seeds)
    dq2 = deque()
    n = 0
    while dq or dq2:
        a, b = dq.popleft() if dq else dq2.popleft()
        ha = h[a, b]
        iz = int(np.clip(round(ha), 0, C.shape[2] - 1))
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if x < 0 or y < 0 or x >= U or y >= U or q[x, y]:
                continue
            sa, sb = su[a, b, iz], sv[a, b, iz]
            h0 = ha + 2.0 * (sa * da + sb * db)
            c = _find_run(C[x, y], h0, tol)
            if c is not None:
                h[x, y] = c
                q[x, y] = 1
                dq.append((x, y))
                n += 1
            elif B is not None:
                c = _thick_edge(B[x, y], h0, th * np.sqrt(1 + sa * sa + sb * sb), tol)
                if c is not None:
                    h[x, y] = c
                    q[x, y] = 2
                    dq2.append((x, y))
                    n += 1
    return n


def _fill(h, q, su, sv):
    """Fill unfixed pixels by extending the local slope from the nearest border."""
    U = h.shape[0]
    W = su.shape[2]
    out = np.where(q > 0, h, np.nan).astype(np.float32)
    d = ndimage.distance_transform_edt(q == 0)
    pts = np.argwhere(q == 0)
    pts = pts[np.argsort(d[pts[:, 0], pts[:, 1]], kind="stable")]
    for x, y in pts:
        x0, x1, y0, y1 = max(x - 1, 0), min(x + 2, U), max(y - 1, 0), min(y + 2, U)
        nb = out[x0:x1, y0:y1]
        ok = ~np.isnan(nb)
        if not ok.any():
            continue
        iz = int(np.clip(round(float(nb[ok].mean())), 0, W - 1))
        gx, gy = np.meshgrid(np.arange(x0, x1) - x, np.arange(y0, y1) - y, indexing="ij")
        out[x, y] = float((nb[ok] - 2.0 * (su[x, y, iz] * gx[ok] + sv[x, y, iz] * gy[ok])).mean())
    bad = np.isnan(out)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    return out


def track_ridge(S: np.ndarray, wm: int, lvl: float = 100.0, max_th: float = 5.0, tol: float = 1.5, tol_seed: float = 1.5, dist: int = 6,
                sig_slope: float = 8.0, rounds: int = 40, min_frag: int = 30, vote: float = 0.6, vote_tol: float = 2.5,
                seed_w: float | None = None, verbose: bool = False) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Follow the sheet in S (U, U, 2 wm + 1), starting near the centre column at depth wm (+ seed_w).
    -> h (U, U) height relative to wm, q (1: clean ridge, 2: welded zone crossed by its edge, 0: interpolated); (None, None) without seed."""
    U = S.shape[0]
    su, sv, _ = structure_slopes(S, sig_slope)
    B = S >= lvl
    thick = ndimage.binary_dilation(_runlen(B) / np.sqrt(1 + su ** 2 + sv ** 2) > max_th, structure=np.ones((3, 3, 1), bool))
    C = B & ~thick
    h = np.full((U, U), np.nan, np.float32)
    q = np.zeros((U, U), np.uint8)
    c = U // 2
    seed = None
    for r in range(0, 12):                                   # first column near the centre carrying a clean ridge
        for x in range(c - r, c + r + 1):
            for y in range(c - r, c + r + 1):
                v = _find_run(C[x, y], wm if seed_w is None else wm + seed_w, 5.0)
                if v is not None:
                    seed = (x, y, v)
                    break
            if seed:
                break
        if seed:
            break
    if seed is None:
        return None, None
    h[seed[0], seed[1]] = seed[2]
    q[seed[0], seed[1]] = 1
    _grow(C, B, su, sv, h, q, [seed[:2]], tol)
    for it in range(rounds):
        hf = _fill(h, q, su, sv)
        d = ndimage.distance_transform_edt(q == 0)
        cand = np.argwhere((q == 0) & (d <= dist))
        cand = cand[np.argsort(d[cand[:, 0], cand[:, 1]])]
        added = 0
        for x, y in cand:
            if q[x, y]:
                continue
            v = _find_run(C[x, y], hf[x, y], tol_seed)
            if v is None:
                continue
            # trial: the attached piece must be large enough, else it is cancelled
            h2, q2 = h.copy(), q.copy()
            h2[x, y] = v
            q2[x, y] = 1
            n = _grow(C, B, su, sv, h2, q2, [(x, y)], tol)
            if n + 1 >= min_frag:
                new = (q2 > 0) & (q == 0)
                # vote: on the piece's rim, agreement with the interpolation must be a majority
                ring = new & (d <= dist)
                agree = np.abs(h2[ring] - hf[ring]) <= vote_tol
                if agree.mean() >= vote:
                    h, q = h2, q2
                    added += n + 1
                else:
                    q[new] = 255                             # rejected: temporary mark, no new trial this round
            else:
                q[x, y] = 0
        q[q == 255] = 0
        if verbose:
            print("   round", it, "added", added, "cover %.2f" % (q > 0).mean(), flush=True)
        if added < 20:
            break
    hf = _fill(h, q, su, sv)
    return np.where(q > 0, h, hf) - wm, q


def track_greedy(S: np.ndarray, wm: int = 120, win: int = 3, pen: float = 8.0, thr: float = THR, rad: int = 2, plane: bool = False,
                 prio_pen: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Older best-first tracker extending the local plane (kept for comparison). -> h relative to wm (NaN where unreached), score."""
    U = S.shape[0]
    h = np.full((U, U), np.nan, np.float32)
    sc = np.zeros((U, U), np.float32)
    c = U // 2
    w0 = int(np.argmax(S[c, c, wm - 5:wm + 6])) + wm - 5
    h[c, c] = w0
    sc[c, c] = S[c, c, w0]
    heap = [(-float(sc[c, c]), c, c)]
    queued = np.zeros((U, U), bool)
    queued[c, c] = True
    off = np.arange(-win, win + 1)
    dx, dy = np.meshgrid(np.arange(-rad, rad + 1), np.arange(-rad, rad + 1), indexing="ij")
    while heap:
        _, a, b = heapq.heappop(heap)
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if x < rad or y < rad or x >= U - rad or y >= U - rad or queued[x, y]:
                continue
            nb = h[x - rad:x + rad + 1, y - rad:y + rad + 1]
            wt = sc[x - rad:x + rad + 1, y - rad:y + rad + 1]
            ok = ~np.isnan(nb) & (wt > 0)
            if ok.sum() == 0:
                ok = ~np.isnan(nb)
            if plane and ok.sum() >= 8:
                A = np.stack([np.ones(ok.sum()), dx[ok], dy[ok]], 1)
                AtA = A.T @ A
                AtA[1, 1] += 2.0
                AtA[2, 2] += 2.0
                h0 = float(np.linalg.solve(AtA, A.T @ nb[ok])[0])
            else:
                h0 = float(nb[ok].mean())
            iw = int(round(h0))
            if iw - win - 2 < 0 or iw + win + 3 > S.shape[2]:
                h[x, y] = h0
                queued[x, y] = True
                heapq.heappush(heap, (1e3, x, y))
                continue
            col = S[x, y, iw - win:iw + win + 1]
            k = int(np.argmax(col - pen * np.abs(iw + off - h0)))
            v = float(col[k])
            if v < thr:
                h[x, y] = h0
                s = 0.0
                pr = 1e3
            else:
                seg = S[x, y, iw + off[k] - 2:iw + off[k] + 3]
                pos = iw + off[k] + np.arange(-2, 3)
                h[x, y] = float((seg * pos).sum() / seg.sum())
                s = v
                pr = -v + prio_pen * abs(h[x, y] - h0)
            sc[x, y] = s
            queued[x, y] = True
            heapq.heappush(heap, (pr, x, y))
    return h - wm, sc


# ---------------------------------------------------------------- tracking a patch

def make_frame(e1, e2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(e1, e2, n) from two directions: e1 normalised, e2 orthogonalised, n = cross(e1, e2) taken on (z, y, x) vectors."""
    e1 = np.asarray(e1, np.float64) / np.linalg.norm(e1)
    e2 = np.asarray(e2, np.float64) - (np.asarray(e2, np.float64) @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return e1, e2, np.cross(e1, e2)


def track(level, center, size: int = 768, wm: int = 120, method: str = "pieces", refit: bool = True, frame=None, curved: bool = False,
          sigma_h: float = 2.0, clean_only: bool = False, smooth_S=(1.0, 1.0, 1.5), present_sigma: float = 4.0, present_thr: float = 0.4,
          normal_sigma: float = 10.0, right_handed: bool = False, reasons: dict | None = None, ridge_kw: dict | None = None) -> dict | None:
    """Track the sheet of the surface prediction `level` around `center` (z, y, x) on a size x size voxel patch.

    frame: None (local fit, `sampling.fit_tile`; see its mirror caveat and `right_handed`), or (e1, e2, n) imposed, the centre already on
    the sheet; (e1, e2) is completed by `make_frame`. wm: half depth of the explored slab. method: "pieces" (`track_ridge`) or "greedy".
    refit: re-orient the frame up to twice on the tracked sheet's mean plane. curved: explore around a fitted quadratic surface instead
    of the plane. sigma_h: height smoothing (grid pixels of 2 voxels); clean_only: rely on clean ridges (q = 1) only and interpolate the rest.
    -> None, or dict(P (3, size, size) full resolution, nl unit normals, present, cover, center, normal, e1, e2, hrange, refit).
    """
    T, H, ST = size, size // 2, GRID
    ridge_kw = ridge_kw or {}
    if frame is None:
        f0 = fit_frame(level, center, right_handed=right_handed, reasons=reasons)
        if f0 is None:
            return None
        c0, e1, e2, n = f0
    else:
        if len(frame) == 2:
            frame = make_frame(*frame)
        c0 = np.array(center, np.float32)
        e1, e2, n = (np.asarray(x, np.float32) for x in frame)
    us = np.arange(-H, H, ST, dtype=np.float32) + ST / 2
    ws = np.arange(-wm, wm + 1, dtype=np.float32)
    n_first = n.copy()
    info = []
    seed_w = 0.0
    pieces = method == "pieces"
    for step in range(3 if (pieces and refit) else 1):
        S = ndimage.gaussian_filter(read_frame(level, c0, e1, e2, n, us, us, ws), smooth_S)
        if not pieces:
            break
        h, q = track_ridge(S, wm, seed_w=seed_w, **ridge_kw)
        if h is None:
            return None
        # re-fit: mean plane of the tracked sheet; if the patch is tilted against it, re-orient the frame (centre kept on the sheet)
        uu, vv = np.meshgrid(us, us, indexing="ij")
        m = q > 0
        A = np.stack([np.ones(m.sum()), uu[m], vv[m]], 1)
        (a0, b1, b2), *_ = np.linalg.lstsq(A, h[m].astype(np.float64), rcond=None)
        info.append((float(m.mean()), float(b1), float(b2), float(np.abs(h[m]).max())))
        mid = 0.5 * (float(np.percentile(h[m], 1)) + float(np.percentile(h[m], 99)))
        if (max(abs(b1), abs(b2)) < 0.05 and abs(mid) < 0.15 * wm) or step == 2 or not refit:
            break
        ci = len(us) // 2
        seed_w = float(h[ci, ci]) - mid       # frame centre moved to the middle of the heights; the seed sheet is expected at seed_w
        c0 = (c0 + n * mid).astype(np.float32)
        n2 = n - b1 * e1 - b2 * e2
        n2 /= np.linalg.norm(n2)
        e1n = e1 - (e1 @ n2) * n2
        e1n /= np.linalg.norm(e1n)
        e2n = np.cross(n2, e1n)
        if e2n @ e2 < 0:
            e2n = -e2n
        n, e1, e2 = n2.astype(np.float32), e1n.astype(np.float32), e2n.astype(np.float32)
    Qoff = np.zeros((len(us), len(us)), np.float32)
    if pieces and curved:
        # curved frame: quadratic surface fitted on the tracked sheet, slab +-wm taken around it
        uu, vv = np.meshgrid(us / H, us / H, indexing="ij")
        ci = len(us) // 2
        Bq = np.stack([np.ones_like(uu), uu, vv, uu * uu, uu * vv, vv * vv], -1)
        for cstep in range(3):
            m = q > 0
            coef, *_ = np.linalg.lstsq(Bq[m].astype(np.float64), (h + Qoff)[m].astype(np.float64), rcond=None)
            Qnew = (Bq @ coef).astype(np.float32)
            if not np.isfinite(Qnew).all() or np.abs(Qnew).max() > T:      # fitted on too little sheet: extrapolation diverges
                info.append(("curved", cstep, float(m.mean()), "diverging fit, %.0f voxels" % float(np.nanmax(np.abs(Qnew)))))
                break
            S = ndimage.gaussian_filter(read_frame(level, c0, e1, e2, n, us, us, ws, off=Qnew), smooth_S)
            h2, q2 = track_ridge(S, wm, seed_w=float((h + Qoff)[ci, ci] - Qnew[ci, ci]), **ridge_kw)
            if h2 is None or (q2 > 0).mean() <= (q > 0).mean() + 0.005:
                info.append(("curved", cstep, float(m.mean()), "no gain"))
                break
            h, q, Qoff = h2, q2, Qnew
            info.append(("curved", cstep, float((q > 0).mean()), float(np.abs(h[q > 0]).max()), float(np.abs(Qoff).max())))
    if pieces:
        sc = np.where(q > 0, 255.0, 0.0).astype(np.float32)
    else:
        h, sc = track_greedy(S, wm, plane=True, rad=3, win=2, pen=20.0, prio_pen=60.0, thr=THR)
        miss = np.isnan(h)
        if miss.any():
            idx = ndimage.distance_transform_edt(miss, return_distances=False, return_indices=True)
            h = h[tuple(idx)]
            sc = np.where(miss, 0, sc)
    strong = (sc >= THR).astype(np.float32)
    q1 = clean_only and pieces
    wgt = (q == 1).astype(np.float32) if q1 else strong
    den = ndimage.gaussian_filter(wgt, sigma_h)
    hs = ndimage.gaussian_filter(np.where(wgt > 0, h, 0), sigma_h) / np.maximum(den, 1e-3)
    if q1:
        bad = den <= 0.05
        if bad.any() and not bad.all():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            hs = hs[tuple(idx)]
    hs = np.clip(np.where((den > 0.05) | q1, hs, h), -wm, wm)   # off the tracked sheet the extension may diverge
    hs = hs + Qoff
    zoom = lambda x: ndimage.zoom(x, ST, order=1, mode="nearest", grid_mode=True)
    height, present = zoom(hs.astype(np.float32)), zoom(ndimage.gaussian_filter(strong, present_sigma)) > present_thr
    gu, gv = np.meshgrid(np.arange(T) - H + 0.5, np.arange(T) - H + 0.5, indexing="ij")
    P = c0[:, None, None] + e1[:, None, None] * gu + e2[:, None, None] * gv + n[:, None, None] * height
    nl = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=2), axis=0)
    nl = np.stack([ndimage.gaussian_filter(x, normal_sigma) for x in nl])
    nl /= np.linalg.norm(nl, axis=0)
    if (nl * n_first[:, None, None]).sum(0).mean() < 0:
        nl = -nl
    hrange = [float(np.nanmin(height[present])), float(np.nanmax(height[present]))] if present.any() else [0.0, 0.0]
    return {"P": P.astype(np.float32), "nl": nl.astype(np.float32), "present": present, "cover": float(present.mean()),
            "center": tuple(float(v) for v in c0), "normal": n, "e1": e1, "e2": e2, "hrange": hrange, "refit": info}


def _surface_level(vol: config.Volume, surface_pattern: str = "m7"):
    surf, scan = remote.find_paths(vol, surface_pattern)
    if surf is None:
        raise RuntimeError("no surface prediction found for this volume")
    return remote.Level(surf, 0), scan


def track_surface(vol: config.Volume, center_zyx, size_vox: int, frame=None, curved: bool = True, wm: int = 200, sigma_h: float = 2.0,
                  surface_level=None, **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One large traced patch (no seams) of side size_vox around center_zyx. -> (P, normals, present) at full resolution
    (3, size, size). Raises RuntimeError if no sheet is tracked. Other keywords go to `track`."""
    tr = track_surface_dict(vol, center_zyx, size_vox, frame, curved, wm, sigma_h, surface_level, **kw)
    return tr["P"], tr["nl"], tr["present"]


def track_surface_dict(vol, center_zyx, size_vox, frame=None, curved=True, wm=200, sigma_h=2.0, surface_level=None, **kw) -> dict:
    s0 = surface_level if surface_level is not None else _surface_level(vol)[0]
    reasons = {}
    tr = track(s0, tuple(float(v) for v in center_zyx), size=size_vox, wm=wm, curved=curved, frame=frame, sigma_h=sigma_h,
               reasons=reasons, **kw)
    if tr is None:
        raise RuntimeError("sheet not tracked from %s (%s)" % (tuple(center_zyx), reasons or "no seed"))
    if tr["cover"] < 0.02:
        raise RuntimeError("sheet not tracked from %s (cover %.3f)" % (tuple(center_zyx), tr["cover"]))
    return tr


def track_to_surface(vol: config.Volume, center_zyx, size_vox: int, name: str, frame=None, **kw) -> str:
    """Track a patch (`track_surface`) and write surfaces/<name>: P.npy, present.npy (half resolution), tifxyz nodes, meta.json."""
    tr = track_surface_dict(vol, center_zyx, size_vox, frame, **kw)
    P, pr = tr["P"], tr["present"]
    meta = {"area_vx2": float(pr.sum()), "area_cm2": float(pr.sum() * vol.voxel_cm ** 2), "source": "piecewise tracking (flfn.tracking)",
            "uuid": mesh.new_uuid(name), "volume": {"scroll": vol.scroll, "volume_id": vol.volume_id, "voxel_um": vol.voxel_um},
            "tracking": {"center": list(tr["center"]), "cover": tr["cover"], "hrange": tr["hrange"], "size_vox": size_vox,
                         "e1": [float(v) for v in tr["e1"]], "e2": [float(v) for v in tr["e2"]], "normal": [float(v) for v in tr["normal"]]}}
    return mesh.write_surface(config.out_dir("surfaces", name), P[:, ::2, ::2], pr[::2, ::2], meta)


# ---------------------------------------------------------------- several patches

def _inside(shape, tr, layers=config.LAYERS) -> bool:
    """Would the rendering box of the patch (layers along the normals) stay inside a volume of this shape?"""
    kk = np.array([-(layers // 2), layers // 2], np.int64)
    co = tr["P"][:, None] + tr["nl"][:, None] * kk[None, :, None, None]
    lo = np.floor(co.reshape(3, -1).min(1)).astype(int) - 1
    hi = np.ceil(co.reshape(3, -1).max(1)).astype(int) + 2
    return not ((lo < 0).any() or (hi > np.array(shape)).any())


def _save_tile(dest, m, tr):
    np.save(os.path.join(dest, "P_%d.npy" % m), tr["P"][:, ::2, ::2])
    np.save(os.path.join(dest, "present_%d.npy" % m), tr["present"][::2, ::2])


def tiles_along(guide_surface_dir: str, vol: config.Volume, name: str, step: int = 768, tile: int = 768, wm: int = 200,
                min_cover: float = 0.15, grid: bool = False, surface_level=None, scan_shape=None, log=print) -> list[dict]:
    """Tiles along a guide tifxyz mesh (e.g. a fitted spiral), each starting in the guide's frame (rows along the guide's rows) and
    tracking the sheet nearest its centre. Default: one or two rows along the guide's height, columns every `step` pixels; grid=True
    covers the whole mesh with the same step both ways. Writes tiles/<name>/P_<q>.npy, present_<q>.npy, tiles.json; each entry records
    the normal offset to the guide (quartiles, voxels). A tile is refused if its 31-layer box would leave the scan volume."""
    from scipy.spatial import cKDTree
    dest = config.out_dir("tiles", name)
    G, val, meta = mesh.read_tifxyz(guide_surface_dir)
    G = G.astype(np.float64)
    ns = int(round(1.0 / meta["scale"][0])) if meta.get("scale") else config.NODE_STEP
    n1, n2 = val.shape
    # densified guide (every ns/4 voxels) and its normal, to measure the offset of tracked tiles
    rr, cc = np.meshgrid(np.arange(0, n1 - 1, 0.25), np.arange(0, n2 - 1, 0.25), indexing="ij")
    okd = ndimage.map_coordinates(val.astype(float), [rr, cc], order=1) > 0.999
    Pd = np.stack([ndimage.map_coordinates(a, [rr, cc], order=1) for a in G])
    Nd = np.cross(np.gradient(Pd, axis=1), np.gradient(Pd, axis=2), axis=0)
    Nd /= np.maximum(np.linalg.norm(Nd, axis=0), 1e-9)
    sp, sn = Pd[:, okd].T, Nd[:, okd].T
    tree = cKDTree(sp)
    li = np.flatnonzero(val.mean(1) > 0.5)
    r0, r1 = li[0] * ns, li[-1] * ns
    W = (n2 - 1) * ns
    rows = [r0 + tile // 2, r1 - tile // 2] if r1 - r0 > tile + 100 else [(r0 + r1) // 2]
    cols = list(range(tile // 2, W - 150, step))
    if grid:
        rows = list(range(r0 + tile // 2 - 100, r1 - 150, step))
        cols = list(range(tile // 2 - 100, W - 150, step))
    if surface_level is None:
        surface_level, scan = _surface_level(vol)
        if scan_shape is None:
            scan_shape = remote.Level(scan, 0).shape
    scan_shape = scan_shape or surface_level.shape
    kept = []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            a, b = r / float(ns), c / float(ns)
            ia, ib = int(round(a)), int(round(b))
            if not (2 <= ia < n1 - 2 and 2 <= ib < n2 - 2) or not val[ia - 2:ia + 3, ib - 2:ib + 3].all():
                log("tile (%d, %d): guide undefined around pixel (%d, %d)" % (i, j, r, c))
                continue
            ctr = np.array([ndimage.map_coordinates(g, [[a], [b]], order=1)[0] for g in G])
            fr = make_frame(G[:, ia + 2, ib] - G[:, ia - 2, ib], G[:, ia, ib + 2] - G[:, ia, ib - 2])
            try:
                tr = track(surface_level, tuple(float(v) for v in ctr), size=tile, wm=wm, frame=fr)
            except Exception as exc:
                log("tile (%d, %d): error %r" % (i, j, exc))
                continue
            if tr is None or not _inside(scan_shape, tr) or tr["cover"] < min_cover:
                log("tile (%d, %d): refused (%s)" % (i, j, "cover %.2f" % tr["cover"] if tr else "no sheet at start"))
                continue
            Pt, pt = tr["P"], tr["present"]
            qp = Pt[:, pt].T[::31]
            d, k = tree.query(qp)
            sd = ((qp - sp[k]) * sn[k]).sum(1)
            pres = d < 60
            gap = [float(v) for v in np.percentile(sd[pres], [25, 50, 75])] if pres.sum() > 20 else [float("nan")] * 3
            m = len(kept)
            _save_tile(dest, m, tr)
            kept.append({"ij": [i, j], "pixel": [int(r), int(c)], "center_fit": tr["center"], "cover": tr["cover"], "guide_gap": gap})
            with open(os.path.join(dest, "tiles.json"), "w") as f:
                json.dump(kept, f)
            log("tile (%d, %d) #%d: cover %.2f, normal offset to guide %+.0f voxels (quartiles %+.0f to %+.0f)"
                % (i, j, m, tr["cover"], gap[1], gap[0], gap[2]))
    return kept


def extend_tiles(vol: config.Volume, center_zyx, name: str, max_tiles: int, step: int = 352, radius: int = 4, tile: int = 768,
                 wm: int = 200, min_cover: float = 0.25, surface_level=None, scan_shape=None, log=print) -> list[dict]:
    """Breadth-first chain of overlapping tiles on the same sheet: each neighbour starts on a point of the sheet already tracked by its
    parent, `step` pixels from the parent's centre, in the parent's frame. Writes tiles/<name>/P_<q>.npy, present_<q>.npy, tiles.json."""
    dest = config.out_dir("tiles", name)
    if surface_level is None:
        surface_level, scan = _surface_level(vol)
        if scan_shape is None:
            scan_shape = remote.Level(scan, 0).shape
    scan_shape = scan_shape or surface_level.shape
    H = tile // 2
    done, kept = {}, []
    todo = deque([((0, 0), None, None)])
    while todo and len(kept) < max_tiles:
        (i, j), center, frame = todo.popleft()
        if (i, j) in done:
            continue
        try:
            tr = track(surface_level, tuple(center_zyx) if center is None else center, size=tile, wm=wm, frame=frame)
        except Exception as exc:
            log("error", (i, j), repr(exc))
            done[(i, j)] = None
            continue
        if tr is None or not _inside(scan_shape, tr) or tr["cover"] < min_cover:
            log("refused", (i, j), "cover %.2f" % tr["cover"] if tr else "no sheet at start")
            done[(i, j)] = None
            continue
        done[(i, j)] = True
        _save_tile(dest, len(kept), tr)
        kept.append({"ij": [i, j], "center_fit": tr["center"], "cover": tr["cover"]})
        with open(os.path.join(dest, "tiles.json"), "w") as f:
            json.dump(kept, f)
        log("ok", len(kept), (i, j), "cover %.2f" % tr["cover"])
        pr = tr["present"]
        dist, ind = ndimage.distance_transform_edt(~pr, return_indices=True)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (i + di, j + dj)
            if nb in done or max(abs(nb[0]), abs(nb[1])) > radius:
                continue
            a, b = H + di * step, H + dj * step
            if dist[a, b] > 40:                # the tracked sheet does not reach that far
                continue
            a2, b2 = ind[:, a, b]
            todo.append((nb, tuple(float(v) for v in tr["P"][:, a2, b2]), (tr["e1"], tr["e2"], tr["normal"])))
    return kept
