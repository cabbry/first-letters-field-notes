"""Fine cross-sections of the scan (full resolution) perpendicular to a sheet, with the traces of traced surfaces.

Which surface follows a visible sheet, and is the papyrus a regular stack there? Two sections through a point: one along e2 (the winding),
one along e1 (the axis), both with the normal upwards; each is the mean of three neighbouring slices, enlarged twice. Only the scan chunks
the slices cross are read (`flfn.sampling.read_points`); nothing is cached beyond the reader's own cache. `count_only` reports the number
of chunks and megabytes to read without downloading anything: use it to announce a series before running it.

Regularity index, measured in the band within +-40 voxels of the trace of the first surface:
  - coherence: sharpness of the local scan orientation (structure tensor smoothed over 10 voxels; 1 = parallel sheets, 0 = no direction);
  - orientation deviation: median angle between the scan sheets and the trace (0 = the surface runs along the sheets);
  - void: share of the band darker than the void / papyrus threshold (Otsu on the section).

Public data (measured 16 December 2026; coherence and deviation along the winding / along the axis):
  - PHerc. 846B, prize-winning ink: coherence 0.54 / 0.68, deviation 5 / 3 degrees, void 38 %;
  - PHerc. 306B and 343 prize segments (29 November 2026): coherence 0.66 to 0.80, deviation 3 to 8 degrees;
  - false positives: PHerc. 0800 segments 0.50 / 0.62, 4 / 5 degrees, void 28 to 32 %, and 0.57 / 0.64, 6 / 6 degrees, void 39 to 40 %;
    PHerc. 1203 segment 0.54 / 0.44, 6 / 7 degrees, void 22 to 31 %;
  - a PHerc. 0813 render that no witness flags: 0.78 / 0.76, 5 / 6 degrees, void 47 %, the most regular of all.
  It did NOT separate known ink from the public false positives: the prize ink of 846B falls among them. 694 MB were read for these sections.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from flfn import config, viz

COLOURS = [(255, 230, 0), (255, 60, 60), (60, 255, 60), (255, 0, 255), (0, 220, 255)]


def slice_points(c0, b, a, n, us, vs, ws) -> np.ndarray:
    """Points c0 + u b + v a + w n -> float32 (3, U, V, W) in (z, y, x)."""
    uu, vv, ww = np.meshgrid(us, vs, ws, indexing="ij")
    c0, b, a, n = (np.asarray(x, np.float32)[:, None, None, None] for x in (c0, b, a, n))
    return (c0 + b * uu + a * vv + n * ww).astype(np.float32)


def read_slice(level, c0, b, a, n, us, vs, ws, count_only: bool = False) -> tuple[np.ndarray | None, int]:
    """Trilinear values at `slice_points`, reading only the chunks crossed. -> (array (U, V, W) or None if count_only, number of chunks)."""
    from flfn.sampling import read_points
    return read_points(level, slice_points(c0, b, a, n, us, vs, ws), count_only=count_only)


def load_grid(spec: str) -> tuple[str, np.ndarray, np.ndarray]:
    """A traced grid -> (name, P (3, h, w), present (h, w)).

    spec: a P_<q>.npy path (present_<q>.npy beside it); "<tile folder>:<q>" (folder path, or name under <DATA>/tiles); a surface folder
    with P.npy and present.npy; or a surface name under <DATA>/surfaces."""
    if spec.lower().endswith(".npy"):
        d, f = os.path.split(spec)
        return os.path.splitext(f)[0], np.load(spec), np.load(os.path.join(d, f.replace("P_", "present_"))).astype(bool)
    head, _, q = spec.rpartition(":")
    if head and q.isdigit():
        d = head if os.path.isdir(head) else os.path.join(config.DATA, "tiles", head)
        return "%s tile %s" % (os.path.basename(head.rstrip("/\\")), q), np.load(os.path.join(d, "P_%s.npy" % q)), np.load(os.path.join(d, "present_%s.npy" % q)).astype(bool)
    d = spec if os.path.isdir(spec) else os.path.join(config.DATA, "surfaces", spec)
    return os.path.basename(spec.rstrip("/\\")), np.load(os.path.join(d, "P.npy")), np.load(os.path.join(d, "present.npy")).astype(bool)


def frame_from_grid(P: np.ndarray, present: np.ndarray, erosion: int = 12, step: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point and (unnormalised) row / column directions at the present node nearest the grid centre, at least `erosion` nodes inside."""
    h, w = present.shape
    ii = np.argwhere(ndimage.binary_erosion(present, iterations=erosion))
    if not len(ii):
        raise ValueError("surface too small to take a frame on it")
    i, j = ii[np.argmin(((ii - [h // 2, w // 2]) ** 2).sum(1))]
    return P[:, i, j], P[:, i + step, j] - P[:, i - step, j], P[:, i, j + step] - P[:, i, j - step]


def orthonormal_frame(e1, e2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalise e1, orthogonalise e2 against it, n = e1 x e2. -> float32 (e1, e2, n)."""
    e1 = np.asarray(e1, np.float64) / np.linalg.norm(e1)
    e2 = np.asarray(e2, np.float64) - (np.asarray(e2, np.float64) @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return e1.astype(np.float32), e2.astype(np.float32), np.cross(e1, e2).astype(np.float32)


def segment_point(tifxyz_dir: str, row: float, col: float, upsample: int = 4, out: str | None = None) -> dict:
    """Point and frame of a tifxyz segment at a full-resolution reading pixel (row, col).

    e1 = the mesh direction closest to the scan z axis (the scroll axis), e2 = the other one, orthogonalised. The nodes are also upsampled
    `upsample` times (bilinear) to serve as a trace; with `out`, written there as P_0.npy / present_0.npy.
    -> dict(point (z, y, x), e1, e2, node (i, j), present (bool), P, present_grid)."""
    from flfn.mesh import read_tifxyz
    P, _, meta = read_tifxyz(tifxyz_dir)
    P = P.astype(np.float64)
    ok = P[0] > 0
    sc = meta["scale"][0]
    Pu = np.stack([ndimage.zoom(c, upsample, order=1) for c in P])
    oku = ndimage.zoom(ok.astype(np.float32), upsample, order=1) > 0.99
    if out:
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "P_0.npy"), Pu.astype(np.float32))
        np.save(os.path.join(out, "present_0.npy"), oku)
    r, c = row * sc, col * sc
    pt = np.array([ndimage.map_coordinates(v, [[r], [c]], order=1)[0] for v in P])
    i, j = int(round(r)), int(round(c))
    dr = P[:, i + 1, j] - P[:, i - 1, j]
    dc = P[:, i, j + 1] - P[:, i, j - 1]
    dr, dc = dr / np.linalg.norm(dr), dc / np.linalg.norm(dc)
    e1, e2 = (dr, dc) if abs(dr[0]) >= abs(dc[0]) else (dc, dr)
    e2 = e2 - (e2 @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return dict(point=pt, e1=e1, e2=e2, node=(i, j), present=bool(ok[i, j]), P=Pu.astype(np.float32), present_grid=oku)


def otsu(x: np.ndarray, bins: int = 128) -> float:
    """Otsu threshold of the values of x."""
    hi, ed = np.histogram(x, bins)
    p = hi / hi.sum()
    c = (ed[:-1] + ed[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * c)
    v = (m0[-1] * w0 - m0) ** 2 / np.maximum(w0 * (1 - w0), 1e-9)
    return float(c[np.argmax(v)])


def regularity(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, half_width: int, um: float, band: int = 40, sigma: float = 10,
               smooth_trace: float = 6, min_trace: int = 40, min_papyrus: int = 500) -> dict | None:
    """Regularity index of a section `img` (depth, width) around the trace of a surface (section pixel columns xs, rows ys).

    -> dict(coherence, deviation_deg, void_pct, trace_mm), or None when the trace or the papyrus in the band is too small."""
    yy = np.full(2 * half_width + 1, np.nan)
    xi_ = np.round(xs).astype(int)
    for x in np.unique(xi_):
        yy[x] = np.median(ys[xi_ == x])
    okx = np.isfinite(yy)
    xi = np.flatnonzero(okx)
    okx = ndimage.binary_dilation(okx, iterations=2)          # the grid is at half resolution: one column in two
    if len(xi) <= min_trace:
        return None
    yl = ndimage.gaussian_filter1d(np.interp(np.arange(2 * half_width + 1), xi, yy[xi]), smooth_trace)
    slope = np.degrees(np.arctan(np.gradient(yl)))
    f = ndimage.gaussian_filter(img, 1.5)
    gy, gx = np.gradient(f)
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, sigma) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    ang = np.degrees(0.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90    # sheet direction (perpendicular to the gradient), degrees in the image
    Y, X = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    inband = (np.abs(Y - yl[None, :]) <= band) & okx[None, :] & (X >= xi[0]) & (X <= xi[-1])
    dlt = np.abs((ang - slope[None, :] + 90) % 180 - 90)
    void = img < otsu(img)
    pap = inband & ~void
    if pap.sum() <= min_papyrus:
        return None
    return dict(coherence=float(np.median(coh[pap])), deviation_deg=float(np.median(dlt[pap])), void_pct=float(100 * void[inband].mean()),
                trace_mm=float(okx.sum() * um / 1000))


def cross_sections(level, c0, e1, e2, half_width: int, half_depth: int, um: float, surfaces=(), prefix: str = "section",
                   out: str | None = None, count_only: bool = False, zoom: int = 2, thickness=(-1.0, 0.0, 1.0)) -> dict:
    """Two fine sections through c0 (along e2 and along e1, normal upwards) with the traces of `surfaces`.

    level: a scan level (`flfn.remote.Level`); surfaces: list of (name, P, present) grids, the first one gives the regularity index;
    um: voxel size (for the scale bar and trace length); out: output folder (default <DATA>/cross_sections); count_only: only count.
    -> dict(point, chunks, mbytes, sections: {"e2"|"e1": dict(file, regularity, points per surface)})."""
    e1, e2, n = orthonormal_frame(e1, e2)
    c0 = np.asarray(c0, np.float32)
    ls = np.arange(-half_width, half_width + 1, dtype=np.float32)
    ws = np.arange(-half_depth, half_depth + 1, dtype=np.float32)
    tr3 = np.asarray(thickness, np.float32)
    nchunks = sum(read_slice(level, c0, b, a, n, tr3, ls, ws, count_only=True)[1] for a, b in ((e2, e1), (e1, e2)))
    mb = nchunks * float(np.prod(level.chunks)) * np.dtype(level.dtype).itemsize / 2 ** 20
    res = dict(point=c0.tolist(), chunks=int(nchunks), mbytes=mb, sections={})
    print("%s: point (%.1f, %.1f, %.1f) | to read: %d chunks, %.0f MB at most" % (prefix, *c0, nchunks, mb), flush=True)
    if count_only:
        return res
    out = out or config.out_dir("cross_sections")
    os.makedirs(out, exist_ok=True)
    pts = [(nm, P[:, m].T) for nm, P, m in surfaces]
    font = viz.font(20)
    for name, a, b in (("e2", e2, e1), ("e1", e1, e2)):          # a: section direction; b: slice thickness direction
        img = read_slice(level, c0, b, a, n, tr3, ls, ws)[0].mean(0).T[::-1]     # (depth, width), normal upwards
        lo, hi = np.percentile(img, [1, 99.5])
        g = (np.clip((img - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(g).resize((g.shape[1] * zoom, g.shape[0] * zoom), Image.BICUBIC).convert("RGB")
        dr = ImageDraw.Draw(im)
        legend, reg = [], None
        for k, (ns, q) in enumerate(pts):
            r = q - c0
            s = np.abs(r @ b) < 1.5
            pa, pn = r[s] @ a, r[s] @ n
            s2 = (np.abs(pa) <= half_width) & (np.abs(pn) <= half_depth)
            col = COLOURS[k % len(COLOURS)]
            for x, y in zip((pa[s2] + half_width) * zoom, (half_depth - pn[s2]) * zoom):
                dr.point((x, y), fill=col)
                dr.point((x + 1, y), fill=col)
            legend.append((ns, col, int(s2.sum())))
            if k == 0 and s2.sum() > 40:
                reg = regularity(img, pa[s2] + half_width, half_depth - pn[s2], half_width, um)
        for k, (ns, col, nb) in enumerate(legend):
            dr.text((8, 6 + 24 * k), "%s (%d points)" % (ns, nb), fill=col, font=font)
        txt = ("coherence %.2f, orientation deviation %.0f deg, void %.0f %%, trace over %.1f mm"
               % (reg["coherence"], reg["deviation_deg"], reg["void_pct"], reg["trace_mm"])) if reg else ""
        if txt:
            dr.text((8, im.height - 30), txt, fill=(255, 255, 255), font=font)
        x0 = half_width * zoom
        dr.line([x0, 0, x0, 14], fill=(255, 255, 255), width=1)
        dr.line([x0, im.height - 14, x0, im.height], fill=(255, 255, 255), width=1)
        n1 = int(round(1000 / um)) * zoom
        y = im.height - 12
        dr.line([im.width - 20 - n1, y, im.width - 20, y], fill=(255, 255, 255), width=3)
        dr.text((im.width - 20 - n1, y - 26), "1 mm", fill=(255, 255, 255), font=font)
        f = os.path.join(out, "%s_%s.jpg" % (prefix, name))
        im.save(f, quality=93)
        print("   %s | %s" % (os.path.basename(f), txt or "no trace of the first surface"), flush=True)
        res["sections"][name] = dict(file=f, regularity=reg, points={ns: nb for ns, _, nb in legend})
    return res
