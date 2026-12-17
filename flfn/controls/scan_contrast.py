"""Scan density under the read shapes, compared with the surrounding papyrus (a model-free control).

For each connected shape of a reading (above a threshold, at least 0.25 mm2): mean scan level in the shape and in its ring of neighbouring
papyrus (20 to 60 px around, away from any reading above threshold - 40), over the layers within +-8 of the surface; relative difference
in %. Grades: green above -2 % (as under real ink), orange -2 to -5 %, red below (less dense material: crack, detachment). Also the share of
the shape lying on a "void" (darker than the 5th percentile of the surface papyrus, layers +-3), and the depth profile under the strokes.

Public data (measured 16 December 2026, Argus V3 at threshold 190; median shape - ring difference, share of the read area above -2 %):
  - PHerc. 846B, prize-winning writing: +0.1 %, 76 %; its witness direction: -2.4 %, 54 %;
  - three published segments of PHerc. 0800 (false positives), directions A / B: +5.5 / +4.4 % (100 / 97 %), -0.4 / +2.2 % (81 / 80 %),
    +1.6 / +4.6 % (100 / 97 %); one segment of PHerc. 1203: +3.7 / +0.8 % (97 / 96 %).
  It did NOT separate known ink from the public false positives: these lie on papyrus denser than their surroundings. The control only
  flags shapes on less dense material (cracks, detachments).
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from flfn import viz


def open_ct(ct):
    """A render volume (layers, H, W): an array, or the path of a ct.zarr group (array "0")."""
    if isinstance(ct, (str, os.PathLike)):
        import zarr
        return zarr.open_group(str(ct), mode="r")["0"]
    return ct


def surface_scan(ct, half: int = 8, band: int = 1024) -> np.ndarray:
    """Mean of the layers within +-half of the middle layer (the 17 layers Argus V3 reads), read in row bands. -> float32 (H, W)."""
    V = open_ct(ct)
    M = V.shape[0] // 2
    out = np.zeros(V.shape[1:], np.float32)
    for a in range(0, V.shape[1], band):
        out[a:a + band] = np.asarray(V[M - half:M + half + 1, a:a + band]).astype(np.float32).mean(0)
    return out


def grade(pct: float | None) -> str:
    """green (> -2 %), orange (-2 to -5 %), red (<= -5 %), or none."""
    if pct is None or not np.isfinite(pct):
        return "none"
    return "green" if pct > -2 else ("orange" if pct > -5 else "red")


def ring_contrast(scan: np.ndarray, shape: np.ndarray, excluded: np.ndarray, ok: np.ndarray, ring: int = 60, min_ring: int = 500) -> float | None:
    """Relative difference (%) between the mean scan in `shape` and in its ring (dilation by `ring` px, minus `excluded`, inside `ok`).
    All arrays are the same window. None when the ring has fewer than `min_ring` pixels."""
    c = ndimage.binary_dilation(shape, iterations=ring) & ~excluded & ok
    if c.sum() < min_ring:
        return None
    ref = scan[c].mean()
    return float(100 * (scan[shape].mean() - ref) / ref)


def label_shapes(reading: np.ndarray, ok: np.ndarray, thr: float, um: float, min_mm2: float = 0.25):
    """Connected components of (reading > thr) & ok, keeping those of at least min_mm2. -> (labels, list of (label, slices))."""
    lab, _ = ndimage.label((reading > thr) & ok)
    mini = min_mm2 * 1e6 / um ** 2
    keep = []
    for i, o in enumerate(ndimage.find_objects(lab), 1):
        if o is None:
            continue
        if (lab[o] == i).sum() < mini:
            lab[o][lab[o] == i] = 0
            continue
        keep.append((i, o))
    return lab, keep


def shape_contrasts(ct, reading: np.ndarray, thr: float, um: float, min_mm2: float = 0.25, margin: int = 70, ring: int = 60,
                    exclude: int = 20, exclude_drop: float = 40, min_ring: int = 500, half: int = 8, void_half: int = 3,
                    void_pct: float = 5) -> tuple[np.ndarray, list[dict]]:
    """Per-shape scan contrast of one reading on its render `ct` (layers, H, W; middle layer = surface).

    -> (labels, list of dict(label, box [r0, r1, c0, c1], mm2, scan_pct, grade, void_pct, ring_void_pct, center)). Shapes whose ring is too
    small are left out, as in the original measurement."""
    V = np.asarray(open_ct(ct)).astype(np.float32)
    L = np.asarray(reading).astype(np.float32)
    h, w = min(V.shape[1], L.shape[0]), min(V.shape[2], L.shape[1])
    V, L = V[:, :h, :w], L[:h, :w]
    M = V.shape[0] // 2
    ok = (V[M] > 0) & (L > 0)
    S = V[M - half:M + half + 1].mean(0)
    S3 = V[M - void_half:M + void_half + 1].mean(0)
    del V
    void = S3 < np.percentile(S3[ok], void_pct)
    excl = ndimage.binary_dilation(L > thr - exclude_drop, iterations=exclude)
    lab, keep = label_shapes(L, ok, thr, um, min_mm2)
    res = []
    for i, o in keep:
        y0, y1, x0, x1 = max(o[0].start - margin, 0), min(o[0].stop + margin, h), max(o[1].start - margin, 0), min(o[1].stop + margin, w)
        f = lab[y0:y1, x0:x1] == i
        e = ring_contrast(S[y0:y1, x0:x1], f, excl[y0:y1, x0:x1], ok[y0:y1, x0:x1], ring, min_ring)
        if e is None:
            continue
        c = ndimage.binary_dilation(f, iterations=ring) & ~excl[y0:y1, x0:x1] & ok[y0:y1, x0:x1]
        vw = void[y0:y1, x0:x1]
        res.append(dict(label=i, box=[o[0].start, o[0].stop, o[1].start, o[1].stop], mm2=float(f.sum() * um ** 2 / 1e6), scan_pct=e, grade=grade(e),
                        void_pct=float(100 * vw[f].mean()), ring_void_pct=float(100 * vw[c].mean()),
                        center=((o[0].start + o[0].stop) // 2, (o[1].start + o[1].stop) // 2)))
    return lab, res


def summarize(results: list[dict]) -> dict:
    """Median, quartiles and area-weighted mean of the contrasts; number and area share of green / orange / red shapes; void shares."""
    if not results:
        return dict(n=0)
    e = np.array([r["scan_pct"] for r in results])
    a = np.array([r["mm2"] for r in results])
    v = np.array([r["void_pct"] for r in results])
    vc = np.array([r["ring_void_pct"] for r in results])
    out = dict(n=len(results), median=float(np.median(e)), q25=float(np.percentile(e, 25)), q75=float(np.percentile(e, 75)),
               weighted=float((e * a).sum() / a.sum()), void_pct=float((v * a).sum() / a.sum()), ring_void_pct=float((vc * a).sum() / a.sum()))
    for g, sel in (("green", e > -2), ("orange", (e <= -2) & (e > -5)), ("red", e <= -5)):
        out[g] = int(sel.sum())
        out[g + "_area_pct"] = float(100 * a[sel].sum() / a.sum())
    return out


def outline_figure(reading: np.ndarray, labels: np.ndarray, results: list[dict], path: str, mirror: bool = True) -> str:
    """Reading in gray with each shape outlined in its grade colour and its contrast written on it. Mirrored left-right when `mirror`."""
    L = np.asarray(reading).astype(np.float32)[:labels.shape[0], :labels.shape[1]]
    h, w = labels.shape
    g = (np.clip((L - 45) / 190, 0, 1) * 150).astype(np.uint8)
    img = np.stack([g] * 3, -1)
    col = dict(green=(60, 230, 60), orange=(255, 170, 0), red=(255, 50, 50))
    for r in results:
        f = labels == r["label"]
        img[ndimage.binary_dilation(f, iterations=3) & ~f] = col[r["grade"]]
    im = Image.fromarray(img[:, ::-1] if mirror else img)
    dr = ImageDraw.Draw(im)
    ft = viz.font(26)
    for r in results:
        y, x = r["center"]
        xx = (w - 1 - x) if mirror else x
        dr.text((xx - 20, y - 14), "%+.0f" % r["scan_pct"], fill=(255, 255, 255), font=ft)
    im.save(path, quality=92)
    return path


def depth_profile(ct, reading: np.ndarray, thr: float, block: int = 256, min_px: int = 800, ring: int = 60, exclude: int = 20,
                  exclude_drop: float = 40) -> dict:
    """Mean scan profile along the depth under the strokes (reading > thr) and on the neighbouring papyrus ring, per layer.

    -> dict(strokes, ring (per-layer means), diff, block_mean, block_se (per-layer, over blocks of `block` px with at least `min_px` of
    each; NaN when fewer than 3 blocks), n_blocks, rel_pct (mean relative difference over all layers, % of the ring level),
    strokes_pct, ring_pct (shares of the surface))."""
    V = np.asarray(open_ct(ct)).astype(np.float32)
    L = np.asarray(reading).astype(np.float32)
    h, w = min(V.shape[1], L.shape[0]), min(V.shape[2], L.shape[1])
    V, L = V[:, :h, :w], L[:h, :w]
    M = V.shape[0] // 2
    ok = (V[M] > 0) & (L > 0)
    tr = (L > thr) & ok
    vois = ndimage.binary_dilation(tr, iterations=ring) & ~ndimage.binary_dilation(L > thr - exclude_drop, iterations=exclude) & ok
    pt, pv = V[:, tr].mean(1), V[:, vois].mean(1)
    blocks = []
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            a, b = tr[y:y + block, x:x + block], vois[y:y + block, x:x + block]
            if a.sum() > min_px and b.sum() > min_px:
                sub = V[:, y:y + block, x:x + block]
                blocks.append(sub[:, a].mean(1) - sub[:, b].mean(1))
    blocks = np.array(blocks)
    if len(blocks) > 2:
        bm, se = blocks.mean(0), blocks.std(0) / np.sqrt(len(blocks))
    else:
        bm = se = np.full(V.shape[0], np.nan)
    return dict(strokes=pt, ring=pv, diff=pt - pv, block_mean=bm, block_se=se, n_blocks=len(blocks), rel_pct=float(100 * (pt - pv).mean() / pv.mean()),
                strokes_pct=float(100 * tr.sum() / ok.sum()), ring_pct=float(100 * vois.sum() / ok.sum()))


def section_board(ct, reading: np.ndarray, thr: float, um: float, window: tuple[int, int, int, int], path: str, mirror: bool = True,
                  band_rows: int = 40, depth_zoom: int = 8) -> str:
    """Board on a window (r0, r1, c0, c1 of the unflipped image): scan at the surface (3 layers), the same with the stroke contours, the
    reading, then a depth section along the row band where the reading marks most (layers enlarged `depth_zoom` times)."""
    V = open_ct(ct)
    y0, y1, x0, x1 = window
    s_ = slice(None, None, -1) if mirror else slice(None)
    v = np.asarray(V[:, y0:y1, x0:x1]).astype(np.float32)[:, :, s_]
    M = v.shape[0] // 2
    l = np.asarray(reading)[y0:y1, x0:x1].astype(np.float32)[:, s_]
    t = l > thr
    s = v[M - 1:M + 2].mean(0)
    lo, hi = np.percentile(s[s > 0], [2, 99.5])
    s8 = (np.clip((s - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    cont = t & ~ndimage.binary_erosion(t, iterations=2)
    a = Image.fromarray(s8).convert("RGB")
    b = np.stack([s8] * 3, -1)
    b[cont] = (255, 220, 0)
    b = Image.fromarray(b)
    c = Image.fromarray((np.clip((l - 45) / 190, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    r = int(np.argmax(ndimage.uniform_filter1d(t.sum(1).astype(float), band_rows)))
    r = min(max(r, 3), t.shape[0] - 4)
    cp = v[:, r - 3:r + 4, :].mean(1)
    cp8 = (np.clip((cp - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    cpi = Image.fromarray(cp8).resize((cp8.shape[1], cp8.shape[0] * depth_zoom), Image.BICUBIC).convert("RGB")
    strip = np.zeros((14, t.shape[1], 3), np.uint8)
    strip[:, t[r - 3:r + 4].any(0)] = (255, 220, 0)
    W_, H_ = a.width, a.height
    out = Image.new("RGB", (W_, 3 * (H_ + 40) + cpi.height + 14 + 90), (0, 0, 0))
    dr = ImageDraw.Draw(out)
    f = viz.font(24)
    for i, (ti, im) in enumerate((("scan at the sheet surface (no model)", a), ("same, read strokes outlined in yellow", b), ("the reading", c))):
        dr.text((8, i * (H_ + 40) + 6), ti, fill=(255, 255, 255), font=f)
        out.paste(im, (0, i * (H_ + 40) + 36))
        if i == 1:
            yy = i * (H_ + 40) + 36 + r
            dr.line([0, yy, 30, yy], fill=(0, 255, 255), width=3)
            dr.line([W_ - 30, yy, W_, yy], fill=(0, 255, 255), width=3)
    yb = 3 * (H_ + 40)
    dr.text((8, yb + 6), "depth section along the row marked by the blue ticks (%d layers, x%d; yellow: where the reading marks)" % (v.shape[0], depth_zoom),
            fill=(255, 255, 255), font=f)
    out.paste(Image.fromarray(strip), (0, yb + 36))
    out.paste(cpi, (0, yb + 50))
    n = int(round(5000 / um))
    dr.line([W_ - 30 - n, out.height - 14, W_ - 30, out.height - 14], fill=(255, 255, 255), width=5)
    dr.text((W_ - 30 - n, out.height - 44), "5 mm", fill=(255, 255, 255), font=f)
    out.save(path, quality=92)
    return path
