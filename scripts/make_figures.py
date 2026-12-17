"""Figures of the README, from public data only.

  python scripts/make_figures.py e1 <label> <tile dir> <guide meta.json> <official reading tif> <out.jpg> [--um 8.64]
      our tiles placed on a winner's line: official reading / ours, inked direction / ours, witness (same levels)
  python scripts/make_figures.py w035 <surface dir> <reading A> <reading B> <official tifxyz> <official prediction> <out.jpg>
      known ink reported on our grid / our reading, inked direction / witness
  python scripts/make_figures.py witness <out.jpg> <label> <reading A> <reading B> [<label> <A> <B> ...]
      each reading in both directions, stretched with the same levels (percentiles of the inked direction)
  python scripts/make_figures.py threshold <reading tif> <out.jpg> [--um 9.362]
      raw output stretched between percentiles 1 and 99.9, then what survives thresholds 127 and 190
  python scripts/make_figures.py contrast <ct.zarr> <reading tif> <out.jpg> [--um 9.362] [--thr 190]
      shapes outlined by their scan-density grade (green > -2 %, orange -2 to -5 %, red < -5 %)
"""
import argparse
import json
import os
import sys

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flfn import evaluate, viz                     # noqa: E402
from flfn.controls import scan_contrast            # noqa: E402

T = 768


def levels(x, lo=60, hi=210):
    return (np.clip((x.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def scale_bar(im: Image.Image, um: float, mm: float = 5, size: int = 28):
    dr = ImageDraw.Draw(im)
    n = int(round(mm * 1000 / um))
    W, H = im.size
    dr.line([W - 30 - n, H - 14, W - 30, H - 14], fill=255, width=5)
    dr.text((W - 30 - n, H - 50), "%g mm" % mm, fill=255, font=viz.font(size))
    return im


def rows_board(rows, titles, gap=6, band=46, size=28):
    """rows: list of lists of same-height uint8 images."""
    widths = [sum(x.shape[1] for x in r) + gap * (len(r) - 1) for r in rows]
    h = rows[0][0].shape[0]
    im = Image.new("L", (max(widths), len(rows) * (h + band)), 0)
    dr = ImageDraw.Draw(im)
    f = viz.font(size)
    for i, (r, t) in enumerate(zip(rows, titles)):
        dr.text((8, i * (h + band) + 8), t, fill=255, font=f)
        x0 = 0
        for x in r:
            im.paste(Image.fromarray(x), (x0, i * (h + band) + band - 4))
            x0 += x.shape[1] + gap
    return im


def fig_e1(a):
    off = tifffile.imread(a.official)
    meta = json.load(open(os.path.join(a.tiles, "grand.json")))
    A = tifffile.imread(os.path.join(a.tiles, "rt.tif"))
    B = tifffile.imread(os.path.join(a.tiles, "rt_reverse.tif"))
    gm = json.load(open(a.guide, encoding="utf-8"))
    dr_, dc_ = gm.get("offset_px", gm.get("decalage_px"))
    fen = []
    for q, k in enumerate(meta):
        r, c = k["pixel"]
        y0, x0 = r + dr_ - T // 2, c + dc_ - T // 2
        o = np.zeros((T, T), off.dtype)
        ya, yb, xa, xb = max(y0, 0), min(y0 + T, off.shape[0]), max(x0, 0), min(x0 + T, off.shape[1])
        o[ya - y0:yb - y0, xa - x0:xb - x0] = off[ya:yb, xa:xb]
        ta, tb = A[:, q * T:(q + 1) * T], B[:, q * T:(q + 1) * T]
        res = {(s, mi): evaluate.similarity(o, x[:, ::-1] if mi else x, mirror=False) for s, x in (("A", ta), ("B", tb)) for mi in (0, 1)}
        best = max(res, key=res.get)
        fen.append((o, ta, tb, best, res[best]))
        print("tile %d: similarity to the official reading %.2f (direction %s%s)" % (q, res[best], best[0], ", mirrored" if best[1] else ""))
    se = max("AB", key=lambda s: sum(1 for f in fen if f[3][0] == s))
    mi = max((0, 1), key=lambda m: sum(1 for f in fen if f[3][1] == m))
    fix = (lambda x: x[:, ::-1]) if mi else (lambda x: x)
    order = list(range(len(fen)))[::-1] if mi else list(range(len(fen)))
    rows = [[levels(fen[i][0]) for i in range(len(fen))],
            [levels(fix(fen[i][2] if se == "B" else fen[i][1])) for i in order],
            [levels(fix(fen[i][1] if se == "B" else fen[i][2])) for i in order]]
    titles = ["%s: official reader-v3 reading on the winner's mesh" % a.label,
              "this chain at the same place (our own sheet tracking, reader-v3 with mirror TTA), inked direction",
              "this chain, reverse direction (witness)"]
    scale_bar(rows_board(rows, titles), a.um).save(a.out, quality=88)
    print(a.out)


def fig_w035(a):
    P = np.load(os.path.join(a.surface, "P.npy"))
    pr = np.load(os.path.join(a.surface, "present.npy")).astype(bool)
    ref, good, near = evaluate.reference_on_grid(a.official_mesh, tifffile.imread(a.official_pred), P, pr)
    h, w = good.shape
    RA = evaluate.half_grid(tifffile.imread(a.reading_a), (h, w))
    RB = evaluate.half_grid(tifffile.imread(a.reading_b), (h, w))
    rr = np.where(good, ref, 0)
    show = lambda x: viz.stretch(np.where(good, x, 0), mask=good)
    im = rows_board([[show(rr), show(RA), show(RB)]],
                    ["w035 (PHerc. 0139): official prediction on our grid | this package, inked direction | witness"], size=24)
    scale_bar(im, 2 * 9.362).save(a.out, quality=88)
    for lab, R in (("A", RA), ("B", RB)):
        print("direction %s: r = %.3f" % (lab, np.corrcoef(ndimage.gaussian_filter(R.astype(np.float32), 2)[good], ndimage.gaussian_filter(rr.astype(np.float32), 2)[good])[0, 1]))
    print(a.out)


def fig_witness(a):
    rows, titles = [], []
    trip = a.items
    hmax = 900
    for k in range(0, len(trip), 3):
        lab, fa, fb = trip[k:k + 3]
        A, B = tifffile.imread(fa), tifffile.imread(fb)
        m = A > 0
        lo, hi = np.percentile(A[m], [1, 99.9])
        f = max(A.shape[0] / hmax, 1)
        sm = lambda x: np.asarray(Image.fromarray(levels(x, lo, hi)).resize((int(x.shape[1] / f), int(x.shape[0] / f)), Image.LANCZOS))
        mA, mB = 100 * (A[m] > 127).mean(), 100 * (B[m] > 127).mean()
        rows.append([sm(A), sm(B)])
        titles.append("%s: direction A (%.1f %% > 127) | direction B (%.1f %% > 127)" % (lab, mA, mB))
    h = min(r[0].shape[0] for r in rows)
    rows = [[x[:h] for x in r] for r in rows]
    rows_board(rows, titles, size=24).save(a.out, quality=88)
    print(a.out)


def fig_threshold(a):
    R = tifffile.imread(a.reading).astype(np.float32)
    m = R > 0
    s = viz.stretch(R, mask=m)
    t127 = ((R > 127) * 255).astype(np.uint8)
    t190 = ((R > 190) * 255).astype(np.uint8)
    f = max(R.shape[0] / 900, 1)
    sm = lambda x: np.asarray(Image.fromarray(x).resize((int(x.shape[1] / f), int(x.shape[0] / f)), Image.LANCZOS))
    p = lambda t: 100 * (R[m] > t).mean()
    im = rows_board([[sm(s), sm(t127), sm(t190)]],
                    ["raw output, percentiles 1-99.9 | > 127 (%.1f %%) | > 190 (%.1f %%)" % (p(127), p(190))], size=24)
    scale_bar(im, a.um * f).save(a.out, quality=88)
    print(a.out)


def fig_contrast(a):
    reading = tifffile.imread(a.reading)
    labels, res = scan_contrast.shape_contrasts(a.ct, reading, a.thr, a.um)
    print(scan_contrast.summarize(res))
    scan_contrast.outline_figure(reading, labels, res, a.out, mirror=False)
    print(a.out)


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("e1"); [p.add_argument(x) for x in ("label", "tiles", "guide", "official", "out")]; p.add_argument("--um", type=float, default=8.64)
p = sp.add_parser("w035"); [p.add_argument(x) for x in ("surface", "reading_a", "reading_b", "official_mesh", "official_pred", "out")]
p = sp.add_parser("witness"); p.add_argument("out"); p.add_argument("items", nargs="+")
p = sp.add_parser("threshold"); p.add_argument("reading"); p.add_argument("out"); p.add_argument("--um", type=float, default=9.362)
p = sp.add_parser("contrast"); [p.add_argument(x) for x in ("ct", "reading", "out")]; p.add_argument("--um", type=float, default=9.362); p.add_argument("--thr", type=float, default=190)
a = ap.parse_args()
dict(e1=fig_e1, w035=fig_w035, witness=fig_witness, threshold=fig_threshold, contrast=fig_contrast)[a.cmd](a)
