"""Triage of one ink reading: is it worth a human look as a First Letters candidate?

    python -m flfn triage <reading A> <reading B> --um <micrometres per pixel> --model argus-v3|reader-v3 [--ct <render ct.zarr>]
                          [--board triage.jpg] [--json out.json]

Input: one surface read by one model in both directions (A along the normal, B in reverse; any model, any renderer: villa's inference with
`--direction both` writes exactly this pair). Output: a verdict, the numbers behind it, and optionally a board to look at.

The verdict combines the two checks that held on public data (see the README, section 3):
  1. the witness: the reverse direction of the same render. When it marks nearly as much as the inked direction (ratio below
     `MIN_RATIO`), what the model sees is not ink on one face of the sheet -> "reject";
  2. the strict count: letter-size shapes (1.5-4.5 mm long, 1-8 mm2) marked less than 20 % by the witness (and, with --ct, on papyrus of
     normal density), above a threshold that depends on the model (`SHAPE_THRESHOLD`: reader-v3 outputs are darker, and 190 erases its
     letters). The best 20 x 20 mm square must hold at least `CANDIDATE` of them (the First Letters prize asks for 10 letters in
     4 cm2) -> "candidate"; `BORDERLINE` to CANDIDATE - 1 -> "borderline"; fewer -> "below the count".

Calibration (16 and 17 December 2026; numbers in `CALIBRATION`). Real ink: the PHerc. 846B prize window holds 16 strict shapes in its best
4 cm2 square with Argus V3 at 190 and 13 with reader-v3 at 127; the whole published w035 segment (PHerc. 0139, 22 cm2, reader-v3 at 127,
no scan control) holds 18. Public false positives: none of 28 published PHerc. 0800 and 1203 segments (0.4 to 15 cm2 each) holds more
than 6 (Argus V3) or 7 (reader-v3); nor do PHerc. 0813 and 0358 renders. These are the data the rule was tuned on: the gap is real but it is
not an independent test. The witness ratio alone does NOT separate segment by segment: three of these false positives have a ratio of 4.5
to 6.2, while our w035 render has 1.95 with Argus V3. It is a rejection rule, not evidence.

What a "candidate" is not: a reading. A PHerc. 0813 render passes the witness without any writing visible. The triage sorts what deserves a
papyrologist's time; it never names a letter.
"""
from __future__ import annotations

import numpy as np

from flfn.controls import shapes as sh
from flfn.controls import witness as wt

MIN_RATIO = 1.5          # witness ratio below this: reject
CANDIDATE = 10           # strict shapes in the best 4 cm2 square for "candidate" (the prize threshold)
BORDERLINE = 7           # from here to CANDIDATE - 1: "borderline" (no public false positive went above 6)
SQUARE_MM = 20.0         # side of the square: 4 cm2
SHAPE_THRESHOLD = {"argus-v3": 190, "reader-v3": 127}   # shape threshold per model (uint8 readings)

# Strict shapes in the best 4 cm2 square, measured on public data with the scan control where a render exists (ranges over segments).
CALIBRATION = {
    "argus-v3": {
        "PHerc. 846B prize window (4.0 cm2, no render)": 16,
        "PHerc. 0800, 6 published segments": (0, 5),
        "PHerc. 1203, 22 published segments": (0, 5),
    },
    "reader-v3": {
        "PHerc. 846B prize window (4.0 cm2)": 13,
        "w035, whole published segment (22.1 cm2, no render)": 18,
        "PHerc. 0800, 6 published segments": (0, 7),
        "PHerc. 1203, 22 published segments": (0, 6),
        "PHerc. 0813 (2 renders) and 0358 (1 render)": (1, 6),
    },
}


def triage(a: np.ndarray, b: np.ndarray, um: float, model: str = "argus-v3", ct=None, thr_witness: float = 127,
           thr_shapes: float | None = None, min_ratio: float = MIN_RATIO, candidate: int = CANDIDATE, borderline: int = BORDERLINE) -> dict:
    """Verdict on one reading pair. a, b: uint8 readings of the same surface in both directions; um: micrometres per pixel;
    model: key of `SHAPE_THRESHOLD` (sets the shape threshold unless thr_shapes is given; another model needs thr_shapes and its own
    calibration); ct: optional render (layers, H, W) or ct.zarr path, which adds the scan-density condition to the strict rule.

    -> dict(verdict, reasons, inked, read_cm2, inked_pct, witness_pct, ratio, shapes, letter_size, strict, strict_per_cm2,
            best_square (count, row, col, side_px, numbers), scan_control, labels, shape_list)."""
    if thr_shapes is None:
        if model not in SHAPE_THRESHOLD:
            raise ValueError("no calibrated threshold for %r: give thr_shapes (known: %s)" % (model, ", ".join(SHAPE_THRESHOLD)))
        thr_shapes = SHAPE_THRESHOLD[model]
    a, b = np.asarray(a), np.asarray(b)
    H, W = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:H, :W], b[:H, :W]
    d, ink, wit = wt.inked_direction(a, b, thr=thr_witness)
    m = (a > 0) | (b > 0)
    pi, pw = wt.marked_fraction(ink, m, thr_witness), wt.marked_fraction(wit, m, thr_witness)
    ratio = pi / pw if pw > 0 else (float("inf") if pi > 0 else float("nan"))
    read_cm2 = float(m.sum() * um ** 2 / 1e8)

    scan = None
    if ct is not None:
        from flfn.controls.scan_contrast import surface_scan
        scan = surface_scan(ct)
        H, W = min(H, scan.shape[0]), min(W, scan.shape[1])
        ink, wit, scan = ink[:H, :W], wit[:H, :W], scan[:H, :W]
    labels, F = sh.find_shapes(ink, um, scan=scan, witness=wit, thr=thr_shapes, require_scan=scan is not None)
    strict = [t for t in F if t["strict"]]
    best = sh.best_square(strict, (H, W), um, side_mm=SQUARE_MM)

    reasons = []
    if not np.isfinite(ratio) and np.isnan(ratio):
        verdict = "reject"
        reasons.append("nothing is marked in either direction")
    elif ratio < min_ratio:
        verdict = "reject"
        reasons.append("the witness marks %.1f %% against %.1f %% (ratio %.2f < %.1f): the model sees structure, not ink on one face"
                       % (pw, pi, ratio, min_ratio))
    elif best["count"] >= candidate:
        verdict = "candidate"
        reasons.append("%d strict shapes in the best %g x %g mm square (>= %d)" % (best["count"], SQUARE_MM, SQUARE_MM, candidate))
    elif best["count"] >= borderline:
        verdict = "borderline"
        reasons.append("%d strict shapes in the best %g x %g mm square: more than most public false positives (at most 5-7), fewer than %d"
                       % (best["count"], SQUARE_MM, SQUARE_MM, candidate))
    else:
        verdict = "below the count"
        reasons.append("%d strict shapes in the best %g x %g mm square (< %d)" % (best["count"], SQUARE_MM, SQUARE_MM, borderline))
    if verdict != "reject":
        reasons.append("witness ratio %.2f (%.1f %% against %.1f %%): passes, which rejects nothing and proves nothing" % (ratio, pi, pw))
    if read_cm2 < 0.95 * (SQUARE_MM / 10) ** 2:
        reasons.append("only %.1f cm2 read: the square cannot be filled, read a larger surface" % read_cm2)
    reasons.append("shape threshold %g (%s)" % (thr_shapes, model if model in SHAPE_THRESHOLD and thr_shapes == SHAPE_THRESHOLD[model] else "set by hand, uncalibrated"))
    if scan is None:
        reasons.append("no render given: strict rule without the scan-density condition (give --ct to add it)")

    return dict(verdict=verdict, reasons=reasons, model=model, shape_threshold=thr_shapes, inked=d, read_cm2=round(read_cm2, 2), inked_pct=round(pi, 1), witness_pct=round(pw, 1),
                ratio=round(float(ratio), 2) if np.isfinite(ratio) else ratio, shapes=len(F), letter_size=sum(t["letter"] for t in F),
                strict=len(strict), strict_per_cm2=round(len(strict) / read_cm2, 2) if read_cm2 else 0.0, best_square=best,
                scan_control=scan is not None, labels=labels, shape_list=F, inked_reading=ink, witness_reading=wit)


def board(res: dict, um: float, path: str, max_width: int = 2400) -> str:
    """Three panels side by side, same levels: inked direction, witness, strict shapes (green) and other letter-size shapes (red) over the
    inked direction, with the best 4 cm2 square in blue. The verdict and its reasons are written above. Images are not mirrored: see
    `flfn.viz.orientation` before naming anything."""
    from PIL import Image, ImageDraw
    from flfn.viz import font

    ink, wit = res["inked_reading"].astype(np.float32), res["witness_reading"].astype(np.float32)
    sel = ink[ink > 0]
    lo, hi = (np.percentile(sel, [1, 99.9]) if sel.size else (0.0, 255.0))

    def lev(x):
        return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

    H, W = ink.shape
    k = min(1.0, max_width / (3 * W + 40))
    size = (max(int(W * k), 1), max(int(H * k), 1))
    pa = Image.fromarray(lev(ink)).resize(size, Image.LANCZOS)
    pb = Image.fromarray(lev(wit)).resize(size, Image.LANCZOS)
    pc = pa.convert("RGB")
    dc = ImageDraw.Draw(pc)
    for t in res["shape_list"]:
        if not t["letter"]:
            continue
        r0, r1, c0, c1 = (v * k for v in t["box"])
        dc.rectangle([c0 - 2, r0 - 2, c1 + 2, r1 + 2], outline=(40, 200, 40) if t["strict"] else (220, 50, 50), width=2)
    bs = res["best_square"]
    if bs["count"]:
        r, c, s = bs["row"] * k, bs["col"] * k, bs["side_px"] * k
        dc.rectangle([c, r, c + s, r + s], outline=(60, 110, 255), width=3)
    f1, f2 = font(30), font(20)
    lines = ["%s: %s" % ("TRIAGE", res["verdict"].upper())] + ["- " + x for x in res["reasons"]]
    top = 20 + 36 + 26 * (len(lines) - 1) + 40
    out = Image.new("RGB", (3 * size[0] + 40, top + size[1] + 40), (255, 255, 255))
    dr = ImageDraw.Draw(out)
    dr.text((10, 10), lines[0], fill=(0, 0, 0), font=f1)
    for i, x in enumerate(lines[1:]):
        dr.text((10, 52 + 26 * i), x, fill=(0, 0, 0), font=f2)
    for j, (p, t) in enumerate(((pa, "inked direction (%s)" % res["inked"]), (pb, "witness, same levels"),
                                (pc, "green: strict shape, red: other letter-size, blue: best 4 cm2"))):
        out.paste(p, (10 + j * (size[0] + 10), top))
        dr.text((10 + j * (size[0] + 10), top - 26), t, fill=(0, 0, 0), font=f2)
    n = int(round(5000 / um * k))
    dr.line([10, top + size[1] + 22, 10 + n, top + size[1] + 22], fill=(0, 0, 0), width=4)
    dr.text((20 + n, top + size[1] + 10), "5 mm", fill=(0, 0, 0), font=f2)
    out.save(path, quality=90)
    return path


def summary(res: dict) -> dict:
    """The JSON-friendly part of a triage result (no arrays)."""
    skip = {"labels", "shape_list", "inked_reading", "witness_reading"}
    out = {k: v for k, v in res.items() if k not in skip}
    out["strict_shapes"] = [dict(number=t["number"], box=t["box"], mm2=t["mm2"], long_mm=t["long_mm"], witness_pct=t["witness_pct"],
                                 scan_pct=t["scan_pct"]) for t in res["shape_list"] if t["strict"]]
    return out
