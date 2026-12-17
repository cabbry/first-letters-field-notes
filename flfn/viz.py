"""Figures: contrast stretch, image boards, the mirror rule, and the shape review board.

Mirror rule (see `orientation`): a flat image (rows x columns of a surface) shows the recto the right way round when the direction in which
the model reads ink is opposite to cross(dP/drow, dP/dcol) computed in (z, y, x); it is mirrored when the two directions agree.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


def font(size: int) -> ImageFont.ImageFont:
    """Arial at the given size, or Pillow's default font."""
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def stretch(img: np.ndarray, p_lo: float = 1, p_hi: float = 99.9, mask: np.ndarray | None = None, gamma: float = 1.0) -> np.ndarray:
    """Percentile stretch to uint8. Percentiles are taken over `mask` (default: non-zero pixels, or all pixels if none)."""
    x = np.asarray(img, np.float32)
    sel = x[mask] if mask is not None else x[x != 0]
    if sel.size == 0:
        sel = x.ravel()
    lo, hi = np.percentile(sel, [p_lo, p_hi])
    y = np.clip((x - lo) / max(float(hi - lo), 1e-9), 0, 1) ** gamma
    return (y * 255).astype(np.uint8)


def densest_window(a: np.ndarray, mask: np.ndarray, side: int = 2136, thr: float = 127) -> tuple[int, int, int, int]:
    """Square of `side` pixels (or the whole image if smaller) holding the most marked area (a > thr inside mask) -> (row, col, h, w).

    The default side is 2 cm at about 9.4 um per pixel."""
    H, W = a.shape
    h, w = min(side, H), min(side, W)
    ii = np.pad(((a > thr) & mask).astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
    i, j = np.unravel_index(box.argmax(), box.shape)
    return int(i), int(j), h, w


def board(images: Sequence[np.ndarray], titles: Sequence[str], columns: int = 2, path: str | None = None, band: int = 64,
          font_size: int = 40) -> Image.Image:
    """Grid of same-size grayscale uint8 images, each with its title above. Saved as JPEG when `path` is given."""
    h, w = images[0].shape[:2]
    n = len(images)
    columns = min(columns, n)
    rows = -(-n // columns)
    im = Image.new("L", (columns * w + (columns - 1) * 8, rows * (h + band)), 0)
    dr = ImageDraw.Draw(im)
    f = font(font_size)
    for k, (t, v) in enumerate(zip(titles, images)):
        x, y = (k % columns) * (w + 8), (k // columns) * (h + band)
        im.paste(Image.fromarray(np.asarray(v)), (x, y + band))
        dr.text((x + 12, y + 10), t, fill=255, font=f)
    if path:
        im.save(path, quality=90)
    return im


def surface_normal_direction(P: np.ndarray, present: np.ndarray | None = None) -> np.ndarray:
    """Mean unit vector of cross(dP/drow, dP/dcol) over the present points of P (3, H, W) in (z, y, x)."""
    P = np.asarray(P, np.float64)
    dr = np.gradient(P, axis=1)
    dc = np.gradient(P, axis=2)
    n = np.cross(dr, dc, axis=0)
    ok = np.ones(P.shape[1:], bool) if present is None else np.asarray(present, bool)
    ok = ok & np.isfinite(n).all(0) & (np.linalg.norm(n, axis=0) > 0)
    if present is not None:
        ok &= ndimage.binary_erosion(present, iterations=1)
    m = n[:, ok].sum(1)
    return m / max(np.linalg.norm(m), 1e-12)


def orientation(P: np.ndarray, direction, present: np.ndarray | None = None, normals: np.ndarray | None = None) -> bool:
    """The mirror rule -> needs_mirror.

    P: (3, H, W) surface points in (z, y, x), rows and columns as in the flat image.
    direction: the direction in which the model reads ink, either a (z, y, x) vector, or "A" / "B" together with `normals` (the render
    normals, (3,) or (3, H, W)): A reads along +normals, B along -normals.
    Returns False (upright) when that direction is opposite to cross(dP/drow, dP/dcol), True (mirror left-right) when it is the same."""
    if isinstance(direction, str):
        if normals is None:
            raise ValueError("direction 'A'/'B' needs the render normals")
        nv = np.asarray(normals, np.float64)
        if nv.ndim == 3:
            ok = np.ones(nv.shape[1:], bool) if present is None else np.asarray(present, bool)
            nv = nv[:, ok].mean(1)
        d = nv if direction.upper() == "A" else -nv
    else:
        d = np.asarray(direction, np.float64)
        if d.ndim == 3:
            ok = np.ones(d.shape[1:], bool) if present is None else np.asarray(present, bool)
            d = d[:, ok].mean(1)
    return bool(float(d @ surface_normal_direction(P, present)) > 0)


def scan_grade_colour(pct: float | None) -> tuple[int, int, int]:
    """Frame colour of the scan control: green above -2 %, orange -2 to -5 %, red below, grey when unmeasured."""
    if pct is None or not np.isfinite(pct):
        return (150, 150, 150)
    return (40, 170, 40) if pct > -2 else ((230, 140, 0) if pct > -5 else (220, 40, 40))


def review_board(reading: np.ndarray, labels: np.ndarray, shapes: Sequence[dict], angle_deg: float, um: float, thr: float = 190,
                 mirror: bool = True, half_turn: bool = False, title: str = "", notes: dict | None = None, path: str | None = None,
                 band_mm: float = 3.5, margin: int = 55, map_width: int = 2600) -> tuple[Image.Image, dict]:
    """Review board of the shapes of one reading (layout part of the former review script).

    The image is mirrored left-right when `mirror` (see `orientation`) and rotated so that the predicted writing-line direction
    `angle_deg` (unflipped image, degrees) is horizontal; optionally turned by 180 degrees. Top: the map (reading inverted at the
    threshold) with each shape's number; below, each shape at full scale (inverted, then gray), framed with its scan-control colour.
    Shapes are numbered in reading order (bands of `band_mm` from top to bottom, then left to right) in the rotated view.
    shapes: dicts with "label" (index in `labels`) and optionally "scan_pct"; notes: {label: extra caption text}.
    -> (image, {label: number})."""
    L = np.asarray(reading).astype(np.float32)
    notes = notes or {}

    def turn(x, mode, fill):
        im = Image.fromarray(x[:, ::-1] if mirror else x).rotate(-angle_deg if mirror else angle_deg, resample=mode, expand=True, fillcolor=fill)
        return np.array(im.rotate(180) if half_turn else im)

    level = (np.clip((L - 45) / 190, 0, 1) * 255).astype(np.uint8)
    inv = 255 - (np.clip((L - thr) / 52, 0, 1) * 255).astype(np.uint8)
    inv[L == 0] = 150
    G, I, T = turn(level, Image.BICUBIC, 0), turn(inv, Image.BICUBIC, 150), turn(labels.astype(np.int32), Image.NEAREST, 0)
    H, W = T.shape
    by_label = {int(s["label"]): s for s in shapes}
    ids = [i for i in by_label if (T == i).any()]
    obj = ndimage.find_objects(T)
    ctr = {i: ndimage.center_of_mass(T == i) for i in ids}
    order = sorted(ids, key=lambda i: (int(ctr[i][0] // (band_mm * 1000 / um)), ctr[i][1]))
    num = {i: k + 1 for k, i in enumerate(order)}
    f1, f2, f3 = font(30), font(34), font(24)
    k = min(1.0, map_width / W)
    card = Image.fromarray(I).convert("RGB").resize((int(W * k), int(H * k)), Image.LANCZOS)
    dc = ImageDraw.Draw(card)
    for i in order:
        o = obj[i - 1]
        dc.rectangle([o[1].start * k - 4, o[0].start * k - 4, o[1].stop * k + 4, o[0].stop * k + 4], outline=scan_grade_colour(by_label[i].get("scan_pct")), width=3)
        dc.text((o[1].start * k - 2, o[0].start * k - 42), str(num[i]), fill=(30, 60, 220), font=f2)
    tiles = []
    for i in order:
        o = obj[i - 1]
        a0, a1, b0, b1 = max(o[0].start - margin, 0), min(o[0].stop + margin, H), max(o[1].start - margin, 0), min(o[1].stop + margin, W)
        v = Image.new("RGB", (2 * (b1 - b0) + 6, a1 - a0), (255, 255, 255))
        v.paste(Image.fromarray(I[a0:a1, b0:b1]), (0, 0))
        v.paste(Image.fromarray(G[a0:a1, b0:b1]), (b1 - b0 + 6, 0))
        sp = by_label[i].get("scan_pct")
        cap = "n. %d  |  %.1f x %.1f mm  |  scan %s%s" % (num[i], (o[1].stop - o[1].start) * um / 1000, (o[0].stop - o[0].start) * um / 1000,
                                                       "?" if sp is None else "%+.0f %%" % sp, ("  |  " + notes[i]) if notes.get(i) else "")
        tiles.append((i, v, cap))
    WT = max(card.width, max((v.width for _, v, _ in tiles), default=0) + 24)
    lines, cur, x = [], [], 12
    for it in tiles:
        if cur and x + it[1].width + 12 > WT:
            lines.append(cur)
            cur, x = [], 12
        cur.append(it)
        x += it[1].width + 24
    lines.append(cur)
    HT = 60 + card.height + 70 + sum(max((v.height for _, v, _ in li), default=0) + 64 for li in lines) + 50
    out = Image.new("RGB", (WT, HT), (255, 255, 255))
    dr = ImageDraw.Draw(out)
    dr.text((10, 12), title or "%d shapes of at least 0.25 mm2, threshold %d, %s" % (len(order), thr, "mirrored" if mirror else "upright"), fill=(0, 0, 0), font=f1)
    out.paste(card, (0, 60))
    y = 60 + card.height + 14
    dr.text((10, y), "each shape at full scale: inverted, then gray. Frame: scan control (green: as under ink; orange: doubtful; red: less dense material)",
            fill=(0, 0, 0), font=f3)
    y += 56
    for li in lines:
        x = 12
        hl = max((v.height for _, v, _ in li), default=0)
        for i, v, t in li:
            dr.text((x, y), t, fill=(0, 0, 0), font=f3)
            out.paste(v, (x, y + 32))
            dr.rectangle([x - 4, y + 28, x + v.width + 3, y + 32 + v.height + 3], outline=scan_grade_colour(by_label[i].get("scan_pct")), width=5)
            x += v.width + 24
        y += hl + 64
    n1 = int(round(1000 / um))
    dr.line([WT - 30 - n1, HT - 18, WT - 30, HT - 18], fill=(0, 0, 0), width=4)
    dr.text((WT - 30 - n1, HT - 48), "1 mm (tiles)", fill=(0, 0, 0), font=f3)
    if path:
        out.save(path, quality=90)
    return out, num
