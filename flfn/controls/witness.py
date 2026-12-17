"""The reverse-direction witness.

Every surface is read twice by the same model: once along the normal (direction A) and once in reverse (direction B). Ink sits on one face
of the sheet, so the model should mark much more in one direction (the inked direction) than in the other (the witness). Texture, cracks
and other structure tend to be marked in both.

Public data (measured 16 December 2026, fraction of the read surface above 127):
  - PHerc. 846B, prize-winning writing, Argus V3: 25.6 % inked direction, 4.4 % witness;
  - w035, reader-v3: 10.8 % against 5.2 %;
  - false positives on published segments of PHerc. 0800 and 1203, Argus V3: 18 to 29 % inked, 19 to 47 % witness.
  This is (with the size rule of `shapes`) the only control that separated known ink from the public false positives.
  Segment by segment the ratio alone does not separate (three of 28 published 0800 and 1203 segments score 4.5 to 6.2 with Argus V3,
  our 2.4 cm2 w035 render 1.95): below 1.5 it rejects, above it says nothing. `flfn.triage` uses it that way.
  Limit: a PHerc. 0813 render passes it (19.6 % against 1.0 %) without any writing visible to the eye. The witness rejects; it does not prove.
"""
from __future__ import annotations

import numpy as np


def marked_fraction(reading: np.ndarray, mask: np.ndarray | None = None, thr: float = 127) -> float:
    """Percentage of the masked pixels (default: reading > 0) where reading > thr."""
    r = np.asarray(reading)
    m = (r > 0) if mask is None else np.asarray(mask, bool)
    if not m.any():
        return 0.0
    return float(100 * (r[m] > thr).mean())


def witness_ratio(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, thr: float = 127) -> float:
    """marked_fraction(a) / marked_fraction(b): how much more the inked direction `a` marks than the witness `b` (inf if b marks nothing)."""
    pa, pb = marked_fraction(a, mask, thr), marked_fraction(b, mask, thr)
    return float(pa / pb) if pb > 0 else (float("inf") if pa > 0 else float("nan"))


def inked_direction(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, thr: float = 127) -> tuple[str, np.ndarray, np.ndarray]:
    """Pick the direction that marks more as inked; the other is the witness. mask defaults to (a > 0) | (b > 0).

    -> ("A" or "B", inked reading, witness reading). Ties go to A."""
    m = ((np.asarray(a) > 0) | (np.asarray(b) > 0)) if mask is None else mask
    if marked_fraction(b, m, thr) > marked_fraction(a, m, thr):
        return "B", b, a
    return "A", a, b


def marked_tiles(inked: np.ndarray, witness: np.ndarray, mask: np.ndarray | None = None, tile: int = 768, thr: float = 127,
                 min_cover: float = 0.15, min_inked: float = 12.0, max_witness: float = 5.0, min_ratio: float = 4.0) -> list[dict]:
    """Tile-level witness rule: a tile is "marked" when at least `min_inked` % is marked in the inked direction, at most `max_witness` %
    in the witness, with a ratio of at least `min_ratio`. Tiles covering less than `min_cover` of their area are skipped.

    -> list of dict(row, col, inked_pct, witness_pct, marked)."""
    m = ((np.asarray(inked) > 0) | (np.asarray(witness) > 0)) if mask is None else np.asarray(mask, bool)
    out = []
    for a in range(0, inked.shape[0], tile):
        for b in range(0, inked.shape[1], tile):
            o = m[a:a + tile, b:b + tile]
            if o.sum() < min_cover * tile * tile:
                continue
            pe = float(100 * (inked[a:a + tile, b:b + tile][o] > thr).mean())
            pt = float(100 * (witness[a:a + tile, b:b + tile][o] > thr).mean())
            out.append(dict(row=a, col=b, inked_pct=pe, witness_pct=pt, marked=bool(pe >= min_inked and pt <= max_witness and pe >= min_ratio * pt)))
    return out
