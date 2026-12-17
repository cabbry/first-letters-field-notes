"""Render a traced surface into a layered surface volume (``renders/<name>/ct.zarr``) by reading the scan directly.

The scan is read through ``flfn.remote.Level`` (disk chunk cache), so no external renderer is needed. Geometry follows the review tools:
pixel (i, j) of the full-resolution render sits on ``P[:, pixel_to_node(i, j)]`` of the half-resolution surface ``P.npy``. ``LAYERS`` layers are
sampled along the surface normal, layer ``LAYERS // 2`` being the surface itself. The image is built block by block; each block reads either its
bounding box or, in exact mode, only the scan chunks its layers actually cross (same image to the voxel, far less reading on long curved strips).

The official renderer (``vc_render_tifxyz`` from VC3D) produces an equivalent ``ct.zarr`` from the tifxyz mesh, e.g.
``vc_render_tifxyz --volume s3://<bucket>/<volume>.zarr/ --segmentation <surface dir> --zarr-output <ct.zarr> --scale 1 --group-idx 0
--num-slices 31 --voxel-size <um> --voxel-unit micrometer``; this package does not depend on it.
"""
from __future__ import annotations

import json
import os
import time
from typing import Sequence

import numpy as np
import zarr
from scipy import ndimage

from flfn import config
from flfn.config import Volume
from flfn.mesh import pixel_to_node
from flfn.remote import Level, find_paths
from flfn.sampling import chunks_crossed


def write_ct_zarr(path: str, volume: np.ndarray) -> str:
    """Write a (layers, H, W) uint8 volume as a zarr v2 group with array "0", the layout villa's ink inference reads."""
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.create_array("0", data=volume, chunks=(volume.shape[0], 128, 128), chunk_key_encoding={"name": "v2", "separator": "/"})
    return path


def write_mosaic(dest: str, tiles: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate (layers, T, T) tiles side by side and write them as ``<dest>/mosaic.zarr``; returns the mosaic."""
    big = np.concatenate(list(tiles), 2)
    write_ct_zarr(os.path.join(dest, "mosaic.zarr"), big)
    return big


def surface_normals(P: np.ndarray, present: np.ndarray, sigma: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Fill holes with the nearest present point, then unit normals from the smoothed cross product of the grid gradients.

    Returns (filled P, normals), both (3, h, w). Normals are not oriented."""
    P = np.nan_to_num(P.astype(np.float32))
    idx = ndimage.distance_transform_edt(~present, return_distances=False, return_indices=True)
    Pc = P[:, idx[0], idx[1]]
    n = np.cross(np.gradient(Pc, axis=1), np.gradient(Pc, axis=2), axis=0)
    n = np.stack([ndimage.gaussian_filter(x, sigma) for x in n])
    n /= np.maximum(np.linalg.norm(n, axis=0), 1e-9)
    return Pc, n


def load_umbilicus(umbilicus) -> np.ndarray:
    """Umbilicus as an (N, 3) zyx array sorted by z, from an array or a JSON file with ``control_points`` [{z, y, x}, ...]."""
    if isinstance(umbilicus, (str, os.PathLike)):
        with open(umbilicus, encoding="utf-8") as f:
            pts = json.load(f)["control_points"]
        return np.array(sorted([[p["z"], p["y"], p["x"]] for p in pts]), float)
    return np.array(sorted(np.asarray(umbilicus, float).tolist()), float)


def orient_normals(n: np.ndarray, Pc: np.ndarray, present: np.ndarray, mode: str, frame=None, umbilicus=None,
                   verbose: bool = True) -> np.ndarray:
    """Orient normals: "frame" = same side as cross(e1, e2) of the start frame ``frame = (e1, e2)`` (same A/B sense as the tiles);
    "umbilicus" = towards the umbilicus, judged point by point (a long piece can cover a good part of a turn); "gradient" = as computed."""
    if mode == "umbilicus":
        if umbilicus is None:
            raise ValueError("normals='umbilicus' needs an umbilicus")
        U = load_umbilicus(umbilicus)
        q = Pc[:, present]
        vy = np.interp(q[0], U[:, 0], U[:, 1]) - q[1]
        vx = np.interp(q[0], U[:, 0], U[:, 2]) - q[2]
        agree = float(((n[1][present] * vy + n[2][present] * vx) > 0).mean())
        if agree < 0.5:
            n = -n
        if verbose:
            print("normals towards the umbilicus: %.0f %% of points agree%s" % (100 * max(agree, 1 - agree), " (flipped)" if agree < 0.5 else ""),
                  flush=True)
    elif mode == "frame":
        if frame is None:
            raise ValueError("normals='frame' needs frame=(e1, e2)")
        e1, e2 = (np.asarray(v, float) for v in frame[:2])
        if float((n[:, present] * np.cross(e1, e2)[:, None]).sum(0).mean()) < 0:
            n = -n
            if verbose:
                print("normals flipped to follow the start frame", flush=True)
    elif mode != "gradient":
        raise ValueError("normals must be 'frame', 'umbilicus' or 'gradient'")
    return n


def _block(Pc, nh, prh, a, b, H, W, B):
    h, w = min(B, H - a), min(B, W - b)
    ni, nj = pixel_to_node(a + np.arange(h, dtype=np.float64), b + np.arange(w, dtype=np.float64), half=False)
    gi, gj = np.meshgrid(np.asarray(ni, np.float64), np.asarray(nj, np.float64), indexing="ij")
    P = np.stack([ndimage.map_coordinates(Pc[k], [gi, gj], order=1, mode="nearest") for k in range(3)])
    nl = np.stack([ndimage.map_coordinates(nh[k], [gi, gj], order=1, mode="nearest") for k in range(3)])
    nl /= np.maximum(np.linalg.norm(nl, axis=0), 1e-9)
    pr = ndimage.map_coordinates(prh.astype(np.float32), [gi, gj], order=1, mode="nearest") > 0.999
    return P.astype(np.float32), nl.astype(np.float32), pr


def _layer_coords(P, nl, layers):
    kk = np.arange(layers) - layers // 2
    return P[:, None] + nl[:, None] * kk[None, :, None, None]


def _sample_box(level, c, present):
    """Read the bounding box of the layer coordinates; None if it leaves the volume."""
    lo = np.floor(c.reshape(3, -1).min(1)).astype(int) - 1
    hi = np.ceil(c.reshape(3, -1).max(1)).astype(int) + 2
    if (lo < 0).any() or (hi > np.array(level.shape)).any():
        return None
    cube = level.read(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    tile = np.clip(ndimage.map_coordinates(cube, c - lo[:, None, None, None], order=1, output=np.float32), 0, 255).astype(np.uint8)
    tile[:, ~present] = 0
    return tile


def _sample_exact(level, c, present):
    """Read only the chunks crossed by the present points; chunks never read are never sampled. None if nothing is crossed."""
    ks = chunks_crossed(level, c[:, :, present].reshape(3, -1))
    if not ks:
        return None
    CH = np.array(level.chunks, np.int64)
    shape = np.array(level.shape, np.int64)
    ka = np.array(sorted(ks), np.int64)
    lo = ka.min(0) * CH
    hi = np.minimum((ka.max(0) + 1) * CH, shape)
    cube = np.zeros(tuple(int(v) for v in hi - lo), np.uint8)
    for k in ka:
        a0 = k * CH
        a1 = np.minimum(a0 + CH, shape)
        cube[a0[0] - lo[0]:a1[0] - lo[0], a0[1] - lo[1]:a1[1] - lo[1], a0[2] - lo[2]:a1[2] - lo[2]] = level.read(
            int(a0[0]), int(a1[0]), int(a0[1]), int(a1[1]), int(a0[2]), int(a1[2]))
    tile = np.clip(ndimage.map_coordinates(cube, c - lo[:, None, None, None].astype(np.float64), order=1, output=np.float32), 0, 255).astype(np.uint8)
    tile[:, ~present] = 0
    return tile


def _box_chunks(level, P, nl, layers):
    half = layers // 2
    ext = np.concatenate([(P + s * half * nl).reshape(3, -1) for s in (-1, 1)], 1)
    lo = np.maximum(np.floor(ext.min(1)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(ext.max(1)).astype(int) + 2, level.shape)
    ch = level.chunks
    return {(x, y, z) for x in range(lo[0] // ch[0], (hi[0] - 1) // ch[0] + 1) for y in range(lo[1] // ch[1], (hi[1] - 1) // ch[1] + 1)
            for z in range(lo[2] // ch[2], (hi[2] - 1) // ch[2] + 1)}


def render(name: str, vol: Volume, normals: str = "frame", umbilicus=None, block: int = 768, exact: bool = True, count_only: bool = False,
           frame=None, layers: int = config.LAYERS, level: Level | None = None, normal_sigma: float = 5.0) -> str:
    """Render ``surfaces/<name>`` (P.npy, present.npy) into ``renders/<name>/ct.zarr`` and return its path.

    normals: "frame" (needs ``frame=(e1, e2)``), "umbilicus" (needs ``umbilicus``, array or JSON path) or "gradient" (unoriented).
    block: block size in render pixels (smaller blocks give tighter read boxes on a tilted sheet).
    exact: read only the scan chunks crossed by the layers instead of each block's bounding box.
    count_only: download nothing; count the scan chunks to read and those missing from the cache, print and return that summary.
    level: scan level to read (default: level 0 of the volume's scan found by ``find_paths``).
    """
    d = os.path.join(config.DATA, "surfaces", name)
    Ph = np.load(os.path.join(d, "P.npy"))
    prh = np.load(os.path.join(d, "present.npy")).astype(bool)
    Pc, nh = surface_normals(Ph, prh, normal_sigma)
    nh = orient_normals(nh, Pc, prh, normals, frame=frame, umbilicus=umbilicus)
    H, W = 2 * (Ph.shape[1] - config.HALF_OFFSET), 2 * (Ph.shape[2] - config.HALF_OFFSET)
    if level is None:
        level = Level(find_paths(vol)[1], 0)
    blocks = [(a, b) for a in range(0, H, block) for b in range(0, W, block)]

    if count_only:
        need, nb = set(), 0
        for a, b in blocks:
            P, nl, pr = _block(Pc, nh, prh, a, b, H, W, block)
            if not pr.any():
                continue
            nb += 1
            need |= chunks_crossed(level, _layer_coords(P, nl, layers)[:, :, pr].reshape(3, -1)) if exact else _box_chunks(level, P, nl, layers)
        missing = sum(not level.present(i) for i in need)
        msg = ("render count %s: image %d x %d px, %d blocks; scan: %d chunks %s, %d not cached, at most %.2f GB to read over the network"
               % (name, H, W, nb, len(need), "crossed" if exact else "in the boxes", missing, missing * config.CHUNK_BYTES_RAW / 2 ** 30))
        print(msg, flush=True)
        return msg

    big = np.zeros((layers, H, W), np.uint8)
    t0 = time.time()
    for a, b in blocks:
        P, nl, pr = _block(Pc, nh, prh, a, b, H, W, block)
        if not pr.any():
            continue
        c = _layer_coords(P, nl, layers)
        tile = _sample_exact(level, c, pr) if exact else _sample_box(level, c, pr)
        if tile is None:
            print("block (%d, %d) outside the volume" % (a // block, b // block), flush=True)
            continue
        big[:, a:a + tile.shape[1], b:b + tile.shape[2]] = tile
        print("block (%d, %d): %.0f s | %s" % (a // block, b // block, time.time() - t0, Level.summary(level.stats())), flush=True)
    ct = write_ct_zarr(os.path.join(config.out_dir("renders", name), "ct.zarr"), big)
    print("rendered", big.shape, "| scan reading:", Level.summary(level.stats()), flush=True)
    return ct


def assemble_tiles(tile_dir: str, layer: str = "surface", tile: int = 768, step: int = 352) -> np.ndarray:
    """Blend the tiles of a tile-tracking folder onto their grid (Hann-weighted, present pixels only).

    The folder holds ``mosaic.zarr`` (tiles side by side), ``tiles.json`` (or ``grand.json``) with each tile's grid position ``ij``, and
    optionally readings ``<layer>.tif`` laid out like the mosaic. ``layer="surface"`` averages the 5 central render layers.
    Returns the float32 blended image (0 outside every tile); contrast stretching is left to ``flfn.viz``."""
    meta_file = os.path.join(tile_dir, "tiles.json")
    if not os.path.exists(meta_file):
        meta_file = os.path.join(tile_dir, "grand.json")
    with open(meta_file, encoding="utf-8") as f:
        meta = json.load(f)
    z = zarr.open(os.path.join(tile_dir, "mosaic.zarr"), mode="r")["0"]
    mid = z.shape[0] // 2
    if layer == "surface":
        im = np.asarray(z[mid - 2:mid + 3]).mean(0)
    else:
        import tifffile
        im = tifffile.imread(os.path.join(tile_dir, layer + ".tif")).astype(np.float32)
    pres = np.asarray(z[mid]) > 0
    ij = np.array([m["ij"] for m in meta])
    lo = ij.min(0)
    size = tuple((ij.max(0) - lo) * step + tile)
    w1 = np.hanning(tile + 2)[1:-1]
    win = np.outer(w1, w1).astype(np.float32) + 1e-3
    acc = np.zeros(size, np.float32)
    wgt = np.zeros(size, np.float32)
    for q, (i, j) in enumerate(ij - lo):
        s = np.s_[:, q * tile:(q + 1) * tile]
        w = win * pres[s]
        acc[i * step:i * step + tile, j * step:j * step + tile] += im[s] * w
        wgt[i * step:i * step + tile, j * step:j * step + tile] += w
    return np.where(wgt > 0, acc / np.maximum(wgt, 1e-6), 0).astype(np.float32)
