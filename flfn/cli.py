"""Command line: python -m flfn <command> ...

Commands: track, flatten, render, read, triage, control <name>, eval <name>. Modules are imported only when a command runs, so `--help` works
even when an optional dependency is missing. Outputs go under the data root (FLFN_DATA, see flfn.config) unless a path is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


# ---------------------------------------------------------------- helpers

def _volume(a):
    from flfn.config import Volume
    return Volume(a.scroll, a.volume_id, a.voxel_um)


def _vec3(s: str):
    import numpy as np
    return np.array([float(v) for v in s.split(",")], float)


def _frame(s: str | None):
    """"e1z,e1y,e1x;e2z,e2y,e2x" -> (e1, e2) or None."""
    if not s:
        return None
    a, b = s.split(";")
    return _vec3(a), _vec3(b)


def _tif(path: str):
    import tifffile
    return tifffile.imread(path)


def _dump(obj) -> None:
    import numpy as np

    def conv(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        raise TypeError(type(x))
    print(json.dumps(obj, indent=1, default=conv, ensure_ascii=False))


def _add_volume(p, required: bool = True):
    p.add_argument("--scroll", required=required, help="scroll id on the public bucket")
    p.add_argument("--volume-id", required=required, help="volume id (timestamp prefix)")
    p.add_argument("--voxel-um", type=float, required=required, help="voxel size in micrometres")


# ---------------------------------------------------------------- pipeline commands

def cmd_track(a):
    from flfn.tracking import track_to_surface
    print(track_to_surface(_volume(a), (a.z, a.y, a.x), a.size, a.name, frame=_frame(a.frame)))


def cmd_flatten(a):
    from flfn.mesh import flatten
    kw = {} if a.smoothing is None else dict(smoothing=a.smoothing)
    print(flatten(a.name, **kw))


def cmd_render(a):
    from flfn.render import render
    print(render(a.name, _volume(a), normals=a.normals, umbilicus=a.umbilicus, block=a.block, exact=not a.box, count_only=a.count_only,
                 frame=_frame(a.frame)))


def cmd_read(a):
    from flfn import config, ink
    if a.depths:
        print(ink.read_depths(a.name, a.model, offsets=[int(v) for v in a.depths.split(",")], device=a.device))
        return
    ct = os.path.join(config.DATA, "renders", a.name, "ct.zarr")
    out = a.out or os.path.join(config.out_dir("readings", a.name), a.model + ".tif")
    print(ink.run_infer(ct, a.model, out, device=a.device, direction=a.direction, tta_mirror=not a.no_tta))


# ---------------------------------------------------------------- triage

def cmd_triage(a):
    from flfn import triage as t
    res = t.triage(_tif(a.a), _tif(a.b), a.um, model=a.model, ct=a.ct, thr_shapes=a.thr, min_ratio=a.min_ratio)
    out = t.summary(res)
    if a.board:
        out["board"] = t.board(res, a.um, a.board)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=float)
    _dump(out)


# ---------------------------------------------------------------- controls

def ctl_witness(a):
    from flfn.controls import witness as w
    A, B = _tif(a.a), _tif(a.b)
    d, ink, wit = w.inked_direction(A, B, thr=a.thr)
    m = (A > 0) | (B > 0)
    tiles = w.marked_tiles(ink, wit, m)
    _dump(dict(inked=d, inked_pct=w.marked_fraction(ink, m, a.thr), witness_pct=w.marked_fraction(wit, m, a.thr), ratio=w.witness_ratio(ink, wit, m, a.thr),
               tiles=len(tiles), marked_tiles=sum(t["marked"] for t in tiles)))


def ctl_shapes(a):
    import numpy as np
    from flfn.controls import shapes as s
    from flfn.controls.witness import inked_direction
    d, ink, wit = inked_direction(_tif(a.a), _tif(a.b))
    r = s.strict_count(ink, wit, a.ct, a.um, thr=a.thr)
    angle = a.angle
    if angle is None and a.geometry:
        z = _tif(os.path.join(a.geometry, "z.tif")) if os.path.exists(os.path.join(a.geometry, "z.tif")) else np.load(os.path.join(a.geometry, "P.npy"))[0]
        angle = s.predicted_line_angle(z)
    out = {k: v for k, v in r.items() if k != "labels"}
    out.update(inked=d, angle=angle, rows=s.rows(r["shapes"], angle, a.um), rows_strict=s.rows([t for t in r["shapes"] if t["strict"]], angle, a.um))
    if a.board:
        from flfn.viz import review_board
        review_board(ink, r["labels"], r["shapes"], angle or 0.0, a.um, thr=a.thr, mirror=not a.upright, path=a.board)
    _dump(out)


def ctl_scan_contrast(a):
    from flfn.controls import scan_contrast as sc
    L = _tif(a.reading)
    lab, res = sc.shape_contrasts(a.ct, L, a.thr, a.um)
    out = dict(summary=sc.summarize(res))
    out["profile_rel_pct"] = sc.depth_profile(a.ct, L, a.thr)["rel_pct"]
    if a.figure:
        out["figure"] = sc.outline_figure(L, lab, res, a.figure, mirror=not a.upright)
    if a.window and a.board:
        out["board"] = sc.section_board(a.ct, L, a.thr, a.um, tuple(a.window), a.board, mirror=not a.upright)
    _dump(out)


def ctl_banding(a):
    from flfn.controls.banding import line_test
    _dump(line_test(a.geometry, _tif(a.inked), _tif(a.witness) if a.witness else None, thr=a.thr, umbilicus=a.umbilicus))


def ctl_cross_section(a):
    from flfn.controls import cross_section as cs
    from flfn.remote import Level, find_paths
    vol = _volume(a)
    surfaces = []
    if a.point:
        c0 = a.point
        e1, e2 = _frame(a.frame)
    elif a.segment:
        sp = cs.segment_point(a.segment[0], float(a.segment[1]), float(a.segment[2]))
        c0, e1, e2 = sp["point"], sp["e1"], sp["e2"]
        surfaces.append(("segment", sp["P"], sp["present_grid"]))
    elif a.surface:
        name, P, m = cs.load_grid(a.surface)
        c0, e1, e2 = cs.frame_from_grid(P, m)
        surfaces.append((name, P, m))
    else:
        sys.exit("give --point with --frame, --segment or --surface")
    surfaces += [cs.load_grid(s) for s in a.trace]
    level = Level(find_paths(vol)[1], 0)
    _dump(cs.cross_sections(level, c0, e1, e2, a.half_width, a.half_depth, vol.voxel_um, surfaces, prefix=a.prefix, out=a.out,
                            count_only=a.count_only))


def ctl_cross_layer(a):
    from flfn.controls import cross_layer as cl
    from flfn.controls.cross_section import load_grid
    from flfn.controls.witness import inked_direction
    refs, surfs = [], []
    for ra, rb, grid in a.ref:
        name, P, m = load_grid(grid)
        _, ink, _ = inked_direction(_tif(ra), _tif(rb))
        refs += cl.tile_shapes(ink, P, m, a.um, name, min_mm2=a.min_mm2, surface_grid=not grid.lower().endswith(".npy") and ":" not in os.path.basename(grid))
    for ra, rb, grid in a.surface:
        name, P, m = load_grid(grid)
        _, ink, wit = inked_direction(_tif(ra), _tif(rb))
        surfs.append(dict(name=name, P=P, present=m, inked=ink, witness=wit, surface_grid=not grid.lower().endswith(".npy") and ":" not in os.path.basename(grid)))
    res = cl.cross_layer_test(refs, surfs)
    _dump(dict(results=res, summary=cl.height_summary(res, refs)))


def ctl_fibres(a):
    from flfn.controls.fibres import fibre_test
    from flfn.controls.witness import inked_direction
    _, ink, wit = inked_direction(_tif(a.a), _tif(a.b))
    _dump(fibre_test(ink, wit, a.ct, a.um, path=a.board, mirror=not a.upright))


# ---------------------------------------------------------------- evaluation

def ev_reference(a):
    import numpy as np
    from flfn import evaluate as ev
    P = np.load(os.path.join(a.surface, "P.npy"))
    m = np.load(os.path.join(a.surface, "present.npy")).astype(bool)
    ref, good, near = ev.reference_on_grid(a.official_tifxyz, a.official_reading, P, m)
    R = _tif(a.reading)
    _dump(dict(correlation=ev.correlate(R, ref, good), correlation_near=ev.correlate(R, ref, near)))


def ev_similarity(a):
    from flfn.evaluate import similarity
    _dump(dict(similarity=similarity(_tif(a.ours).astype("float32"), _tif(a.official).astype("float32"), max_shift=a.max_shift, mirror=not a.no_mirror)))


def ev_stroke_width(a):
    from flfn.evaluate import edge_spread, stroke_width
    R = _tif(a.reading)
    _dump(dict(stroke_width_um=stroke_width(R, a.thr, a.um), edge_spread=edge_spread(R, a.thr, a.um)))


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="flfn", description="First letters field notes: trace, flatten, render and read papyrus sheets; controls.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("track", help="track a sheet around a point and write surfaces/<name>")
    _add_volume(p)
    p.add_argument("z", type=float); p.add_argument("y", type=float); p.add_argument("x", type=float)
    p.add_argument("size", type=int, help="side of the patch in voxels")
    p.add_argument("name")
    p.add_argument("--frame", help='"e1z,e1y,e1x;e2z,e2y,e2x"')
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("flatten", help="isometric flattening of surfaces/<name>")
    p.add_argument("name")
    p.add_argument("--smoothing", type=float)
    p.set_defaults(func=cmd_flatten)

    p = sub.add_parser("render", help="render surfaces/<name> into renders/<name>/ct.zarr")
    p.add_argument("name")
    _add_volume(p)
    p.add_argument("--normals", default="frame", choices=["frame", "umbilicus", "gradient"])
    p.add_argument("--umbilicus", help="umbilicus json (for --normals umbilicus)")
    p.add_argument("--frame", help='"e1z,e1y,e1x;e2z,e2y,e2x" (for --normals frame)')
    p.add_argument("--block", type=int, default=768)
    p.add_argument("--box", action="store_true", help="read bounding boxes instead of the exact chunks crossed")
    p.add_argument("--count-only", action="store_true", help="download nothing, report the network cost")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("read", help="read ink on renders/<name>/ct.zarr with a registered model")
    p.add_argument("name"); p.add_argument("model")
    p.add_argument("--out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--direction", default="both", choices=["both", "forward", "reverse"])
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--depths", help="comma-separated layer offsets, e.g. -2,0,2: average over shifted windows")
    p.set_defaults(func=cmd_read)

    p = sub.add_parser("triage", help="verdict on a reading pair: reject / below the count / borderline / candidate (see flfn.triage)")
    p.add_argument("a", help="reading, direction A"); p.add_argument("b", help="reading, direction B (reverse)")
    p.add_argument("--um", type=float, required=True, help="micrometres per pixel of the readings")
    p.add_argument("--ct", help="render ct.zarr of the same surface: adds the scan-density condition")
    p.add_argument("--board", help="write a three-panel board (jpg) here")
    p.add_argument("--json", help="write the result (without arrays) here")
    p.add_argument("--model", default="argus-v3", help="model that made the readings: argus-v3 (threshold 190) or reader-v3 (127)")
    p.add_argument("--thr", type=float, help="shape threshold, for another model (uncalibrated)")
    p.add_argument("--min-ratio", type=float, default=1.5, help="witness ratio below which the reading is rejected")
    p.set_defaults(func=cmd_triage)

    pc = sub.add_parser("control", help="controls on readings").add_subparsers(dest="name", required=True)
    p = pc.add_parser("witness", help="reverse-direction witness")
    p.add_argument("a", help="reading, direction A"); p.add_argument("b", help="reading, direction B")
    p.add_argument("--thr", type=float, default=127)
    p.set_defaults(func=ctl_witness)

    def two_readings(p, ct=True):
        p.add_argument("a", help="reading, direction A"); p.add_argument("b", help="reading, direction B")
        if ct:
            p.add_argument("ct", help="render ct.zarr")
        p.add_argument("um", type=float, help="micrometres per pixel")

    p = pc.add_parser("shapes", help="strict shape count, best 4 cm2 square, rows")
    two_readings(p)
    p.add_argument("--thr", type=float, default=190)
    p.add_argument("--angle", type=float, help="predicted line angle (unflipped image, degrees)")
    p.add_argument("--geometry", help="tifxyz or surface folder, for the predicted line angle")
    p.add_argument("--board", help="write a review board (jpg) here")
    p.add_argument("--upright", action="store_true", help="do not mirror the board (see flfn.viz.orientation)")
    p.set_defaults(func=ctl_shapes)

    p = pc.add_parser("scan-contrast", aliases=["scan_contrast"], help="scan density under shapes vs neighbouring papyrus")
    p.add_argument("ct"); p.add_argument("reading"); p.add_argument("thr", type=float); p.add_argument("um", type=float)
    p.add_argument("--figure", help="outline figure (jpg)")
    p.add_argument("--window", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--board", help="section board on --window (jpg)")
    p.add_argument("--upright", action="store_true")
    p.set_defaults(func=ctl_scan_contrast)

    p = pc.add_parser("banding", help="writing-line test with angle sweep")
    p.add_argument("geometry", help="folder with P.npy/present.npy, or tifxyz folder")
    p.add_argument("inked"); p.add_argument("--witness")
    p.add_argument("--thr", type=float, default=127)
    p.add_argument("--umbilicus", help="umbilicus json, for the predicted angle")
    p.set_defaults(func=ctl_banding)

    p = pc.add_parser("cross-section", aliases=["cross_section"], help="fine scan cross-sections through a point")
    _add_volume(p)
    p.add_argument("half_width", type=int); p.add_argument("half_depth", type=int)
    p.add_argument("--point", type=float, nargs=3, metavar=("Z", "Y", "X"))
    p.add_argument("--frame", help='"e1z,e1y,e1x;e2z,e2y,e2x" with --point')
    p.add_argument("--segment", nargs=3, metavar=("TIFXYZ", "ROW", "COL"), help="point and frame at a reading pixel of a tifxyz segment")
    p.add_argument("--surface", help="point and frame at the centre of this grid (also traced first)")
    p.add_argument("--trace", nargs="*", default=[], help="grids to trace: P_<q>.npy, <tile folder>:<q>, surface folder or name")
    p.add_argument("--prefix", default="section"); p.add_argument("--out")
    p.add_argument("--count-only", action="store_true", help="count chunks and MB to read, download nothing")
    p.set_defaults(func=ctl_cross_section)

    p = pc.add_parser("cross-layer", aliases=["cross_layer"], help="same shape at the same place on other sheets")
    p.add_argument("um", type=float)
    p.add_argument("--ref", nargs=3, action="append", default=[], metavar=("A", "B", "GRID"), help="reference readings and grid")
    p.add_argument("--surface", nargs=3, action="append", default=[], metavar=("A", "B", "GRID"), help="surfaces to compare")
    p.add_argument("--min-mm2", type=float, default=0.25)
    p.set_defaults(func=ctl_cross_layer)

    p = pc.add_parser("fibres", help="reading vs papyrus texture")
    two_readings(p)
    p.add_argument("--board"); p.add_argument("--upright", action="store_true")
    p.set_defaults(func=ctl_fibres)

    pe = sub.add_parser("eval", help="comparisons with known ink").add_subparsers(dest="name", required=True)
    p = pe.add_parser("reference", help="correlation with an official reading carried onto our surface")
    p.add_argument("official_tifxyz"); p.add_argument("official_reading"); p.add_argument("surface", help="folder with P.npy, present.npy")
    p.add_argument("reading")
    p.set_defaults(func=ev_reference)
    p = pe.add_parser("similarity", help="best-shift similarity of two flat readings")
    p.add_argument("ours"); p.add_argument("official")
    p.add_argument("--max-shift", type=int, default=120); p.add_argument("--no-mirror", action="store_true")
    p.set_defaults(func=ev_similarity)
    p = pe.add_parser("stroke-width", help="median stroke width and edge spread")
    p.add_argument("reading"); p.add_argument("--thr", type=float, default=127); p.add_argument("--um", type=float, required=True)
    p.set_defaults(func=ev_stroke_width)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
