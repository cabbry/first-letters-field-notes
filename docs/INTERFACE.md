# Internal interface (for the rewrite; will be folded into the README)

Package `flfn` ("first letters field notes"). Python 3.11+, numpy, scipy, zarr (v2 and v3 readers), tifffile, numcodecs, Pillow.
Ink inference uses villa's `vesuvius` package (`python -m vesuvius.ink_detection.inference.infer`) as an external tool.
Code, comments and docstrings in English. No scroll id, volume id, coordinate or path specific to one machine anywhere in the package:
everything comes from arguments or `flfn.config`.

## Data layout under `config.DATA`

```
surfaces/<name>/           one traced surface
    P.npy                  float32 (3, H, W), points (z, y, x) in voxels, at half resolution (one point per 2 voxels along the sheet)
    present.npy            bool (H, W)
    x.tif y.tif z.tif      tifxyz nodes every NODE_STEP voxels, meta.json with "scale": [1/NODE_STEP, 1/NODE_STEP], "volume": {...}
    meta.json
surfaces/<name>_flat/      same, after isometric flattening (mesh.flatten)
renders/<name>/ct.zarr     group "0": uint8 (LAYERS, Hf, Wf) at full resolution, layer LAYERS//2 = the surface
readings/<name>/<model>.tif, <model>_reverse.tif   uint8 (Hf, Wf), the two directions (A = along +normal, B = reverse)
tiles/<name>/              tile tracking output (P_<q>.npy, present_<q>.npy, tiles.json)
```

## Modules and public functions (signatures to respect)

`flfn.config` — written. `Volume(scroll, volume_id, voxel_um)`, `DATA`, `CACHE`, `CKPT`, `PYTHON`, `NODE_STEP=20`, `HALF_OFFSET=5`, `LAYERS=31`, `out_dir()`, `checkpoint()`.

`flfn.remote` (from remote_zarr.py, s3get.py, tuiles.find_paths)
- `class Level(prefix: str, level: int = 0, cache: str | None = config.CACHE)`: `.shape`, `.chunks`, `.dtype`, `.read(z0, z1, y0, y1, x0, x1) -> ndarray`, `.present(...)`, `.stats() -> dict(network_bytes, cache_hits, ...)`.
- `list_keys(prefix)`, `list_dirs(prefix)`, `fetch(key, dest)`.
- `find_paths(vol: Volume, surface_pattern: str = "surface-m7") -> (surface_prediction_prefix, scan_prefix)`.

`flfn.sampling` (from grand2.read_frame/sample, tuiles.fit_tile, rend_cache.traverses/echantillon, d1L_coupe_fine.lit_tranche)
- `fit_frame(surface_cube, center) -> (center, e1, e2, n)` local plane frame.
- `read_frame(level, c0, e_u, e_v, n, us, vs, ws) -> ndarray (U, V, W)` trilinear sampling, reads the bounding box.
- `chunks_crossed(level, points) -> set` and `read_points(level, points, count_only=False) -> (values | None, n_chunks)`: only the chunks the points cross (exact mode, and a "count" mode that downloads nothing).
- `sample_layers(level, P, normals, layers=LAYERS, block=768) -> ndarray (layers, H, W)`.

`flfn.tracking` (from suivi_diag.slopes, suivi_morceaux.*, grand2.track, etend, d1_carreaux)
- `structure_slopes(S) -> ...`, `track_ridge(S, ...)` (strict tracking, welded-zone crossing by continuous edge, hole filling, piece voting).
- `track_surface(vol: Volume, center_zyx, size_vox, frame=None, curved=True, tile=768, half=384, sigma=...) -> (P, normals, present)` all settings as arguments, no environment variables, no module globals mutated.
- `track_to_surface(vol, center_zyx, size_vox, name, frame=None) -> str` writes `surfaces/<name>` (P.npy, present.npy, tifxyz, meta.json).
- `tiles_along(guide_surface_dir, vol, name, step=768) -> list` tiles along a guide mesh, with normal offset to the guide.

`flfn.mesh` (from gros.py tifxyz writer, aplat.py, e1_sous_maillage.py, grand2.mesh_gap)
- `read_tifxyz(dir) -> (P_nodes (3,h,w) zyx, present, meta)`, `write_tifxyz(dir, P_nodes, present, meta)`.
- `pixel_to_node(i, j, half=True)` / `node_to_pixel(...)`: THE single implementation of the +5 offset.
- `flatten(name, smoothing=0.0) -> str` isometric flattening (springs on edges, diagonals and 2-steps, L-BFGS), writes `surfaces/<name>_flat`.
- `mesh_gap(P, other_tifxyz_dir) -> ndarray` distance of each point to another mesh.
- `crop_tifxyz(src, dst, rows, cols)`.

`flfn.render` (from rend_cache.py, grand2.write_mosaic, assemble.py)
- `render(name, vol, normals="frame"|"umbilicus"|"gradient", umbilicus=None, block=768, exact=True, count_only=False) -> str` writes `renders/<name>/ct.zarr` from `surfaces/<name>`; prints network cost; count_only downloads nothing.
- `assemble_tiles(tile_dir) -> ndarray`.

`flfn.ink` (one launcher instead of eight copies)
- `MODELS`: registry {name: dict(checkpoint relative path, sha256, layers (start, count), licence, url)} for reader-v3, argus-v3, ink_9um, reader-v2, dense-native; TRACE and A-hn listed with licence "non-commercial, not redistributed".
- `safe_load_checkpoint(path) -> path` re-saves a third-party .pth after `torch.load(weights_only=True)` (villa loads with weights_only=False).
- `run_infer(ct_zarr, model, out_tif, device="cpu", direction="both", tta_mirror=True, layers=None, extra_args=()) -> (out_a, out_b)`.
- `read_depths(name, model, offsets=(-2, 0, 2)) -> str` average over shifted layer windows.
- `mask_off_surface(reading, ct)` post-hoc: zero where every selected layer is zero (villa main has no such flag).

`flfn.evaluate` (from b2_w035.reference, b4_ensemble.noter, e1_compare)
- `reference_on_grid(official_tifxyz, official_reading, P, present, offset=HALF_OFFSET, max_lateral=3) -> (ref, good, present)`.
- `correlate(reading, ref, mask, smooth=2) -> float`, `block_diff(a, b, ref, mask, block=150) -> (mean, se, n)`.
- `zscore_ensemble(readings, mask)`, `geometric_pair(a, b)`.
- `similarity(ours, official, max_shift=120, mirror=True) -> float`, `stroke_width(reading, threshold, um)`, `edge_spread(...)`.

`flfn.controls` (package)
- `witness.py`: `marked_fraction(reading, mask, thr)`, `witness_ratio(a, b, mask, thr)` — the reverse-direction witness, the only control that held on public data.
- `shapes.py` (from g2_tri / n14 / n16): connected shapes, size rule (1.5–4.5 mm, 1–8 mm²), witness overlap < 20 %, `strict_count(reading, witness, ct, um)`, `rows(...)`.
- `scan_contrast.py` (from e3_formes, e3_sous_traits): per-shape scan density vs. surrounding papyrus.
- `banding.py` (from d1_bandes_angle + pd_lignes): writing-line test with angle sweep and witness; geometry from P.npy or tifxyz.
- `cross_section.py` (from d1L_coupe_fine): fine cross-sections, coherence / orientation / void index, count mode.
- `cross_layer.py` (from f2_formes_ref, f2_rapproche): same shape at the same place on sheets > 30 voxels apart, random-shift test.
- `fibres.py` (from d1_fibres): reading vs. papyrus texture correlation.
Each control module's docstring states how it behaved on public data (see the measurement table in the report): only `witness` and `shapes` separated known ink from public false positives.

`flfn.triage`: `triage(a, b, um, model="argus-v3", ct=None, thr_shapes=None) -> dict(verdict, reasons, ratio, strict, best_square, ...)`,
`board(result, um, path)`, `summary(result)`; `SHAPE_THRESHOLD` per model, `CALIBRATION` (public-data numbers).

`flfn.viz`: `stretch(img, p_lo=1, p_hi=99.9)`, `board(images, titles)`, `orientation(P, direction) -> needs_mirror: bool` (the mirror rule).

`flfn.cli`: `python -m flfn <command>` with `track`, `flatten`, `render`, `read`, `triage`, `control <name>`, `eval <name>`.
