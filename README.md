# First Letters field notes

What a month of trying to find first letters on unread Herculaneum scrolls taught us, measured on public data, with the code that produced
every number. This is a field report, not a discovery: nothing here was read on an unread scroll.

## What the project gains

- **A one-command triage of any ink reading.** `python -m flfn triage` takes one surface read in both directions and answers *reject*,
  *below the count*, *borderline* or *candidate*, with the numbers and a board ([section 1](#1-triage-one-command-one-verdict)). On public
  data it puts the PHerc. 846B prize window (16 strict shapes in its best 4 cm² with Argus V3, 13 with reader-v3) and the whole w035 segment
  (18) in *candidate*, and none of 28 published PHerc. 0800 and 1203 segments, read by two models, above 7. Teams can check a reading
  before they submit it; reviewers can sort submissions before a papyrologist spends time on them.
- **A chain from one seed point to an ink map, on a laptop, checked against the winners' own segments.** Our sheet lands within
  0.0–1.4 voxels of the PHerc. 306B and 343 winning meshes, our reading reproduces their letters (similarity 0.93–0.97), and the 846B
  prize window comes out at r = 0.96 ([section 2](#2-from-a-seed-point-to-an-ink-map-on-cpu)).
- **A measured answer to "which ink model?".** Six model families score 0.52–0.54 on the same known ink; the best ensemble adds +0.045,
  an optimistic figure. Choose by licence, speed and threshold behaviour, not by score ([section 3](#3-ten-ink-model-families-on-known-ink)).
- **Five false-positive checks tested against public false positives.** Two held (the reverse-direction witness, as a rejection rule, and
  the size rule); three that looked convincing did not. Others need not rebuild them ([section 4](#4-model-free-false-positive-controls-what-held-on-public-data)).
- **Three silent pitfalls, fixed in one place each.** A left-right mirror, a 10-voxel offset that swaps the ranking of two models, and a
  threshold of 190 that erases reader-v3's letters (the triage applies a threshold per model). Plus a safety fix: villa opens third-party
  checkpoints with `weights_only=False` ([section 6](#6-pitfalls-and-costs)).
- **A catalogue of what did not help, each with its number**, and the lesson behind it: 10 random cm² do not rank a scroll, the surface you
  read decides ([section 5](#5-what-did-not-help-with-numbers)).

Everything runs on a laptop without a GPU (an RTX 2080 helps but is not required). All data is from the Vesuvius Challenge open-data
bucket and Hugging Face.

> Status: December 2026. Figures are made from public data by `scripts/make_figures.py` and `python -m flfn triage --board`.

## 1. Triage: one command, one verdict

```
python -m flfn triage <reading A>.tif <reading B>.tif --um 9.362 --model argus-v3 [--ct renders/<name>/ct.zarr] --board triage.jpg
```

The input is what villa's inference writes with `--direction both`: the same surface read along the normal and in reverse, by any
renderer. `--model` sets the shape threshold (190 for Argus V3, 127 for reader-v3, whose outputs are darker; another model needs `--thr`
and its own calibration). `--ct` adds the scan-density condition when the render is at hand.

The verdict combines the two checks that held in section 4:

1. **Reject** when the witness (reverse direction) marks almost as much as the inked direction: ratio below 1.5 at 127.
2. Otherwise count **strict shapes**: 1.5–4.5 mm long, 1–8 mm², marked less than 20 % by the witness (and, with `--ct`, not on less dense
   material). The best 20 × 20 mm square decides: **candidate** at 10 or more (the prize asks for 10 letters in 4 cm²), **borderline**
   at 7–9, **below the count** under 7.

| Reading | Model, threshold | Scan control | Best 4 cm² square | Verdict |
|---|---|---|---|---|
| PHerc. 846B prize window (4.0 cm²) | Argus V3, 190 | no | 16 | candidate |
| PHerc. 846B prize window | reader-v3, 127 | yes | 13 | candidate |
| w035, whole published segment (PHerc. 0139, 22 cm²) | reader-v3, 127 | no | 18 | candidate |
| 6 published PHerc. 0800 segments (0.4–2.3 cm²) | Argus V3, 190 | yes | 0–5 | 1 reject, 5 below |
| same | reader-v3, 127 | yes | 0–7 | 2 reject, 3 below, **1 borderline** |
| 22 published PHerc. 1203 segments (2.8–15 cm²) | Argus V3, 190 | yes | 0–5 | 14 reject, 8 below |
| same | reader-v3, 127 | yes | 0–6 | 11 reject, 11 below |
| PHerc. 0813 (2 renders) and 0358 (1 render) | reader-v3, 127 | yes | 0–6 | below |

![Triage board, PHerc. 846B prize window](docs/figures/triage_846B.jpg)
*`python -m flfn triage` on the PHerc. 846B prize window read by Argus V3: inked direction, witness at the same levels, strict shapes
(green) in the best 4 cm² square (blue).*

![Triage board, a published PHerc. 1203 segment](docs/figures/triage_1203.jpg)
*The same command on a published PHerc. 1203 segment with its render: the witness ratio passes (4.9) but only 4 strict shapes fit in the
best square.*

**Limits, stated plainly.**
- The thresholds were set on these same data. The gap (13–18 against at most 7) is real, but this is not an independent test.
- A *candidate* is a surface worth a papyrologist's time, not a reading. Nothing is named.
- The witness ratio alone does not separate segment by segment: three of the 1203 and 0800 false positives score 4.5–6.2 with Argus V3,
  while our 2.4 cm² w035 render scores 1.95. It only rejects.
- A surface under 4 cm² cannot fill the square: our 2.4 cm² w035 render, real ink, is *below the count*. The board says so.

## 2. From a seed point to an ink map, on CPU

```
V="--scroll PHerc0139 --volume-id 20250728140407 --voxel-um 9.362"
python -m flfn track   $V <z> <y> <x> <size> <name>          # sheet tracking around a point -> surfaces/<name>
python -m flfn flatten <name>                                # isometric flattening -> surfaces/<name>_flat
python -m flfn render  $V <name>_flat --count-only           # network cost, downloads nothing
python -m flfn render  $V <name>_flat                        # 31 layers along the normal -> renders/<name>_flat/ct.zarr
python -m flfn read    <name>_flat reader-v3                 # both directions -> readings/<name>_flat/
```

**Tracking** fits a plane on the published m7 surface prediction around the seed, removes welded zones (more than 5 voxels thick along the
normal), follows the ridge strictly in order of distance with slopes from the structure tensor, crosses welds by their continuous edge, then
refits the frame (up to three passes). The curved frame fits a second-order surface and lifts the ±200-voxel limit of a plane.
**Flattening** solves springs on edges, diagonals and 2-steps with L-BFGS (11 s for 2 cm²). **Rendering** reads only the scan chunks the
layers cross, through an on-disk chunk cache; `--count` prints the network cost and downloads nothing.

### Validation on prize-winning segments (never seen by reader-v3)

| Scroll, published segment | Gap between our sheet and the winner's mesh | Similarity of our reading to the official one |
|---|---|---|
| PHerc. 306B, `20261028110559-w074own_touchup_V5Rc` | 0.0–0.2 voxel | 0.93 on fully covered tiles |
| PHerc. 343, `20261007213123-concat_w047-w048_R5B2_z9500-11000` | 0.1–1.4 voxel | 0.95 and 0.97 |

![PHerc. 306B: official reading, our reading, our witness](docs/figures/e1_306B.jpg)
*PHerc. 306B. Top: the official reader-v3 reading on the winner's mesh. Middle: this chain at the same place, from our own sheet tracking.
Bottom: our reverse direction (witness). The fourth tile lies off the line of writing.*

![PHerc. 343: official reading, our reading, our witness](docs/figures/e1_343.jpg)
*PHerc. 343, same layout.*

The reverse direction is empty on both. Our strokes are thicker (579–734 µm against 469–491 µm in the official readings) because we read with
mirror test-time augmentation.

On the 4 cm² PHerc. 846B prize window (mesh and discovery by Brian Koenders), rendering the winner's mesh with this chain and reading it with reader-v3 reproduces the winning
reading at **r = 0.962** (percentiles 1/50/90/99: 56/67/149/205 for the winner, 56/68/147/205 for us).

### End-to-end check of this package

`scripts/reproduce_w035.py` renders a 2.4 cm² traced surface of w035 with `flfn.render` (678 MiB read from the bucket, 14 min on the
laptop), reads it with reader-v3 (19 min) and scores it: **0.563** in the inked direction (0.686 within 3 voxels of the official mesh),
**−0.058** in the reverse direction. The same surface rendered with `vc_render_tifxyz` scored 0.541.

![w035: known ink, our reading, witness](docs/figures/w035_end_to_end.jpg)
*w035 (PHerc. 0139). Left: the official prediction reported on our grid. Middle: this package's render read by reader-v3. Right: the
witness.*

### Against the automatic tracer (one seed on w035, an example, not a statistic)

| | `vc_grow_seg_from_seed`, 60 generations | This tracker, 1.8 cm |
|---|---|---|
| Time | 9 min | 10 min |
| Points within 3 voxels of the official mesh | 53 % | 63 % |
| Correlation with known ink | 0.23 | 0.54 |

### Costs

- Laptop, 20 cores, no NVIDIA GPU: reader-v3 without mirrors reads 2.5 cm² in 37–50 s; on the 846B window, scan reading 144 s, reader-v3
  800 s, Argus V3 724 s. Argus V3 on published segments: 81–97 s per million image pixels.
- RTX 2080 (8 GB): about 2.3 times faster than the laptop for the same output.
- Network: one scan chunk is 2.00 MB (128³ voxels, uncompressed). A 4 cm² render reads 1.4–2.1 GB without cache.

## 3. Ten ink-model families on known ink

Correlation of each model's reading with the official w035 prediction, on our own 2.4 cm² render of w035 (26 blocks of 2.8 mm):

| Model | Known ink | Within 3 voxels of the official mesh | Marked > 0.5, direction A / B |
|---|---|---|---|
| reader-v3, mirror TTA | **0.541** | 0.664 | 10.8 / 5.2 % |
| Argus V3 (centre / mean of −2, 0, +2) | 0.538 / 0.541 | 0.654 / 0.658 | 14.5 / 7.4 % |
| Studio (layers 7–22) | 0.537 | 0.646 | 12.4 / 6.6 % |
| `dense9um-all7` | 0.533 | 0.686 | 14.0 / 10.1 % |
| dense-native | 0.527 | 0.680 | 14.1 / 10.6 % |
| `ink_9um`, seed 42 | 0.520 | 0.671 | 10.8 / 5.6 % |
| Reader v2 | 0.517 | 0.641 | 7.7 / 3.9 % |
| `cross-scroll` (3 versions) | 0.487 | 0.653 | 17.3 / 9.6 % |
| TRACE v3B | 0.482 | 0.582 | 2.2 / 2.3 % |
| A-hn (8 mm band only) | 0.352 | 0.430 | 12.7 / 3.0 % |
| Hecate (resampled to 9.6 µm) | 0.333 | 0.470 | 5.2 / 6.8 % |

- Argus V3 minus reader-v3, per block: +0.004 ± 0.009 (three-depth mean: +0.014 ± 0.010). No significant difference on w035.
- Six-family z-score ensemble: 0.557 (+0.039 ± 0.012 over reader-v3). Best subset, reader-v3 + `ink_9um` + Studio: 0.574 (+0.045 ± 0.011),
  optimistic because chosen among dozens of combinations. Studio carries the gain: without it the ensemble falls to 0.545.
- Agreement between models: Reader v2 / reader-v3 0.93, dense-native / `dense` 0.92, TRACE / reader-v3 0.83. Adding a near-duplicate adds
  nothing.
- reader-v3 does not care about orientation: upright minus mirrored +0.011 ± 0.013, upright minus upside-down +0.007 ± 0.016. It cannot
  tell you where the top of the text is.

**Caveat, written in bold on purpose: w035 is not an independent test.** reader-v3 was trained on 34 segments of PHerc. 0139 including w035;
`ink_9um` and `cross` contain w035; Reader v2, dense-native and TRACE cite PHerc. 0139. These scores validate the surface and the
rendering, not reading an unknown scroll. The independent validation is section 2 (306B and 343).

| Model | Source | Licence | sha256 |
|---|---|---|---|
| reader-v3 | github.com/DomRusso2/reader-v3 | MIT | `ea405417…984d8a` (our copy) |
| Argus V3 | ruiconte/argus-v3 | MIT | `2d887d2b…89bbe3` (published) |
| Reader v2 | domenicor046/reader-v2 | MIT | `654ec5ac…d3a6` (published) |
| dense-native | Nieuwlaar/ink9um-dense-native | MIT | `d3d95dc4…fc6d` (published) |
| TRACE v3B | Jashann/vesuvius-scrolling | CC BY-NC-SA 4.0 | none published |
| A-hn | Prodigle (PHerc. 306B fine-tune) | CC BY-NC 4.0 | published |

Non-commercial weights are listed, never redistributed. Villa's inference opens `.pth` files with `weights_only=False`, which executes their
content: `flfn.ink.safe_load_checkpoint` re-saves third-party checkpoints with `weights_only=True` before use.

## 4. Model-free false-positive controls: what held on public data

During development we built five checks that do not use any model. On public data, **three of them failed to separate real ink from false
positives.** We report them anyway, with the numbers, because they look convincing and others will be tempted to build them.

Reference material: real ink from PHerc. 846B (prize window), 306B and 343 (winners' segments) and w035; public false positives from
published PHerc. 0800 and 1203 segments read by Argus V3 (marked as much or more in the reverse direction), and a PHerc. 0813 render showing
clouds and oblique bars.

### Held: the witness (reverse direction)

| Reading | Marked, inked direction | Marked, witness |
|---|---|---|
| PHerc. 846B prize window, Argus V3 | 25.6 % | 4.4 % |
| w035, reader-v3 | 10.8 % | 5.2 % |
| PHerc. 0800 and 1203 false positives, Argus V3 | 18–29 % | 19–47 % |

![Witness on real ink and on public false positives](docs/figures/witness.jpg)
*Argus V3, both directions of the same render, same levels per row. Top: the PHerc. 846B prize window. Middle and bottom: published
PHerc. 0800 and 1203 segments, where the reverse direction is marked more than the "inked" one.*

When the witness marks as much as the inked direction, it is not ink. **Limit:** the PHerc. 0813 render passes the witness (19.6 % against
1.0 %) without showing writing. The witness rejects; it does not prove.

**Segment by segment, the ratio alone does not separate.** Over all 28 published PHerc. 0800 and 1203 segments read by Argus V3, the ratio
runs from 1.0 to 6.2; three false positives score 4.5–6.2, above our 2.4 cm² w035 render (1.95). Below 1.5 it rejects safely (no real
ink we measured fell there); above, it says nothing. That is why the triage uses it only to reject.

### Held: the size rule

A shape counts when it is 1.5–4.5 mm long, 1–8 mm², and marked less than 20 % by the witness. On the 846B prize window: 16 strict shapes in
4 cm², **4.0 per cm²**. Without the upper size bound, a public PHerc. 1203 segment gave 11 "letter-sized" shapes that were in fact masses of
7.7–53 mm² also marked 43–67 % by the witness.

### Did not hold: scan density under the strokes (`flfn.controls.scan_contrast`)

| Reading (Argus V3, threshold 190) | Median density, shape − surrounding papyrus | Read surface graded "sound" |
|---|---|---|
| PHerc. 846B prize window | +0.1 % | 76 % |
| PHerc. 0800, three segments, both directions | −0.4 to +5.5 % | 80–100 % |
| PHerc. 1203 segment, both directions | +0.8 / +3.7 % | 96 / 97 % |

![Scan density under the shapes of the 846B prize window](docs/figures/scan_contrast_846B.jpg)
*PHerc. 846B prize window, Argus V3 > 190: each shape outlined by the scan density under it relative to the surrounding papyrus (green above
−2 %, orange −2 to −5 %, red below −5 %). The red shape at the bottom is real writing too. The same figure for a PHerc. 0800 false positive
([scan_contrast_0800.jpg](docs/figures/scan_contrast_0800.jpg)) is entirely green.*

Real ink sits on papyrus as dense as its surroundings (w035 +0.6 %, 306B +2.2 %). The public false positives sit on denser material, not on
voids: the check only catches strokes drawn over delaminations.

### Did not hold: the writing-line test (`flfn.controls.banding`)

Ratio of the marking contrast across lines to along them (above 1: banded like lines of writing):

| Reading | Inked | Witness |
|---|---|---|
| w035, reader-v3 | 2.41 | 1.06 |
| PHerc. 306B / 343 winners' segments, reader-v3 | 1.41 / 1.53 | — |
| PHerc. 846B prize window, reader-v3 | 0.78 (1.47 at −10°) | 0.96 |
| **PHerc. 0800 false positive** | **1.73** (3.09 at −40°) | 0.95 |
| Other PHerc. 0800 and 1203 false positives | 0.52–0.95 | 0.34–0.79 |

A false positive beats prize-winning writing.

### Did not hold: fine cross-sections (`flfn.controls.cross_section`)

Coherence of local orientation and angle between sheets and the traced surface, on full-resolution slices through the point:

| Point | Coherence (along winding / axis) | Orientation gap |
|---|---|---|
| PHerc. 846B prize window | 0.54 / 0.68 | 5° / 3° |
| PHerc. 306B and 343 winners' lines | 0.66–0.80 | 3–8° |
| PHerc. 0800 and 1203 false positives | 0.44–0.64 | 4–7° |
| PHerc. 0813 render (no writing visible) | 0.78 / 0.76 | 5–6° |

### Not validated on known ink

`flfn.controls.cross_layer` (the same shape at the same place on sheets more than 30 voxels apart is not ink of that sheet) and
`flfn.controls.fibres` (does the reading follow the papyrus texture?) were never calibrated on known ink. On six stacked PHerc. 0800 sheets,
0 of 29 shape pairs 8–16 voxels apart and 8 of 130 pairs 30–60 voxels apart reread above chance.

## 5. What did not help (with numbers)

| Idea | Result |
|---|---|
| Sweeping the reading depth ±7 voxels (w035) | best +0.006 at +2, noise ±0.013; the surface is already centred |
| Keeping only depth-stable shapes | false positives as stable as ink (corr4 0.93–0.98); no threshold keeps 90 % of ink and removes them |
| Studio reading settings (stride, 8 orientations, depth, scale, intensity) | +0.015 at best, for 8 times the time |
| Smoothing the surface | +0.002 |
| Fine-tuning reader-v3 on machine labels (agreement of two models, three seeds) | −0.05 on held-out tiles of w035 |
| Self-training Studio on its own pseudo-labels | 0.655 against 0.684 |
| Averaging overlapping tile readings | +0.026 ± 0.014; overlapping readings agree at 0.96, they are not independent |
| Random tiles on 12 unread scrolls (reader-v3 and Studio) | no line of writing anywhere |
| Argus V3 on 28 published PHerc. 0800 and 1203 segments (133 cm²) | at most 5 strict shapes in 4 cm² |
| 18 automatically traced surfaces on five scrolls, 14 `ink_9um` versions | blots |

**The lesson behind the last three rows:** with the strict rule, random tiles gave 0.63 shapes per cm² on PHerc. 846B and 0.31 on 846A, both
awarded since, in the middle of the unread scrolls (0175A 0.41, 0175B 0.37, 0358 0.17, 0483A 0.14, 0813 0.12, 0483B, 0490A, 0490B, 1218 at
0). The winning 846B area is 19.7 cm² out of 6 064 cm² (0.3 %). Ten random square centimetres do not rank a scroll; the surface you read
decides.

## 6. Pitfalls and costs

- **Left-right mirror.** `e2 = cross(normal, e1)` on vectors stored as (z, y, x) produces a mirrored image. General rule (checked on 846B and
  w035): a flat image is upright when the direction in which the model reads ink is opposite to `cross(d/drow, d/dcol)` computed in
  (z, y, x), mirrored otherwise (`flfn.viz.orientation`). Only symmetric letters survive a mirror.
- **10-voxel offset.** Our flattening takes tifxyz nodes at cell centres (`P[5 + 10 n]` at half resolution) while the renderer puts node n at
  pixel 20 n. Uncorrected, every score drops by about 0.035 and **reader-v3 and Studio swap ranks** (0.505 / 0.515 instead of 0.541 / 0.537)
  because the offset penalises the model with the finest strokes. The offset lives in one function: `flfn.mesh.pixel_to_node`.
- **Threshold 190 on reader-v3.** On the published winning reading of PHerc. 846B (Brian Koenders) the background is 67 and the maximum 231:
  9.4 % of the surface is above 127 but only 1.8 % above 190. Counting at 190 finds 7 shapes, at 127 finds 51. Look at the raw output
  stretched between percentiles 1 and 99.9 first. The triage uses 127 for reader-v3: at 190 the 846B prize window keeps 4 strict shapes, at 127 it keeps 13.

  ![Our reading of the PHerc. 846B prize window at two thresholds](docs/figures/threshold_846B.jpg)
  *The PHerc. 846B prize window (winner's mesh, our render, reader-v3 with mirror TTA): raw output, then what survives thresholds 127 and
  190. The letters that won the prize largely disappear at 190.*
- **Remote scan without cache.** Each tracking refit re-reads the same area. `flfn.remote.Level` caches every chunk on disk (a re-read takes
  0.01 s instead of 1 s) and the renderer reads only the chunks the layers cross: 494 chunks instead of 726 on the 846B window, identical image
  to the voxel. `vc_render_tifxyz` does not use such a cache.
- **Old disks corrupt silently.** On a 61 689-hour disk, cached chunks changed without any system event. Compare cached chunks with the
  bucket's MD5 (HEAD requests only) before any reading that matters.
- **HerculeX 1.6** (`adambetka2/HerculeX`, MIT): `run.sh` line 133 returns 1 when the Studio engine already exists (should be `return 0`), and
  `unroll/atlas_plan.py` uses `deque` without importing it. Its reader keeps only the near face: no witness.
- **Spiral fitting on a CPU without AVX** (Pentium G4400): the prebuilt `kornia_rs` wheel kills Python with an illegal instruction when
  `tracks.py` is imported. An empty module of the same name earlier on `PYTHONPATH` is enough while tracks are not used.
- **Villa loads checkpoints with `weights_only=False`.** See section 3.

## Reproduce

```
pip install -e .[eval,test]           # plus villa's `vesuvius` package for ink inference
set FLFN_DATA=...   FLFN_CKPT=...     # data root and checkpoint folder
python scripts/reproduce_w035.py <surface> <official w035 tifxyz> <official w035 prediction> --count
python -m flfn triage <A>.tif <B>.tif --um 9.362 --model argus-v3 --board triage.jpg   # verdict on any reading pair
python -m pytest tests                # 35 synthetic tests, no network
```

`python -m flfn --help` lists every command. `docs/INTERFACE.md` describes the modules.

## Credits

The PHerc. 306B, 343 and 846B comparisons rest on the winners' published meshes and readings: the First Letters prize winners of
October and November 2026, including Brian Koenders for PHerc. 846B. Every figure in this repository shows our own renders and readings,
except the top rows of the 306B and 343 figures, which show the official readings published on the open-data bucket. Scans, segments and
surface predictions are from the Vesuvius Challenge open data.

## Licence

MIT for the code in this repository. The figures derive from the Vesuvius Challenge open data and follow its licence (check the data
terms before reuse). Model weights belong to their authors and are not included.
