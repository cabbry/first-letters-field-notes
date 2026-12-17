"""End-to-end check on known ink: render a traced surface of PHerc. 0139 segment w035, read it with reader-v3 and correlate the reading
with the official w035 ink prediction.

  python scripts/reproduce_w035.py <surface name> <official w035 tifxyz dir> <official w035 prediction tif> [--count] [--device cpu|cuda]
         [--normals gradient|frame] [--frame "e1z,e1y,e1x;e2z,e2y,e2x"]

The surface must already be in <FLFN_DATA>/surfaces/<name> (P.npy, present.npy), e.g. from `python -m flfn track` + `flatten`.
With --count nothing is downloaded: the number of scan chunks to read (and those missing from the cache) is printed.
"""
import argparse
import os
import time

import numpy as np
import tifffile

from flfn import config, evaluate, ink, render
from flfn.config import Volume

W035 = Volume("PHerc0139", "20250728140407", 9.362)

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("official_mesh"); ap.add_argument("official_pred")
ap.add_argument("--count", action="store_true"); ap.add_argument("--device", default="cpu")
ap.add_argument("--normals", default="gradient"); ap.add_argument("--frame", default=None)
ap.add_argument("--model", default="reader-v3")
a = ap.parse_args()
frame = None
if a.frame:
    frame = tuple(np.array([float(v) for v in p.split(",")]) for p in a.frame.split(";"))

t0 = time.time()
if a.count:
    print(render.render(a.name, W035, normals=a.normals, frame=frame, count_only=True))
    raise SystemExit
ct = render.render(a.name, W035, normals=a.normals, frame=frame)
print("rendered %s in %.0f s" % (ct, time.time() - t0))
out = os.path.join(config.out_dir("readings", a.name), a.model + ".tif")
fa, fb = ink.run_infer(ct, a.model, out, device=a.device)
print("read in %.0f s" % (time.time() - t0))
sd = os.path.join(config.DATA, "surfaces", a.name)
P = np.load(os.path.join(sd, "P.npy")); pr = np.load(os.path.join(sd, "present.npy")).astype(bool)
ref, good, near = evaluate.reference_on_grid(a.official_mesh, tifffile.imread(a.official_pred), P, pr)
for lab, f in (("A", fa), ("B", fb)):
    r = tifffile.imread(f).astype(np.float32) / 255
    print("direction %s: correlation with known ink %.3f (within 3 voxels of the official mesh %.3f)" % (
        lab, evaluate.correlate(r, ref, good), evaluate.correlate(r, ref, near)))
