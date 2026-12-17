"""Ink reading of a rendered surface volume with villa's ink inference (``python -m vesuvius.ink_detection.inference.infer``).

One launcher (``run_infer``) with the settings used throughout the field notes: overlap 0.5, Hann blending, mirror test-time augmentation,
both directions (A = forward, along +normal; B = reverse, written as ``<out>_reverse.tif``), no compilation.

Villa's main branch has no ``--mask-off-surface`` flag; ``mask_off_surface`` applies the same rule afterwards. It is exact: that flag only
gives zero blend weight to pixels that are zero in every selected layer, so it changes nothing elsewhere.

Third-party checkpoints are never loaded with ``weights_only=False`` here: ``safe_load_checkpoint`` re-saves tensors and plain configuration
only, and villa then loads that clean copy.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from typing import Sequence

import numpy as np
import tifffile
import zarr

from flfn import config

CHECK_UPSTREAM = "check upstream"
NON_COMMERCIAL = "non-commercial, not redistributed"

# layers = (start, count): the model's input window on a LAYERS-layer render (None: villa's default centre crop).
# sha256_source: "published" (author's model card) or "local copy" (hash of the copy these notes used; no published sum known).
MODELS: dict[str, dict] = {
    "reader-v3": dict(checkpoint="reader-v3/reader-v3.pth", sha256="ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
                      sha256_source="local copy", layers=(7, 17), licence="MIT", url="https://github.com/DomRusso2/reader-v3",
                      batch_size=2),
    "argus-v3": dict(checkpoint="argus-v3/argus-v3.pth", sha256="2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
                     sha256_source="published", layers=(7, 17), licence="MIT", url="ruiconte/argus-v3", batch_size=2,
                     note="fine-tune of reader-v3 on native 9 um scans; its card advises averaging the -2, 0, +2 layer windows (read_depths)"),
    "ink_9um": dict(checkpoint="ink_9um/hybrid_3d2d-seed42/step-075000.pth",
                    sha256="e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab", sha256_source="local copy", layers=None,
                    licence=CHECK_UPSTREAM, url="scrollprize/ink_9um (check upstream)", batch_size=4),
    "reader-v2": dict(checkpoint="reader-v2/reader-v2-step040000.pth", sha256="654ec5acec2b6c4788d9cb326e2f0b8c2c730584949a934ef775db7f6ab5d3a6",
                      sha256_source="published", layers=None, licence=CHECK_UPSTREAM, url=None, batch_size=4),
    "dense-native": dict(checkpoint="dense_native/dense_native_016000.safetensors", config="dense_native/train_dense_native.json", step=16000,
                         sha256="d3d95dc41dcb24ed76b84b5e12ca5dae25d7fb34edf1dfbb93e0186f91e6fc6d", sha256_source="published", layers=None,
                         licence=CHECK_UPSTREAM, url=None, batch_size=4),
    # Listed for reference only: non-commercial licences; this package never downloads, converts or redistributes them.
    "trace-v3B": dict(checkpoint=None, sha256=None, sha256_source="no published sum", layers=None, licence="CC BY-NC-SA 4.0; " + NON_COMMERCIAL,
                      url=None, runnable=False),
    "a-hn": dict(checkpoint=None, sha256=("9a2812843924c50cafaa2b598f62c92ceca9f0d1f5d05b7bbf25764814ec7009",
                                          "5c2740c1f33ee5db73ca97425669607a2ffe4ae9af8b9d09d61f1c43165e60ad",
                                          "a294716b083769e8116d5f8d3cfa6a09378ca5c7e51c32225d04703266ad8ce7"),
                 sha256_source="published (three seeds)", layers=None, licence="CC BY-NC 4.0; " + NON_COMMERCIAL, url=None, runnable=False,
                 note="not a villa checkpoint (own 8 um inference code, 24 layers)"),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def safe_load_checkpoint(path: str, sha256_expected: str | None = None, config_json: str | None = None, step: int = 0,
                         out: str | None = None, check_model: bool = True) -> str:
    """Return a clean copy of a third-party checkpoint for villa's inference (which loads with ``weights_only=False``).

    The file is hashed (and must match ``sha256_expected`` if given), loaded with ``torch.load(weights_only=True)`` (no code from the file
    runs) or ``safetensors`` (configuration then from ``config_json``), and re-saved as ``{"model", "config", "step"}``. With
    ``check_model`` the weights must load strictly into the model its configuration describes. The copy (default ``<stem>.safe.pth``) is
    reused if it already exists."""
    out = out or os.path.splitext(path)[0] + ".safe.pth"
    if os.path.exists(out):
        return out
    if sha256_expected is not None:
        s = sha256(path)
        if s != sha256_expected:
            raise ValueError(f"sha256 mismatch for {path}: {s}")
    import torch
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        if config_json is None:
            raise ValueError("a safetensors checkpoint needs its configuration (config_json)")
        with open(config_json, encoding="utf-8") as f:
            p = {"model": load_file(path), "config": json.load(f), "step": step}
    else:
        p = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(p, dict) or not isinstance(p.get("config"), dict):
        raise ValueError(f"{path}: no configuration in the checkpoint")
    from vesuvius.ink_detection.models.checkpoint import select_inference_weights
    _, state = select_inference_weights(p, source=os.path.basename(path))
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    if check_model:
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.models.model import make_model
        r = make_model(InkConfig.from_mapping(p["config"])).load_state_dict(state, strict=False)
        if r.missing_keys or r.unexpected_keys:
            raise ValueError(f"{path}: weights do not match the described model "
                             f"(missing {r.missing_keys[:3]}, unexpected {r.unexpected_keys[:3]})")
    torch.save({"model": state, "config": p["config"], "step": int(p.get("step", 0) or 0)}, out)
    return out


def model_checkpoint(model: str) -> str:
    """Path of a clean, verified checkpoint for a registry name, or ``model`` itself if it is a file path."""
    if model not in MODELS:
        if os.path.exists(model):
            return model
        raise KeyError(f"unknown model {model!r}; registry: {sorted(MODELS)}")
    m = MODELS[model]
    if not m.get("runnable", True) or m["checkpoint"] is None:
        raise ValueError(f"{model} is listed for reference only ({m['licence']})")
    path = config.checkpoint(*m["checkpoint"].split("/"))
    cfg = config.checkpoint(*m["config"].split("/")) if m.get("config") else None
    return safe_load_checkpoint(path, m["sha256"], config_json=cfg, step=m.get("step", 0))


def selected_layers(depth: int, layers: tuple[int, int] | None = None, model_depth: int | None = None) -> np.ndarray:
    """Layer indices villa reads: window [start, end) clamped (empty -> all), then centre-cropped to the model depth."""
    start, stop = (0, depth) if layers is None else layers
    start, stop = (start + depth if start < 0 else start), (stop + depth if stop < 0 else stop)
    start, stop = max(0, start), min(depth, stop)
    if stop <= start:
        start, stop = 0, depth
    idx = np.arange(start, stop)
    if model_depth is not None and idx.size > model_depth:
        s = idx.size // 2 - model_depth // 2
        idx = idx[s:s + model_depth]
    return idx


def mask_off_surface(reading: np.ndarray, ct, layers: tuple[int, int] | None = None, model_depth: int | None = None) -> np.ndarray:
    """Zero the reading where every selected layer of the render is zero (no surface there).

    ``ct``: (layers, H, W) array or path to a ``ct.zarr``; ``layers``: the [start, end) window passed to the inference."""
    if isinstance(ct, (str, os.PathLike)):
        ct = zarr.open(str(ct), mode="r")["0"]
    idx = selected_layers(ct.shape[0], layers, model_depth)
    on = np.asarray(ct[int(idx[0]):int(idx[-1]) + 1]).any(0)
    return np.where(on, reading, 0).astype(reading.dtype)


def run_infer(ct_zarr: str, model: str, out_tif: str, device: str = "cpu", direction: str = "both", tta_mirror: bool = True,
              layers: tuple[int, int] | None = None, extra_args: Sequence[str] = (), ensemble: Sequence[str] = (), batch_size: int | None = None,
              overlap: float = 0.5, blend_mode: str = "hann", loader_threads: int = 4, threads: int | None = None, mask: bool = True,
              isolated: bool = True) -> tuple[str | None, str | None]:
    """Read ink on a rendered ``ct.zarr``; returns (forward tif, reverse tif), None for a direction not run.

    model: registry name (``MODELS``) or checkpoint path; ensemble: extra checkpoints averaged by villa (``--ensemble-checkpoint``);
    layers: [start, end) layer window (default: villa's centre crop); threads: OMP/MKL thread count for the child process;
    mask: zero off-surface pixels afterwards (see ``mask_off_surface``)."""
    ck = model_checkpoint(model)
    if batch_size is None:
        batch_size = MODELS.get(model, {}).get("batch_size", 2)
    cmd = [config.PYTHON] + (["-I"] if isolated else []) + ["-m", "vesuvius.ink_detection.inference.infer", ct_zarr, ck, out_tif]
    for c in ensemble:
        cmd += ["--ensemble-checkpoint", model_checkpoint(c)]
    cmd += ["--overlap", str(overlap), "--blend-mode", blend_mode, "--batch-size", str(batch_size), "--device", device, "--no-compile",
            "--loader-threads", str(loader_threads), "--direction", direction]
    if tta_mirror:
        cmd.append("--tta-mirror")
    if layers is not None:
        cmd += ["--layer-start", str(layers[0]), "--layer-end", str(layers[1])]
    cmd += list(extra_args)
    env = dict(os.environ)
    if threads is not None:
        env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    os.makedirs(os.path.dirname(os.path.abspath(out_tif)), exist_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode:
        raise RuntimeError(f"ink inference failed (code {r.returncode}): {(r.stderr or '')[-600:]}")
    stem, ext = os.path.splitext(out_tif)
    out_a = out_tif if direction in ("forward", "both") else None
    out_b = (stem + "_reverse" + ext) if direction == "both" else (out_tif if direction == "reverse" else None)
    if mask:
        m = MODELS.get(model, {})
        depth = m["layers"][1] if m.get("layers") else None
        for f in (out_a, out_b):
            if f is not None:
                tifffile.imwrite(f, mask_off_surface(tifffile.imread(f), ct_zarr, layers, depth))
    return out_a, out_b


def read_depths(name: str, model: str, offsets: Sequence[int] = (-2, 0, 2), layers: tuple[int, int] | None = None, **kwargs) -> str:
    """Read ``renders/<name>/ct.zarr`` with the model's layer window shifted by each offset (both directions), then average the windows.

    Writes ``readings/<name>/<model>_d<+s>.tif`` (and ``_reverse``) per offset, and the means ``<model>_depths.tif`` / ``_depths_reverse.tif``.
    ``layers = (start, count)`` overrides the registry window. A full sweep is ``offsets=range(-7, 8)`` for a 17-layer model on 31 layers.
    Existing readings are reused. Returns the forward mean path."""
    start, count = layers or MODELS[model]["layers"]
    ct = os.path.join(config.DATA, "renders", name, "ct.zarr")
    d = config.out_dir("readings", name)
    label = os.path.basename(model) if model not in MODELS else model
    outs = []
    for s in offsets:
        out = os.path.join(d, "%s_d%+d.tif" % (label, s))
        if not (os.path.exists(out) and os.path.exists(out[:-4] + "_reverse.tif")):
            run_infer(ct, model, out, layers=(start + s, start + s + count), **kwargs)
        outs.append(out)
    mean = os.path.join(d, label + "_depths.tif")
    for suffix in ("", "_reverse"):
        a = np.mean([tifffile.imread(o[:-4] + suffix + ".tif").astype(np.float32) for o in outs], 0)
        tifffile.imwrite(mean[:-4] + suffix + ".tif", np.round(a).astype(np.uint8))
    return mean
