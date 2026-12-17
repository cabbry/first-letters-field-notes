"""Settings shared by every module.

Everything that used to be hard-coded in the working scripts (data root, output folder, bucket, voxel size, checkpoints, python executable) is
read here, from environment variables with sensible defaults. Nothing in the package refers to a specific scroll: the scroll and volume are
always arguments.

Environment variables
  FLFN_DATA     data root (cache, traced surfaces, readings). Default: ./flfn-data
  FLFN_BUCKET   public data bucket. Default: the Vesuvius Challenge open-data bucket on S3
  FLFN_CACHE    chunk cache folder, or 0 to disable. Default: <FLFN_DATA>/cache_zarr
  FLFN_CKPT     folder holding model checkpoints. Default: <FLFN_DATA>/checkpoints
  FLFN_PYTHON   python used to run villa's ink inference. Default: the current interpreter
"""
import os
import sys
from dataclasses import dataclass

BUCKET = os.environ.get("FLFN_BUCKET", "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/")
DATA = os.path.abspath(os.environ.get("FLFN_DATA", "flfn-data"))
CACHE = os.environ.get("FLFN_CACHE", os.path.join(DATA, "cache_zarr"))
CKPT = os.environ.get("FLFN_CKPT", os.path.join(DATA, "checkpoints"))
PYTHON = os.environ.get("FLFN_PYTHON", sys.executable)

# Geometry conventions (see docs/pitfalls.md)
NODE_STEP = 20          # voxels between tifxyz nodes written by this package (meta.json scale = 1 / NODE_STEP)
HALF_OFFSET = 5         # pixel p of a half-resolution reading sits on P[:, p + 5]; see mesh.pixel_to_node
LAYERS = 31             # layers sampled along the normal when rendering a surface volume
CHUNK_BYTES_RAW = 2 * 2 ** 20   # one uncompressed 128^3 uint8 scan chunk


@dataclass(frozen=True)
class Volume:
    """A scan volume on the public bucket: scroll id (e.g. 'PHerc0139'), volume id (timestamp prefix) and voxel size in micrometres."""
    scroll: str
    volume_id: str
    voxel_um: float

    @property
    def voxel_cm(self) -> float:
        return self.voxel_um * 1e-4


def out_dir(*parts: str) -> str:
    """Folder under the data root, created on demand."""
    d = os.path.join(DATA, *parts)
    os.makedirs(d, exist_ok=True)
    return d


def checkpoint(*parts: str) -> str:
    return os.path.join(CKPT, *parts)
