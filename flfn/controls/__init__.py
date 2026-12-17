"""Controls: tests that a reading is ink on a sheet rather than texture, cracks or noise.

On public data (measured 16 December 2026) only `witness` (the reverse-direction reading) and the size rule of `shapes` separated known
ink (PHerc. 846B, 306B, 343, w035) from the false positives of published PHerc. 0800 and 1203 segments. `scan_contrast`, `banding` and
`cross_section` did not; `cross_layer` and `fibres` were not validated on known ink. Each module's docstring gives its numbers.

Submodules are imported on demand: `from flfn.controls import witness`.
"""
__all__ = ["witness", "shapes", "scan_contrast", "banding", "cross_section", "cross_layer", "fibres"]
