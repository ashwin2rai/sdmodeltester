"""Z-Image transformer files: weight-format detection from the .safetensors header and
dequantization of ComfyUI scaled FP8. Importable without torch (safetensors is lazy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ZIMAGE_KEYS = (
    "layers.0.adaLN_modulation.0.weight",
    "model.diffusion_model.layers.0.adaLN_modulation.0.weight",
)
FP8_DTYPES = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
SCALED_FP8 = "scaled_fp8"
# ComfyUI quantized layers: X.weight (FP8) + X.weight_scale (F32) + X.comfy_quant (U8 JSON
# config, e.g. {"format": "float8_e4m3fn"}) and optionally X.input_scale (activations only).
_COMFY_QUANT_EXTRAS = (".comfy_quant", ".input_scale")


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Tensor name -> {dtype, shape, ...} from a .safetensors header (no tensor data read)."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 2 <= size <= 100 * 2**20:
            raise ValueError(f"{path.name} is not a valid .safetensors file")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def zimage_weight_format(path: Path) -> str | None:
    """Weight format of a Z-Image transformer file, from its header.

    ``None``: BF16/FP16/FP32 weights. ``"float8_e4m3fn"`` / ``"float8_e5m2"``: plain FP8
    (weights cast straight to FP8, same names as the BF16 release). ``SCALED_FP8``: ComfyUI's
    quantized FP8 (FP8 weight x F32 ``weight_scale`` per layer). Other quantized formats
    (int8, NVFP4, other scale layouts) need their own loaders and are rejected.
    """
    header = read_safetensors_header(path)
    if not any(key in header for key in _ZIMAGE_KEYS):
        raise ValueError(f"{path.name} is not a Z-Image transformer checkpoint")
    if "all_x_embedder.2-1.weight" in header:  # the single-file converter expects ComfyUI names
        raise ValueError(f"{path.name} uses Diffusers tensor names; use a ComfyUI-layout file")
    scaled = {key.removesuffix("_scale") for key in header if key.endswith(".weight_scale")}
    weights = {
        key: info["dtype"]
        for key, info in header.items()
        if not key.endswith((*_COMFY_QUANT_EXTRAS, ".weight_scale"))
    }
    if any("scale" in key.rsplit(".", 1)[-1] for key in weights):
        raise ValueError(f"{path.name} uses an unsupported quantization; use BF16 or FP8")
    dtypes = set(weights.values())
    fp8 = {FP8_DTYPES[d] for d in dtypes if d in FP8_DTYPES}
    unsupported = dtypes - set(FP8_DTYPES) - {"BF16", "F16", "F32"}
    if unsupported or len(fp8) > 1 or any(weights.get(w) not in FP8_DTYPES for w in scaled):
        raise ValueError(f"{path.name}: unsupported weight types {', '.join(sorted(dtypes))}")
    if scaled:
        return SCALED_FP8
    return fp8.pop() if fp8 else None


def describe_weight_format(fmt: str | None, compute: str = "bfloat16") -> str:
    if fmt == SCALED_FP8:
        return f"scaled FP8, dequantized to {compute}"
    return f"{fmt} storage, {compute} compute" if fmt else compute


def dequantize_scaled_fp8(path: Path, dtype: Any) -> dict[str, Any]:
    """ComfyUI scaled-FP8 file -> plain state dict: ``weight x weight_scale`` in ``dtype``.

    The scale is a scalar or one value per output row (broadcasts either way).
    """
    from safetensors.torch import load_file

    state = load_file(str(path))
    for key in [k for k in state if k.endswith(".weight_scale")]:
        weight = key.removesuffix("_scale")
        state[weight] = (state[weight].float() * state.pop(key)).to(dtype)
    return {k: v for k, v in state.items() if not k.endswith(_COMFY_QUANT_EXTRAS)}
