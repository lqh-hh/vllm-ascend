# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Weight reload builders for the EPLB scale-down.

Each quant method declares how to read one expert's tensors from the
checkpoint and how to convert them into the same form the normal load path's
``process_weights_after_loading`` produces.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDSDynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    flatten_expert_dims,
    scale_from_float_to_int64,
)
from vllm_ascend.quantization.nz import fp4_nz_for_dtype
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    ASCEND_QUANTIZATION_METHOD,
    maybe_trans_nz,
    transpose_expert_weight_last_two_dims,
)

# Checkpoint tensor suffixes (relative to "<layer_name>.<expert_id>.") the
# reload may read; weight_offset is not used by the MoE apply path.
_W13_WEIGHT_SUFFIXES = ("gate_up_proj.weight", "gate_proj.weight", "up_proj.weight")
_W2_WEIGHT_SUFFIX = "down_proj.weight"
_W13_SCALE_SUFFIXES = ("gate_up_proj.weight_scale", "gate_proj.weight_scale", "up_proj.weight_scale")
_W2_SCALE_SUFFIX = "down_proj.weight_scale"
# scale_bias exists only in the msModelSlim ("ascend") format; compressed_tensors
# derives it, so those checkpoints have no such keys.
_W13_SCALE_BIAS_SUFFIXES = ("gate_up_proj.scale_bias", "gate_proj.scale_bias", "up_proj.scale_bias")
_W2_SCALE_BIAS_SUFFIX = "down_proj.scale_bias"

# Every checkpoint key the reload may consume.
_WANTED_SUFFIXES = frozenset(
    _W13_WEIGHT_SUFFIXES
    + _W13_SCALE_SUFFIXES
    + _W13_SCALE_BIAS_SUFFIXES
    + (_W2_WEIGHT_SUFFIX, _W2_SCALE_SUFFIX, _W2_SCALE_BIAS_SUFFIX)
)


class _WeightBuilder(NamedTuple):
    """How to build one weight tensor for a single expert.

    ``source`` fetches the tensor from the checkpoint, already split for this TP
    rank; ``processor`` applies the same function the normal load path's
    ``process_weights_after_loading`` calls.
    """

    source: Callable[[dict[str, torch.Tensor], int, int], torch.Tensor]
    processor: Callable[[torch.Tensor], torch.Tensor]


# Checkpoint readers: one expert's tensors as this TP rank holds them.
def _gate_up(suffix: str) -> Callable[[dict[str, torch.Tensor], int, int], torch.Tensor]:
    """Read w13 (gate then up) for one expert, row-sharded for this TP rank.

    The checkpoint stores either a fused ``gate_up_proj`` or separate
    ``gate_proj``/``up_proj`` tensors.
    """

    def weight_source(tensors: dict[str, torch.Tensor], tp_rank: int, tp_size: int) -> torch.Tensor:
        fused = tensors.get(f"gate_up_proj.{suffix}")
        if fused is not None:
            gate, up = fused.chunk(2)
        else:
            gate, up = tensors[f"gate_proj.{suffix}"], tensors[f"up_proj.{suffix}"]
        if tp_size > 1:
            shard = gate.shape[0] // tp_size
            start = tp_rank * shard
            gate, up = gate.narrow(0, start, shard), up.narrow(0, start, shard)
        return torch.cat([gate, up], dim=0)

    return weight_source


def _down_proj(suffix: str, *, shard: bool = False) -> Callable[[dict[str, torch.Tensor], int, int], torch.Tensor]:
    """Read one expert's ``down_proj`` tensor, column-sharded when ``shard``."""

    def weight_source(tensors: dict[str, torch.Tensor], tp_rank: int, tp_size: int) -> torch.Tensor:
        tensor = tensors[f"down_proj.{suffix}"]
        if not shard or tp_size == 1:
            return tensor
        shard_size = tensor.shape[1] // tp_size
        return tensor.narrow(1, tp_rank * shard_size, shard_size)

    return weight_source


def _apply_stack_transform_to_one_expert(
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Apply a transform that expects the full expert stack to one expert's tensor.

    Exists so the reload can reuse the load path's transform unchanged while
    handling one expert at a time.
    """

    def convert(expert: torch.Tensor) -> torch.Tensor:
        return transform(expert.unsqueeze(0)).squeeze(0)

    return convert


# The two MoE expert weight tensors every quant method reloads; only these are
# cast to FRACTAL_NZ (scales and scale biases are not).
_MOE_WEIGHT_PIPELINES: dict[str, _WeightBuilder] = {
    "w13_weight": _WeightBuilder(_gate_up("weight"), transpose_expert_weight_last_two_dims),
    "w2_weight": _WeightBuilder(_down_proj("weight", shard=True), transpose_expert_weight_last_two_dims),
}
_MOE_WEIGHT_NAMES = tuple(_MOE_WEIGHT_PIPELINES)


def _to_fractal_nz(weight: torch.Tensor) -> torch.Tensor:
    """Cast to FRACTAL_NZ, matching the W8A8/W4A8 MoE loaders."""
    return torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)


@dataclass(eq=False)  # compared by identity: used as a dict key in the reload
class _QuantReloadDefinition:
    """The reload definition for one quant method's expert tensors.

    ``pipelines`` maps each weight tensor name (``w13_weight``, ...) to the
    builder that rebuilds it.
    """

    quant_method: type[Any]
    pipelines: dict[str, _WeightBuilder]

    def matches(self, method) -> bool:
        if type(method) is not self.quant_method:
            return False
        # W4A8 has several checkpoint sub-formats; only msModelSlim ("ascend") is supported.
        if self.quant_method is AscendW4A8DynamicFusedMoEMethod:
            return method.quant_method == ASCEND_QUANTIZATION_METHOD
        return True


def _prepare_weight_stack(
    definition: _QuantReloadDefinition, stacked: torch.Tensor, destination: torch.Tensor
) -> torch.Tensor | list[torch.Tensor]:
    """Reproduce the load-time layout without replacing captured expert storage."""
    if definition is _DS_MXFP4_DEFINITION:
        # Transfer the packed bytes once. Each NZ copy needs a separate zero-offset
        # source, and the semantic FP4 view must be attached after cloning.
        packed = stacked.to(destination.device)
        spec = fp4_nz_for_dtype(destination.dtype)
        return [spec.cast(slot.clone().view(destination.dtype)) for slot in packed.unbind()]
    weight = stacked.to(device=destination.device, dtype=destination.dtype)
    if definition is _W8A8_STACKED_DEFINITION:
        return weight
    if definition.quant_method is AscendUnquantizedFusedMoEMethod:
        return maybe_trans_nz(weight)
    return _to_fractal_nz(weight)


_UNQUANTIZED_DEFINITION = _QuantReloadDefinition(
    AscendUnquantizedFusedMoEMethod,
    _MOE_WEIGHT_PIPELINES,
)
_W8A8_DYNAMIC_DEFINITION = _QuantReloadDefinition(
    AscendW8A8DynamicFusedMoEMethod,
    {
        **_MOE_WEIGHT_PIPELINES,
        "w13_weight_scale_fp32": _WeightBuilder(
            _gate_up("weight_scale"), _apply_stack_transform_to_one_expert(flatten_expert_dims)
        ),
        "w2_weight_scale": _WeightBuilder(
            _down_proj("weight_scale"), _apply_stack_transform_to_one_expert(flatten_expert_dims)
        ),
    },
)
_W8A8_STACKED_DEFINITION = _QuantReloadDefinition(
    AscendW8A8DynamicFusedMoEMethod,
    _W8A8_DYNAMIC_DEFINITION.pipelines,
)
_W8A8_FUSED_DEFINITION = _QuantReloadDefinition(
    AscendW8A8DynamicFusedMoEMethod,
    {
        **_W8A8_DYNAMIC_DEFINITION.pipelines,
        "fused_w1_scale": _WeightBuilder(_gate_up("weight_scale"), scale_from_float_to_int64),
        "fused_w2_scale": _WeightBuilder(_down_proj("weight_scale"), scale_from_float_to_int64),
    },
)
_W4A8_ASCEND_DEFINITION = _QuantReloadDefinition(
    AscendW4A8DynamicFusedMoEMethod,
    {
        **_MOE_WEIGHT_PIPELINES,
        "w13_weight_scale": _WeightBuilder(
            _gate_up("weight_scale"),
            _apply_stack_transform_to_one_expert(AscendW4A8DynamicFusedMoEMethod.w13_scale_to_runtime),
        ),
        "w2_weight_scale": _WeightBuilder(_down_proj("weight_scale"), AscendW4A8DynamicFusedMoEMethod._process_scale),
        "w13_scale_bias": _WeightBuilder(
            _gate_up("scale_bias"), AscendW4A8DynamicFusedMoEMethod.reduce_scale_bias_modelslim
        ),
        "w2_scale_bias": _WeightBuilder(
            _down_proj("scale_bias"), AscendW4A8DynamicFusedMoEMethod.reduce_scale_bias_modelslim
        ),
    },
)


def _mxfp4_bytes(weight: torch.Tensor) -> torch.Tensor:
    # Both FP4 values in each checkpoint byte must survive the transfer.
    return weight.view(torch.uint8)


def _mxfp4_scale(scale: torch.Tensor) -> torch.Tensor:
    # Match the load-time scale pairs, including the last odd down-projection TP group.
    if scale.shape[-1] % 2:
        scale = torch.nn.functional.pad(scale.view(torch.uint8), (0, 1))
    return scale.view(torch.float8_e8m0fnu).unflatten(-1, (-1, 2))


_DS_MXFP4_DEFINITION = _QuantReloadDefinition(
    AscendW4A8MXFPDSDynamicFusedMoEMethod,
    {
        "w13_weight": _WeightBuilder(_gate_up("weight"), _mxfp4_bytes),
        "w2_weight": _WeightBuilder(_down_proj("weight", shard=True), _mxfp4_bytes),
        "w13_weight_scale": _WeightBuilder(_gate_up("weight_scale"), _mxfp4_scale),
        "w2_weight_scale": _WeightBuilder(_down_proj("weight_scale", shard=True), _mxfp4_scale),
    },
)

# Checked in this order by _find_reload_definition().
_RELOAD_DEFINITIONS: tuple[_QuantReloadDefinition, ...] = (
    _UNQUANTIZED_DEFINITION,
    _W8A8_DYNAMIC_DEFINITION,
    _W4A8_ASCEND_DEFINITION,
)


def _find_reload_definition(routed_layer: torch.nn.Module) -> _QuantReloadDefinition:
    """Pick the reload definition matching a routed-experts layer's quant method."""
    method = getattr(routed_layer.quant_method, "quant_method", routed_layer.quant_method)
    if _W8A8_DYNAMIC_DEFINITION.matches(method):
        if getattr(method, "use_stacked_eplb_weights", False):
            return _W8A8_STACKED_DEFINITION
        if getattr(routed_layer, "fused_w1_scale_list", None) is not None:
            return _W8A8_FUSED_DEFINITION
    if _DS_MXFP4_DEFINITION.matches(method) and hasattr(routed_layer, "w13_weight_list"):
        return _DS_MXFP4_DEFINITION
    for definition in _RELOAD_DEFINITIONS:
        if definition.matches(method):
            return definition
    hint = f"checkpoint sub-format: {getattr(method, 'quant_method', None) or 'unknown'}"
    if isinstance(method, AscendW4A8DynamicFusedMoEMethod):
        hint += f'; only msModelSlim ("{ASCEND_QUANTIZATION_METHOD}") is supported'
    raise NotImplementedError(
        f"[FT] scale_down weight reload is not implemented for quant method {type(method).__name__} ({hint})."
    )
