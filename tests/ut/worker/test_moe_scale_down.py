# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    scale_from_float_to_int64,
)
from vllm_ascend.worker.sentinel import npu_worker_sentinel as sentinel_module
from vllm_ascend.worker.sentinel.eplb_redistribute import _reload_local_slots
from vllm_ascend.worker.sentinel.npu_worker_sentinel import WorkerSentinel


@pytest.mark.parametrize("mega_moe", [False, True])
def test_retry_publishes_mega_moe_mask_writes_before_leaving_quarantine(mega_moe):
    sentinel = object.__new__(WorkerSentinel)
    sentinel.worker = SimpleNamespace(vllm_config=object())
    sentinel.worker_faulted = True
    sentinel.selective_hccl_resume = False
    sentinel.reset_device = Mock()
    request = object()
    with (
        patch.object(sentinel_module.GPUWorkerSentinel, "retry") as retry,
        patch.object(sentinel_module, "use_cann_megamoe", return_value=mega_moe),
        patch.object(torch.npu, "synchronize") as synchronize,
        patch.object(sentinel_module, "get_ep_all2all_manager", side_effect=AssertionError("unexpected EP lookup")),
    ):
        sentinel.retry(request)
    sentinel.reset_device.assert_called_once()
    retry.assert_called_once_with(request)
    assert synchronize.call_count == int(mega_moe)
    assert not sentinel.worker_faulted


@pytest.mark.parametrize("selective_resume", [False, True])
def test_fault_quarantine_defers_device_reset_on_selective_resume(selective_resume):
    sentinel = SimpleNamespace(
        worker_faulted=False, selective_hccl_resume=selective_resume, reset_device=Mock()
    )
    execute = Mock(side_effect=RuntimeError("peer closed"))
    wrapped = sentinel_module.fault_barrier_wrapper(execute)

    with patch.object(sentinel_module, "_sentinel", sentinel):
        assert wrapped(object()) is sentinel_module.EMPTY_MODEL_RUNNER_OUTPUT
        assert wrapped(object()) is sentinel_module.EMPTY_MODEL_RUNNER_OUTPUT

    execute.assert_called_once()
    assert sentinel.worker_faulted
    assert sentinel.reset_device.call_count == int(not selective_resume)


@pytest.mark.parametrize(
    "suppressed,dead_ranks,skip_eplb", [(False, [], False), (True, [], False), (True, [0], True)]
)
def test_retry_skips_eplb_only_after_permanent_removal(suppressed, dead_ranks, skip_eplb):
    eplb_group = object()
    request = SimpleNamespace(params={"dead_dp_ranks": dead_ranks})
    sentinel = object.__new__(WorkerSentinel)
    sentinel.worker_faulted = True
    sentinel.selective_hccl_resume = True
    sentinel.worker = SimpleNamespace(
        vllm_config=object(), model_runner=SimpleNamespace(eep_eplb_suppressed=suppressed)
    )
    sentinel.reset_device = Mock()
    with (
        patch.object(sentinel_module, "get_eplb_group", return_value=SimpleNamespace(device_group=eplb_group)),
        patch.object(sentinel_module, "use_cann_megamoe", return_value=False),
        patch.object(sentinel_module.GPUWorkerSentinel, "retry") as retry,
    ):
        sentinel.retry(request)

    expected = {"retired_eplb_group": eplb_group} if skip_eplb else {}
    sentinel.reset_device.assert_called_once_with(**expected)
    retry.assert_called_once_with(request)
    assert not sentinel.worker_faulted


def test_device_reset_resumes_live_hccl_groups_and_keeps_their_errors():
    sentinel = object.__new__(WorkerSentinel)
    sentinel.device = torch.device("npu:1")
    sentinel.ft_replay_debug = False
    retired = Mock(group_name="eplb", _device_types=[torch.device("npu")])
    cpu = Mock(_device_types=[torch.device("cpu")])
    mc2 = Mock(_device_types=[torch.device("npu")])
    resume_mc2 = mc2._get_backend.return_value.resume_hccl_comm
    resume_mc2.side_effect = RuntimeError("MC2 resume failed")

    with (
        patch.object(sentinel_module.distributed_c10d, "_pg_map", dict.fromkeys((retired, cpu, mc2))),
        patch.object(sentinel_module, "trace_moe_distribute_v3_contexts"),
        patch.object(sentinel_module.NPUPlatform, "set_device"),
        patch.object(sentinel_module.torch_npu.npu, "stop_device"),
        patch.object(sentinel_module.torch_npu.npu, "restart_device"),
        patch.object(sentinel_module.torch_npu.distributed, "reinit_process_group") as resume_all,
        patch.object(torch.npu, "synchronize") as synchronize,
        pytest.raises(RuntimeError, match="MC2 resume failed"),
    ):
        sentinel.reset_device(retired_eplb_group=retired)

    retired._get_backend.assert_not_called()
    cpu._get_backend.assert_not_called()
    resume_mc2.assert_called_once_with(1)
    resume_all.assert_not_called()
    synchronize.assert_not_called()


@pytest.mark.parametrize("mega_moe", [False, True])
def test_scale_down_uses_backend_specific_physical_expert_ids(mega_moe):
    # Rank 1 is dead: the expert on rank 2 must keep id 8 for MegaMoe,
    # but become id 4 for V3. A tail-rank-only test would miss this bug.
    table = torch.tensor([[0], [8], [12]], dtype=torch.int32)
    layer = SimpleNamespace(eplb_state=SimpleNamespace(expert_replica_routing_table=table))
    state = SimpleNamespace(
        physical_to_logical_map=torch.empty(1, 16),
        logical_replica_count=torch.ones(1, 4),
        model=SimpleNamespace(moe_layers=[layer]),
    )
    sentinel = object.__new__(WorkerSentinel)
    sentinel.worker = SimpleNamespace(model_runner=SimpleNamespace(model=state.model))
    sentinel._eplb_model_state = lambda: state
    manager = SimpleNamespace(
        uses_mega_moe=mega_moe,
        query_active_mask=lambda: torch.tensor([0, 1, 0, 0]),
        get_elastic_info=Mock(return_value=torch.zeros(12)),
    )
    with (
        patch.object(sentinel_module, "mark_dead_expert_slots_inplace"),
        patch.object(sentinel_module, "redistribute_expert_placement", return_value=[]),
        patch.object(sentinel_module, "_commit_eplb_maps"),
        patch.object(sentinel_module, "rebuild_model_expert_maps"),
        patch.object(sentinel_module, "refresh_model_routing_tables"),
        patch.object(sentinel_module, "get_ep_group", return_value=SimpleNamespace(world_size=4)),
        patch.object(sentinel_module, "get_ep_all2all_manager", return_value=manager),
        patch.object(sentinel_module.envs_ascend, "VLLM_ASCEND_ENABLE_MOE_DISTRIBUTE_V3", not mega_moe),
        patch.object(sentinel_module, "set_v3_elastic_info_from_ep") as publish,
    ):
        sentinel._redistribute_experts({1})
    assert table.flatten().tolist() == ([0, 8, 12] if mega_moe else [0, 4, 8])
    assert publish.call_count == (0 if mega_moe else 1)


@pytest.mark.parametrize(
    "fused,mega_moe,v3,bound,error",
    [
        (1, True, False, True, None),
        (1, True, False, False, "warmup"),
        (1, False, False, False, "enable_fused_mc2"),
        (0, False, True, False, None),
        (1, False, True, False, None),
    ],
)
def test_scale_down_rejects_unsupported_fused_backend(fused, mega_moe, v3, bound, error):
    sentinel = object.__new__(WorkerSentinel)
    sentinel.worker = SimpleNamespace(
        use_v2_model_runner=True,
        model_runner=SimpleNamespace(eplb_state=object()),
        parallel_config=SimpleNamespace(eplb_config=SimpleNamespace(num_redundant_experts=8)),
        vllm_config=object(),
    )
    with (
        patch.object(
            sentinel_module,
            "get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=fused, enable_mc2_hierarchy_comm=False),
        ),
        patch.object(sentinel_module, "use_cann_megamoe", return_value=mega_moe),
        patch.object(sentinel_module, "get_ep_all2all_manager", return_value=SimpleNamespace(uses_mega_moe=bound)),
        patch.object(sentinel_module.envs_ascend, "VLLM_ASCEND_ENABLE_MOE_DISTRIBUTE_V3", v3),
    ):
        if error:
            with pytest.raises(ValueError, match=error):
                sentinel._validate_scale_down_preconditions()
        else:
            sentinel._validate_scale_down_preconditions()


@pytest.mark.parametrize("packed_views", [False, True])
def test_expert_reload_updates_mega_moe_packed_scales_without_replacing_storage(packed_views):
    layer = SimpleNamespace(
        quant_method=object.__new__(AscendW8A8DynamicFusedMoEMethod),
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_rank=0, tp_size=1)),
        w13_weight_list=[torch.zeros(4, 6, dtype=torch.int8)],
        w2_weight_list=[torch.zeros(3, 4, dtype=torch.int8)],
        w13_weight_scale_fp32_list=[torch.zeros(6)],
        w2_weight_scale_list=[torch.zeros(4)],
        fused_w1_scale_list=[torch.zeros(6, dtype=torch.int64)],
        fused_w2_scale_list=[torch.zeros(4, dtype=torch.int64)],
    )
    tensors = {
        "gate_proj.weight": torch.full((3, 4), 2, dtype=torch.int8),
        "up_proj.weight": torch.full((3, 4), 3, dtype=torch.int8),
        "down_proj.weight": torch.full((4, 3), 4, dtype=torch.int8),
        "gate_proj.weight_scale": torch.full((3,), 0.25),
        "up_proj.weight_scale": torch.full((3,), 0.5),
        "down_proj.weight_scale": torch.full((4,), 0.75),
    }
    weight_address = layer.w13_weight_list[0].data_ptr()
    w1_scales, w2_scales = layer.fused_w1_scale_list, layer.fused_w2_scale_list
    scale_address = w1_scales[0].data_ptr()
    if packed_views:
        layer.cann_mega_moe_fused_w1_scale_list = w1_scales
        layer.cann_mega_moe_fused_w2_scale_list = w2_scales
        del layer.fused_w1_scale_list, layer.fused_w2_scale_list

    with (
        patch("vllm_ascend.worker.sentinel.eplb_quant_schemes.torch_npu.npu_format_cast", side_effect=lambda x, _: x),
        patch.object(torch.npu, "synchronize"),
    ):
        _reload_local_slots([layer], {(0, 0): 0}, {(0, 0): tensors})
    assert layer.w13_weight_list[0].data_ptr() == weight_address
    assert w1_scales[0].data_ptr() == scale_address
    assert layer.w13_weight_list[0][0].tolist() == [2, 2, 2, 3, 3, 3]
    torch.testing.assert_close(w1_scales[0], scale_from_float_to_int64(torch.tensor([0.25] * 3 + [0.5] * 3)))
    torch.testing.assert_close(w2_scales[0], scale_from_float_to_int64(torch.full((4,), 0.75)))


def test_expert_reload_updates_stacked_w8a8_weights_in_nd():
    method = object.__new__(AscendW8A8DynamicFusedMoEMethod)
    method.use_stacked_eplb_weights = True
    layer = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=method),
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_rank=0, tp_size=1)),
        w13_weight=torch.zeros(2, 4, 6, dtype=torch.int8),
        w2_weight=torch.zeros(2, 3, 4, dtype=torch.int8),
        w13_weight_scale_fp32=torch.zeros(2, 6),
        w2_weight_scale=torch.zeros(2, 4),
    )
    weights = {
        "gate_up_proj.weight": torch.arange(24, dtype=torch.int8).reshape(6, 4),
        "down_proj.weight": torch.arange(12, dtype=torch.int8).reshape(4, 3),
        "gate_up_proj.weight_scale": torch.arange(6, dtype=torch.float32),
        "down_proj.weight_scale": torch.arange(4, dtype=torch.float32),
    }
    w13_address = layer.w13_weight.data_ptr()
    with (
        patch("vllm_ascend.worker.sentinel.eplb_quant_schemes.torch_npu.npu_format_cast") as cast,
        patch.object(torch.npu, "synchronize"),
    ):
        _reload_local_slots([layer], {(0, 0): 1}, {(0, 0): weights})
    cast.assert_not_called()
    assert layer.w13_weight.data_ptr() == w13_address
    torch.testing.assert_close(layer.w13_weight[1], weights["gate_up_proj.weight"].T)
    torch.testing.assert_close(layer.w2_weight[1], weights["down_proj.weight"].T)
    torch.testing.assert_close(layer.w13_weight_scale_fp32[1], weights["gate_up_proj.weight_scale"])
    torch.testing.assert_close(layer.w2_weight_scale[1], weights["down_proj.weight_scale"])
    assert layer.w13_weight[0].count_nonzero() == 0
