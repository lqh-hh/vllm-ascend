from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.distributed.test_moe_fault_tolerance import FakeSymmBuffer
from vllm_ascend.distributed.elastic_ep.mega_moe_capture import MegaMoeCaptureState


def make_capture_state(rank_map=None):
    buffer = FakeSymmBuffer(len(rank_map) if rank_map is not None else 4)
    buffer.num_experts = 4 * buffer.ep_world_size
    buffer.context = torch.zeros(8, dtype=torch.int32)
    buffer.clean_mask_buffer()
    buffer.rank_id = 0
    buffer.ccl_buffer_size = 512
    buffer.topo_type = 0
    buffer.rank_num_per_server = 4
    buffer.update_group = Mock(side_effect=lambda group: buffer.context.add_(1))
    return MegaMoeCaptureState(buffer, 4, rank_map or [0, 1, 2, 3])


def test_prepared_replacement_changes_context_only_at_commit():
    state = make_capture_state()
    old = state.buffer
    standby = make_capture_state().buffer
    for buffer in (old, standby):
        buffer.num_max_tokens_per_rank = 128
        buffer.max_recv_token_num = 512
        buffer._ctx_manager = object()
        buffer.group = object()
        buffer.group_name = ""
    old_manager = old._ctx_manager
    standby_manager = standby._ctx_manager
    old_context = old.context
    old_mask = old.mask_buffer
    standby.context.fill_(7)

    state.validate_prepared_context(standby)
    assert not old_context.any()

    state.adopt_prepared_context(standby)
    assert state.buffer is old
    assert old.context is old_context
    assert old.mask_buffer is old_mask
    assert old._ctx_manager is standby_manager
    assert standby._ctx_manager is old_manager
    assert old_context.tolist() == [7] * 8


def test_middle_rank_routing_and_capture_switch_preserve_storage():
    state = make_capture_state([0, 1, 3, 2])
    ids = torch.tensor([[0, 4, 8, 12], [3, 7, 11, 15]])
    expected = torch.tensor([[0, 4, 12, 8], [3, 7, 15, 11]], dtype=torch.int32)
    torch.testing.assert_close(state.route(ids), expected)
    state.buffer.rank_id = 2
    state.prepare_capture(topk=4)
    addresses = (state.buffer.mask_buffer.data_ptr(), state.rank_map.data_ptr(), state.capture_active.data_ptr())
    captured = state.route(ids)
    assert state.buffer.mask_buffer.tolist() == [1, 1, 0, 1]
    assert ((captured >= 8) & (captured < 12)).all()
    assert all(row.unique().numel() == 4 for row in captured)
    state.finish_capture()
    torch.testing.assert_close(state.route(ids), expected)
    assert not state.buffer.mask_buffer.any()
    assert addresses == (
        state.buffer.mask_buffer.data_ptr(),
        state.rank_map.data_ptr(),
        state.capture_active.data_ptr(),
    )
    # The previously new worker becomes a survivor in another restore cycle.
    state.set_rank_map([0, 3, 2, 1])
    torch.testing.assert_close(state.route(ids)[0], torch.tensor([0, 12, 8, 4], dtype=torch.int32))
    assert state.rank_map.data_ptr() == addresses[1]
    assert not state.capture_active


@pytest.mark.parametrize("change", [None, "context", "mask", "size"])
def test_update_context_checks_captured_contract(monkeypatch, change):
    state = make_capture_state()
    buffer = state.buffer
    buffer.update_mask_buffer(2, True)
    old_context = buffer.context.data_ptr()
    group = SimpleNamespace(world_size=4, rank_in_group=0, device_group=object())
    monkeypatch.setattr(
        "vllm_ascend.distributed.elastic_ep.mega_moe_capture.register_stateless_group_rank",
        lambda *args: nullcontext(),
    )

    def update(_):
        if change == "context":
            buffer.context = buffer.context.clone()
        elif change == "mask":
            buffer.mask_buffer = buffer.mask_buffer.clone()
        elif change == "size":
            buffer.ccl_buffer_size += 1
        else:
            buffer.context.add_(1)

    buffer.update_group = Mock(side_effect=update)
    if change is not None:
        with pytest.raises(RuntimeError, match="changed captured"):
            state.update_context(group)
    else:
        state.update_context(group)
        assert buffer.context.data_ptr() == old_context
        assert buffer.context.tolist() == [1] * 8
        assert buffer.mask_buffer.tolist() == [0, 0, 1, 0]
        assert not buffer.ccl.any()
