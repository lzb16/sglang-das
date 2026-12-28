import queue
import threading
from array import array
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _FakeLinker(UnifiedCacheLinker):
    def __init__(self):
        self.layer_done_counter = object()
        self.restorable = []
        self.queued_loads = {}
        self.queued_offloads = []
        self.offload_sessions = []
        self.load_landed = True
        self.completed_offloads = []
        self.reset_count = 0
        self.closed = False
        self.pools = {}

    def lookup(self, rid, transfers):
        return list(self.restorable)

    def load(self, rid, transfers):
        self.queued_loads[rid] = list(transfers)
        return True

    def start_layer_wise_loading(self):
        return 3

    def cancel_queued_load(self, rid):
        if rid not in self.queued_loads:
            return False
        del self.queued_loads[rid]
        return True

    def wait_for_pending_loads(self):
        pass

    def num_completed_loads(self):
        return 0

    def pop_completed_load(self):
        raise AssertionError("No layer-wise loads in these tests")

    def offload(self, transfers, session_id=None):
        self.queued_offloads.append(list(transfers))
        self.offload_sessions.append(session_id)
        return True

    def num_completed_offloads(self):
        return len(self.completed_offloads)

    def pop_completed_offload(self):
        return self.completed_offloads.pop(0)

    def reset(self):
        self.reset_count += 1

    def close(self):
        self.closed = True


def _cache_for_wrapper(**kwargs):
    defaults = {
        "_components_tuple": (),
        "components": {},
        "tree_core": SimpleNamespace(enable_external_cache_linker=False),
        "tree_components": (ComponentType.FULL,),
        "write_through_threshold": 256,
        "pp_size": 1,
        "pp_group": None,
        "_all_reduce_attn_groups": lambda tensor, op: None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _async_prefetch_case():
    lookup = Future()
    load = Future()
    backend = _FakeLinker()
    backend.load_mode = "prefetch"
    backend.prefetch_async_lookup = True
    backend.submit_lookup = MagicMock(return_value=lookup)
    backend.prefetch = MagicMock(return_value=load)

    transfer = PoolTransfer(name=PoolName.KV, keys=["external"])
    component = SimpleNamespace(
        build_external_linker_transfer=MagicMock(return_value=transfer),
        update_external_linker_load=MagicMock(),
    )
    cache = _cache_for_wrapper(
        disable=False,
        page_size=2,
        prefetch_timeout_base=1,
        prefetch_timeout_per_page=0,
        _components_tuple=(component,),
        tree_core=SimpleNamespace(
            is_eagle=False,
            collect_full_device_indices=lambda *_: torch.empty(0, dtype=torch.int64),
        ),
        get_last_hash_value=lambda anchor: None,
        inc_lock_ref=MagicMock(),
        dec_lock_ref=MagicMock(),
        root_node_handle=lambda extra_key: 0,
        swa_reprefill_tail_tokens=lambda: 0,
        insert=MagicMock(return_value=SimpleNamespace(last_device_node=11)),
        prefetch_loaded_tokens_by_reqid={},
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    allocated = replace(transfer, device_indices=torch.tensor([10, 11]))
    wrapper._build_load_transfers = MagicMock(
        return_value=([(component, allocated)], True, None)
    )
    request = SimpleNamespace(
        rid="async",
        cache_request_handle=CacheRequestHandle(rid="async", attempt_id=0),
        last_node=0,
        prefix_indices=torch.empty(0, dtype=torch.int64),
        extra_key=None,
        cache_salt=None,
        positional_embed_overrides=None,
        full_untruncated_fill_ids=array("q", [1, 2, 3]),
        _compute_max_prefix_len=lambda length: length - 1,
        init_next_round_input=MagicMock(),
    )
    return wrapper, cache, request, lookup, load, component


def test_device_prefetch_waits_for_all_ranks_before_allocating_and_publishing():
    wrapper, cache, req, lookup, load, _ = _async_prefetch_case()
    wrapper.prefetch(req)
    wrapper._build_load_transfers.assert_not_called()
    lookup.set_result([1])

    def peer_pending(tensor, op):
        assert op == torch.distributed.ReduceOp.MIN
        tensor.zero_()

    cache._all_reduce_attn_groups = peer_pending
    wrapper.check_prefetch_events()
    wrapper._build_load_transfers.assert_not_called()

    cache._all_reduce_attn_groups = lambda tensor, op: None
    wrapper.check_prefetch_events()
    wrapper._build_load_transfers.assert_called_once()
    cache.insert.assert_not_called()
    assert wrapper.device_prefetch_size(PoolName.KV) == 2

    load.set_result(True)
    cache._all_reduce_attn_groups = peer_pending
    wrapper.check_prefetch_events()
    cache.insert.assert_not_called()

    cache._all_reduce_attn_groups = lambda tensor, op: None
    wrapper.check_prefetch_events()
    assert cache.insert.call_args.args[0].value.tolist() == [10, 11]
    assert cache.prefetch_loaded_tokens_by_reqid == {req.rid: 2}
    assert not wrapper.device_prefetches
    cache.dec_lock_ref.assert_called_once()


def test_cancelled_lookup_does_not_allocate_even_if_already_running():
    wrapper, cache, req, lookup, _, _ = _async_prefetch_case()
    wrapper.prefetch(req)
    assert lookup.set_running_or_notify_cancel()
    wrapper.cancel_device_prefetch(req.cache_request_handle)
    wrapper.check_prefetch_events()
    cache.dec_lock_ref.assert_not_called()
    lookup.set_result([1])
    wrapper.check_prefetch_events()
    wrapper._build_load_transfers.assert_not_called()
    cache.insert.assert_not_called()
    cache.dec_lock_ref.assert_called_once()
    assert not wrapper.device_prefetches


def test_cancelled_load_keeps_slots_until_the_writer_stops():
    wrapper, cache, req, lookup, load, component = _async_prefetch_case()
    wrapper.prefetch(req)
    lookup.set_result([1])
    wrapper.check_prefetch_events()
    assert load.set_running_or_notify_cancel()
    wrapper.cancel_device_prefetch(req.cache_request_handle)
    wrapper.check_prefetch_events()
    assert wrapper.device_prefetch_size(PoolName.KV) == 2
    component.update_external_linker_load.assert_not_called()
    load.set_result(True)
    wrapper.check_prefetch_events()
    assert (
        component.update_external_linker_load.call_args.args[0]
        == ExternalLinkerLoadPhase.ABORT
    )
    assert wrapper.device_prefetch_size(PoolName.KV) == 0
    cache.insert.assert_not_called()
    cache.dec_lock_ref.assert_called_once()


def test_mooncake_async_lookup_runs_outside_the_submitting_thread():
    linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    linker.lookup_queue = queue.Queue()
    entered = threading.Event()
    proceed = threading.Event()

    def lookup(rid, transfers):
        entered.set()
        assert proceed.wait(5)
        if rid == "failed":
            raise ValueError("lookup failed")
        return [2]

    linker.lookup = lookup
    linker.lookup_thread = threading.Thread(
        target=linker.lookup_thread_func, daemon=True
    )
    linker.lookup_thread.start()
    try:
        future = linker.submit_lookup("first", [])
        assert entered.wait(5)
        assert not future.done()
        cancelled = linker.submit_lookup("cancelled", [])
        assert cancelled.cancel()
        failed = linker.submit_lookup("failed", [])
        proceed.set()
        assert future.result(timeout=5) == [2]
        with pytest.raises(ValueError, match="lookup failed"):
            failed.result(timeout=5)
    finally:
        proceed.set()
        linker.lookup_queue.put(None)
        linker.lookup_thread.join(timeout=5)
    assert not linker.lookup_thread.is_alive()
    assert linker.lookup_queue.unfinished_tasks == 0
