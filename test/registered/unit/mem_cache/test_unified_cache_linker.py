import queue
import threading
from array import array
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PrefetchContext,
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


def _async_prefetch_case(*, request_aware=False):
    lookup = Future()
    load = Future()
    backend = _FakeLinker()
    backend.load_mode = "prefetch"
    backend.prefetch_async_lookup = not request_aware
    backend.request_prefetch = request_aware
    backend.submit_lookup = MagicMock(return_value=lookup)
    backend.prefetch = MagicMock(return_value=load)
    if request_aware:
        backend.submit_prefetch_lookup = MagicMock(return_value=lookup)
        backend.prefetch_request = MagicMock(return_value=load)
        backend.cancel_prefetch_request = MagicMock()
        backend.release_prefetch_request = MagicMock()
        backend.poll_prefetch = MagicMock()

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
        session=None,
        multimodal_inputs=None,
        input_embeds=None,
        is_dllm=lambda: False,
        beam_group=None,
        return_logprob=True,
        kv=None,
        full_untruncated_fill_ids=array("q", [1, 2, 3]),
        _compute_max_prefix_len=lambda length: length - 1,
        init_next_round_input=MagicMock(),
    )
    return wrapper, cache, request, lookup, load, component


@pytest.mark.parametrize("terminal", ["admit", "release", "replace", "reset", "close"])
def test_request_prefetch_publication_hold(terminal):
    wrapper, cache, req, lookup, load, _ = _async_prefetch_case(request_aware=True)
    backend = wrapper.cache_linker
    handle = req.cache_request_handle
    expected_tokens = req.full_untruncated_fill_ids.tobytes()
    wrapper.prefetch(req)
    context = backend.submit_prefetch_lookup.call_args.args[0]
    req.full_untruncated_fill_ids[-1] = 42
    assert context.request == handle
    assert context.token_ids == expected_tokens
    assert (
        context.local_hit_tokens,
        context.max_restore_tokens,
        context.page_size,
    ) == (
        0,
        2,
        2,
    )
    assert context.features == frozenset({"return_logprob"})
    backend.submit_lookup.assert_not_called()
    wrapper._build_load_transfers.assert_not_called()

    lookup.set_result([1])
    wrapper.check_prefetch_events()
    backend.prefetch_request.assert_called_once()
    assert backend.prefetch_request.call_args.args[0] == handle
    backend.prefetch.assert_not_called()
    backend.release_prefetch_request.assert_not_called()
    load.set_result(True)
    wrapper.check_prefetch_events()
    backend.release_prefetch_request.assert_called_once_with(handle)
    assert backend.poll_prefetch.call_count == 2
    held = wrapper.prefetch_holds[handle]
    assert held[0] == 11
    cache.dec_lock_ref.assert_called_once()  # Only the lookup anchor is unlocked.

    wrapper.prefetch(req)
    backend.submit_prefetch_lookup.assert_called_once()
    if terminal == "admit":
        wrapper.adopt_prefetch(req)
    elif terminal == "release":
        wrapper.release_device_prefetch(handle)
    elif terminal == "replace":
        req.cache_request_handle = CacheRequestHandle(req.rid, 1)
        backend.submit_prefetch_lookup.return_value = Future()
        wrapper.prefetch(req)
        assert req.cache_request_handle in wrapper.device_prefetches
        assert backend.submit_prefetch_lookup.call_args.args[0].request != handle
    else:
        getattr(wrapper, terminal)()
    assert not wrapper.prefetch_holds
    cache.dec_lock_ref.assert_called_with(*held)
    backend.release_prefetch_request.assert_called_once_with(handle)


@pytest.mark.parametrize("stage", ["lookup", "load"])
@pytest.mark.parametrize("stop", ["cancel", "replace", "peer_reject", "reset", "close"])
def test_request_prefetch_releases_only_after_active_future_finishes(stage, stop):
    wrapper, cache, req, lookup, load, component = _async_prefetch_case(
        request_aware=True
    )
    backend = wrapper.cache_linker
    handle = req.cache_request_handle
    active = lookup if stage == "lookup" else load
    assert active.set_running_or_notify_cancel()

    if stop == "peer_reject":
        # Scalar agreements are lookup acceptance/readiness, allocation, and
        # load acceptance. The sparse prefix-mask agreement has two entries.
        scalar_calls = 0

        def reject_on_peer(tensor, op):
            nonlocal scalar_calls
            if tensor.ndim == 1 and tensor.numel() == 1:
                scalar_calls += 1
                if scalar_calls == (1 if stage == "lookup" else 4):
                    tensor.zero_()

        cache._all_reduce_attn_groups = reject_on_peer

    wrapper.prefetch(req)
    if stage == "load":
        lookup.set_result([1])
        wrapper.check_prefetch_events()

    result = [1] if stage == "lookup" else True
    if stop in ("reset", "close"):
        setattr(backend, stop, MagicMock(side_effect=lambda: active.set_result(result)))
        getattr(wrapper, stop)()
    else:
        if stop == "cancel":
            wrapper.release_device_prefetch(handle)
        elif stop == "replace":
            req.cache_request_handle = CacheRequestHandle(req.rid, 1)
            backend.submit_prefetch_lookup.return_value = Future()
            wrapper.prefetch(req)
        wrapper.check_prefetch_events()
        backend.release_prefetch_request.assert_not_called()
        component.update_external_linker_load.assert_not_called()
        active.set_result(result)
        wrapper.check_prefetch_events()

    wrapper.check_prefetch_events()
    backend.cancel_prefetch_request.assert_called_once_with(handle)
    backend.release_prefetch_request.assert_called_once_with(handle)
    cache.insert.assert_not_called()
    cache.dec_lock_ref.assert_called_once()
    assert handle not in wrapper.device_prefetches
    if stop == "replace":
        assert req.cache_request_handle in wrapper.device_prefetches
    assert wrapper.device_prefetch_size(PoolName.KV) == 0
    if stage == "load":
        assert (
            component.update_external_linker_load.call_args.args[0]
            == ExternalLinkerLoadPhase.ABORT
        )
    else:
        wrapper._build_load_transfers.assert_not_called()


@pytest.mark.parametrize(
    "outcome",
    [
        "lookup_declined",
        "lookup_failed",
        "no_common_pages",
        "allocation_declined",
        "load_declined",
        "load_failed",
    ],
)
def test_request_prefetch_unsuccessful_outcomes(outcome):
    wrapper, cache, req, lookup, load, _ = _async_prefetch_case(request_aware=True)
    backend = wrapper.cache_linker
    if outcome == "lookup_declined":
        backend.submit_prefetch_lookup.return_value = None
    elif outcome == "lookup_failed":
        lookup.set_exception(RuntimeError("lookup failed"))
    else:
        lookup.set_result([1])
        if outcome == "no_common_pages":

            def reject_prefix(value, op):
                if value.numel() > 1:
                    value.zero_()

            cache._all_reduce_attn_groups = reject_prefix
        elif outcome == "allocation_declined":
            wrapper._build_load_transfers.return_value = ([], False, None)
        elif outcome == "load_declined":
            backend.prefetch_request.return_value = None
        else:
            load.set_exception(RuntimeError("load failed"))

    wrapper.prefetch(req)
    wrapper.check_prefetch_events()
    wrapper.check_prefetch_events()
    if outcome == "lookup_declined":
        backend.cancel_prefetch_request.assert_not_called()
        backend.release_prefetch_request.assert_not_called()
    else:
        backend.release_prefetch_request.assert_called_once_with(
            req.cache_request_handle
        )
    cache.insert.assert_not_called()
    assert not wrapper.device_prefetches
    assert not wrapper.prefetch_holds


@pytest.mark.parametrize("async_lookup", [False, True])
def test_device_prefetch_preserves_legacy_lookup_fallback(async_lookup):
    wrapper, cache, req, _, load, _ = _async_prefetch_case()
    backend = wrapper.cache_linker
    backend.prefetch_async_lookup = async_lookup
    backend.submit_lookup = UnifiedCacheLinker.submit_lookup.__get__(backend)
    backend.restorable = [1]
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    component = cache._components_tuple[0]
    transfer = component.build_external_linker_transfer.return_value
    transfer.device_indices = torch.tensor([10, 11])
    wrapper.prefetch(req)
    load.set_result(True)
    wrapper.check_prefetch_events()
    cache.insert.assert_called_once()
    assert not wrapper.prefetch_holds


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
        context = PrefetchContext(
            request=CacheRequestHandle("first", 0),
            token_ids=b"",
            local_hit_tokens=0,
            max_restore_tokens=0,
            page_size=2,
        )
        future = linker.submit_prefetch_lookup(context, [])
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


@pytest.mark.parametrize("pages, submitted", [(0, False), (1, False), (1, True)])
def test_layer_wise_host_prefetch_uses_async_lookup_result(pages, submitted):
    peer_ready = False

    def reduce(tensor, op):
        if tensor.ndim == 2 and not peer_ready:
            tensor[:, 2] = 0

    full = SimpleNamespace(
        build_external_linker_transfer=lambda phase, node, hashes: PoolTransfer(
            name=PoolName.KV, keys=list(hashes)
        )
    )
    cache = _cache_for_wrapper(
        _components_tuple=(full,),
        page_size=2,
        tree_core=SimpleNamespace(enable_external_cache_linker=False, is_eagle=False),
        _all_reduce_attn_groups=reduce,
    )
    backend = _FakeLinker()
    backend.prefetch_async_lookup = True
    backend.waiting_queue_prefetch_enabled = lambda: True
    backend.get_host_prefetch_status = (
        lambda rid: "no_prefetch_needed" if submitted else None
    )
    lookup = Future()
    backend.submit_lookup = MagicMock(return_value=lookup)
    backend.lookup = MagicMock(side_effect=AssertionError("synchronous lookup"))
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    req = SimpleNamespace(rid="host-prefetch", bootstrap_room=123)
    key = RadixKey(array("q", [1, 2, 3, 4]))
    result = MatchResult(
        device_indices=torch.empty(0, dtype=torch.int64),
        last_device_node=0,
        last_host_node=0,
        best_match_node=0,
    )

    assert wrapper.load_mode == "layer_wise"
    assert wrapper.match(key, req, result, defer_external_lookup=True) is result
    backend.submit_lookup.assert_called_once()
    assert wrapper.get_host_prefetch_admission_state(req.rid) == "pending"
    lookup.set_result([pages] if pages else [])
    assert wrapper.poll_host_prefetch_lookups([req.rid], set()) == []

    peer_ready = True
    jobs = wrapper.poll_host_prefetch_lookups([req.rid], set())
    assert len(jobs) == pages
    if jobs:
        assert jobs[0].bootstrap_room == req.bootstrap_room
        assert len(jobs[0].transfers[0].keys) == pages
        assert wrapper.get_host_prefetch_admission_state(req.rid) == "pending"
        # Both Host reuse and a declined transfer reuse the completed lookup.
        assert (
            wrapper.complete_host_prefetch_submission(jobs[0], submitted) == submitted
        )
    assert wrapper.match(key, req, result).host_hit_length == pages * cache.page_size
    if pages and submitted:
        wrapper.release_host_lookup_result(req.rid)
        assert req.rid in wrapper.host_prefetch_hits
    assert not wrapper.host_lookup_results
    backend.lookup.assert_not_called()
    assert not wrapper.pending_host_lookups
    assert not wrapper.device_prefetches

    req.rid = "cancelled-host-prefetch"
    lookup = Future()
    assert lookup.set_running_or_notify_cancel()
    backend.submit_lookup.return_value = lookup
    wrapper.match(key, req, result, defer_external_lookup=True)
    wrapper.release_request(req.rid)
    lookup.set_result([1])
    assert wrapper.poll_host_prefetch_lookups([req.rid], set()) == []
