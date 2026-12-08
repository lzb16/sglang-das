"""Exercise the direct linker and Wrapper on two real CPU Gloo ranks."""

import ast
import importlib.util
import logging
import os
import runpy
import sys
import tempfile
import types
import unittest
from abc import ABC, abstractmethod
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

register_cpu_ci = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "python/sglang/test/ci/ci_register.py")
)["register_cpu_ci"]
register_cpu_ci(
    est_time=10,
    suite="base-a-test-cpu",
    disabled="requires external CakeBox SDK source and a Gloo-enabled PyTorch environment",
)

ROOT = Path(__file__).resolve().parents[4]
SDK = os.environ.get("CAKEBOX_SDK_SRC")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class LocalCounter:
    def __init__(self, name):
        self.name = name
        self.index = -1
        self.futures = {}
        self.reported = set()
        self.waits = []

    def set_consumer(self, index):
        self.index = index

    def wait_until(self, layer):
        self.waits.append((self.index, layer))

    def reset(self):
        self.futures.clear()
        self.reported.clear()


class Pool:
    def __init__(self, layers):
        self.layer_num = layers
        self.counter = None

    def register_layer_transfer_counter(self, counter):
        self.counter = counter


def load_wrapper():
    root = ROOT / "python/sglang/srt/mem_cache"
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules[name] = package
    # Compile the real engine classes without importing device support.
    name = "sglang.srt.mem_cache.unified_cache_linker"
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(
        torch=torch, ABC=ABC, abstractmethod=abstractmethod, NamedTuple=NamedTuple,
        logging=logging, logger=logging.getLogger(name),
        emit=lambda *args, **kwargs: None,
        make_trace=lambda *args: None,
        PoolName=types.SimpleNamespace(SWA="swa", MAMBA="mamba"),
        LinkerTransferPhase=types.SimpleNamespace(LOOKUP="lookup"),
        ExternalLinkerLoadPhase=types.SimpleNamespace(PREPARE="prepare", ABORT="abort"),
    )
    path = root / "unified_cache_linker.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
    ] + [
        node for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {
            "UnifiedCacheLinker", "UnifiedCacheLinkerWrapper",
            "ExternalCacheHitMarker",
        }
    ]
    exec(compile(tree, str(path), "exec"), module.__dict__)
    _load("sglang.srt.mem_cache.storage.cakebox_store.cakebox_direct_linker", root / "storage/cakebox_store/cakebox_direct_linker.py")
    return module


def load_cache_completion(wrapper_module):
    path = ROOT / "python/sglang/srt/mem_cache/unified_radix_cache.py"
    tree = ast.parse(path.read_text())
    cache = next(
        node for node in tree.body if getattr(node, "name", "") == "UnifiedRadixCache"
    )
    methods = {"drain_linker_loads", "_collect_failed_linker_loads", "check_hicache_events"}
    _load(
        "sglang.srt.utils.poll_control_tensors",
        ROOT / "python/sglang/srt/utils/poll_control_tensors.py",
    )
    cache.bases = []
    cache.body = [node for node in cache.body if getattr(node, "name", "") in methods]
    tree.body = [cache]
    namespace = vars(wrapper_module).copy()
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["UnifiedRadixCache"]


def _rank(rank, init_path):
    from datetime import timedelta

    dist.init_process_group(
        "gloo", init_method="file://" + init_path, rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        sys.path.insert(0, SDK)
        wrapper_module = load_wrapper()
        from cakebox_sdk.errors import TransferNotDrained
        from cakebox_sdk.metrics import SafeMetrics

        wrapper_type = wrapper_module.UnifiedCacheLinkerWrapper
        case = unittest.TestCase()
        main, draft, mamba = Pool(4), Pool(2), Pool(1)
        closed = []
        locks = []
        reclaimed = []
        raw = LocalCounter("direct")
        bridge = types.SimpleNamespace(
            layer_done_counter=raw, close=lambda: closed.append(rank)
        )
        bridge_factory = (
            "cakebox_sdk.integrations.sglang.production_bridge.create_sglang_bridge"
        )
        node = types.SimpleNamespace(
            id=1, parent=types.SimpleNamespace(id=0),
            external_cache_stored=False,
        )
        cache = types.SimpleNamespace(
            components=(),
            _components_tuple=(
                types.SimpleNamespace(
                    build_external_linker_transfer=lambda phase, indices, hashes: (
                        types.SimpleNamespace(name="swa", keys=hashes)
                    )
                ),
            ),
            page_size=1,
            pp_size=1,
            tree_core=types.SimpleNamespace(
                detach_external_load_chain=lambda node, anchor: [node],
            ),
            _all_reduce_attn_groups=lambda value, op: dist.all_reduce(value, op=op),
            _failed_linker_rids=[],
            inc_lock_ref=lambda node: types.SimpleNamespace(to_dec_params=lambda: "lock"),
            dec_lock_ref=lambda node, lock: locks.append(node),
            resolve_node_handle=lambda node_id: node,
        )
        args = types.SimpleNamespace(
            unified_cache_external_linker_backend="cakebox", enable_metrics=False,
            served_model_name="model",
        )
        params = types.SimpleNamespace(
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_cache_group=None,
            attn_tp_cache_group=dist.group.WORLD,
            tp_cache_group=dist.group.WORLD,
            token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: main),
            mtp_draft_device_pools=(draft,),
            req_to_token_pool=mamba,
        )

        with patch(bridge_factory, return_value=bridge):
            wrapper = wrapper_type(cache, args, params)
        linker = wrapper.cache_linker
        completion = load_cache_completion(wrapper_module)
        cache.linker = wrapper

        def reclaim_failed_chain(rid):
            reclaimed.append(rid)
            wrapper.take_failed_chain(rid)

        cache._reclaim_failed_linker_chain = reclaim_failed_chain
        cache._collect_failed_linker_loads = types.MethodType(
            completion._collect_failed_linker_loads, cache
        )
        drain_linker_loads = types.MethodType(completion.drain_linker_loads, cache)
        assert type(linker).__name__ == "CakeBoxDirectLinker"
        assert wrapper.layer_done_counter is raw
        request = types.SimpleNamespace(rid="r", business_params={"appid": "a"})
        # Only the adapter sees the SDK type. Keep the original engine ID for
        # every operation, even if it exceeds the SDK request ID limit.
        case.assertIsInstance(linker, wrapper_module.UnifiedCacheLinker)
        long_req = types.SimpleNamespace(rid="长" * 50, business_params={"appid": "a"})
        with patch.object(linker.store, "lookup", return_value=[1]) as lookup:
            assert linker.lookup(long_req, ["transfer"]) == [1]
            context = lookup.call_args.kwargs["context"]
            lookup.assert_called_once_with(long_req.rid, ["transfer"], context=context)
            assert context.request_id != long_req.rid
            assert 1 <= len(context.request_id.encode("utf-8")) <= 128
        for name in ("prepare_load", "load"):
            with patch.object(linker.store, name, return_value=True) as submit:
                assert getattr(linker, name)(long_req, ["transfer"])
                submit.assert_called_once_with(long_req.rid, ["transfer"], context=context)
        with patch.object(linker.store, "abort_prepared_load") as abort:
            linker.abort_prepared_load(long_req.rid)
            abort.assert_called_once_with(long_req.rid)
        with patch.object(linker.store, "revalidate_load", return_value=True) as revalidate:
            assert linker.revalidate_load(["transfer"], req=long_req)
            revalidate.assert_called_once_with(
                ["transfer"], rid=long_req.rid, context=context
            )
        with patch.object(linker.store, "offload", return_value=True) as offload:
            assert not linker.offload(["transfer"])
            offload.assert_not_called()
            assert linker.offload(["transfer"], req=long_req)
            offload.assert_called_once_with(["transfer"], context=context)
            long_req.business_params["appid"] = "changed"
            assert offload.call_args.kwargs["context"].business_params == {"appid": "a"}
            assert context.business_params == {"appid": "a"}

        # A peer can lose its shard after lookup. Both ranks must abort before
        # publishing any tree state, including the rank that prepared a plan.
        cache.tree_core.empty_match_result = types.SimpleNamespace(device_indices=[])
        request.last_node = 0
        wrapper_module.LinkerTransferPhase.LOAD = "load"
        for failure in ("miss", "error"):
            def local_revalidate(transfers, *, rid, context):
                case.assertEqual(context.business_params, request.business_params)
                if rank == 0:
                    if failure == "error":
                        raise RuntimeError("local revalidation failed")
                    return False
                linker.store._revalidated[rid] = object()
                return True

            wrapper.hit_markers["r"] = types.SimpleNamespace(
                device_hit_len=0, tail_hashes=["k"]
            )
            with patch.object(
                linker.store, "revalidate_load", side_effect=local_revalidate
            ), patch.object(wrapper, "_update_load") as update:
                if failure == "error":
                    with case.assertRaises(RuntimeError):
                        wrapper.load_back(request)
                else:
                    case.assertEqual(wrapper.load_back(request), ([], 0))
                update.assert_called_once()
                case.assertEqual(update.call_args.args[0], "abort")
                case.assertNotIn("r", linker.store._revalidated)
                case.assertFalse(wrapper.pending_loads)

        # The wrapper forwards the original request for sparse lookup.
        def lookup_pages(req, transfers):
            assert req is request
            return [1, 3] if rank == 0 else [2, 3]

        linker.lookup = lookup_pages
        wrapper._tail_hashes = lambda key, result, length: key[length:]

        class Match(NamedTuple):
            device_indices: torch.Tensor
            best_match_node: int = 0
            last_host_node: int = 0
            host_hit_length: int = 0
            swa_host_hit_length: int = 0
            mamba_host_hit_length: int = 0

        result = Match(torch.empty(0))
        assert wrapper.match([1, 2, 3], request, result).host_hit_length == 3
        assert wrapper.has_hit("r")

        # When every rank has a complete L1 hit, no external lookup is needed.
        result = Match(torch.empty(3))
        linker.lookup = lambda *args, **kwargs: case.fail("unexpected lookup")
        assert wrapper.match([1, 2, 3], request, result) is result
        assert not wrapper.has_hit("r")

        # Scheduler starts the queued reads, then collects a peer failure.
        linker.load = lambda req, transfers: req is request
        linker.start_layer_wise_loading = lambda: 7
        wait_for_pending_loads = linker.wait_for_pending_loads
        linker.wait_for_pending_loads = lambda: case.fail("wait during completion poll")
        wrapper._queue_load(request, 1, [object()], 0)
        assert "r" in wrapper.pending_loads and locks == []
        assert wrapper.start_layer_wise_loading() == 7
        linker.store._loads.append((["r"], rank == 0))
        assert drain_linker_loads() == ["r"]
        assert locks == [1] and wrapper.take_failed_chain("r") == [1]
        assert not wrapper.pending_loads and not cache._failed_linker_rids

        # The shared read poll consumes only the common ready FIFO prefix.
        wrapper._queue_load(request, 1, [object()], 0)
        if rank == 0:
            linker.store._retained_loads.append(object())
        else:
            linker.store._loads.append((["r"], True))
        assert wrapper.num_completed_loads() == rank
        assert drain_linker_loads() == []
        assert "r" in wrapper.pending_loads and locks == [1]
        # A later failed batch cannot stand in for the missing completion.
        if rank == 0:
            linker.store._loads.append((["later"], False))
        assert wrapper.num_completed_loads() == rank
        assert drain_linker_loads() == []
        assert "r" in wrapper.pending_loads and locks == [1]
        assert len(linker.store._loads) == 1
        if rank == 0:
            assert linker.store._loads.pop() == (["later"], False)
        # Controlled drain for the test double so the write test starts clean.
        if rank == 0:
            linker.store._retained_loads.clear()
            linker.store._loads.append((["r"], True))
        assert drain_linker_loads() == []
        assert locks == [1, 1] and not node.external_cache_stored

        # Use the actual SDK queue. Only the native write worker is stubbed.
        nodes = {i: types.SimpleNamespace(id=i, external_cache_stored=False)
                 for i in (10, 20)}
        cache.resolve_node_handle = nodes.__getitem__
        cache._components_tuple = ()
        bridge.client = types.SimpleNamespace(metrics=SafeMetrics())
        bridge.capture_ready = lambda transfers: None
        store = linker.store

        def commit(ctx, transfers, ready, event, completion):
            completion.set_result("COMMITTED")

        store._run_offload = commit
        write_req = types.SimpleNamespace(rid="write", business_params={})

        cache._sync_dfs_health_policy = lambda: None
        poll = types.MethodType(completion.check_hicache_events, cache)

        locks.clear()
        # Rank 0 cannot queue X. Y still matches Y on both ranks.
        for failure in ("capacity", "submit"):
            nodes[10].external_cache_stored = nodes[20].external_cache_stored = False
            if rank == 0:
                target = (patch.object(store._offload_slots, "acquire", return_value=False)
                          if failure == "capacity" else
                          patch.object(store._offload_worker, "submit", side_effect=RuntimeError("full")))
                with target:
                    wrapper.offload_nodes([10], req=write_req)
            else:
                wrapper.offload_nodes([10], req=write_req)
            wrapper.offload_nodes([20], req=write_req)
            assert wrapper.pending_offloads == [(10, "lock"), (20, "lock")]
            assert all(n.external_cache_stored for n in nodes.values())
            store.wait_for_pending_loads()
            poll()
            assert not nodes[10].external_cache_stored
            assert nodes[20].external_cache_stored
            assert locks == [10, 20] and not wrapper.pending_offloads
            assert store.num_completed_offloads() == 0
            locks.clear()

        # A failed write is one FIFO result. Its peer must retry the same node.
        def fail_one(ctx, transfers, ready, event, completion):
            completion.set_result("FAILED" if rank == 0 else "COMMITTED")

        store._run_offload = fail_one
        wrapper.offload_nodes([10], req=write_req)
        store.wait_for_pending_loads()
        poll()
        assert not nodes[10].external_cache_stored
        assert locks == [10] and not wrapper.pending_offloads
        locks.clear()

        # An unconfirmed transfer has no terminal result. The existing MIN
        # keeps both sources pinned until the SDK can safely drain.
        def hold_one(ctx, transfers, ready, event, completion):
            if rank == 0:
                store._retained.append(transfers)
            else:
                completion.set_result("COMMITTED")

        store._run_offload = hold_one
        wrapper.offload_nodes([10], req=write_req)
        if rank == 0:
            with case.assertRaises(TransferNotDrained):
                store.wait_for_pending_loads()
        else:
            store.wait_for_pending_loads()
        assert wrapper.num_completed_offloads() == rank
        poll()
        assert store.num_completed_offloads() == rank and not locks
        assert wrapper.pending_offloads == [(10, "lock")]
        linker.wait_for_pending_loads = wait_for_pending_loads
        if rank == 0:
            with case.assertRaises(TransferNotDrained):
                wrapper.close()
        store._retained.clear()
        wrapper.close()
        # Close is not a completion ACK for this non-grouped backend.
        assert not locks
    finally:
        dist.destroy_process_group()


class CakeBoxCounterGlooTest(unittest.TestCase):
    @unittest.skipUnless(
        SDK and dist.is_gloo_available(), "SDK source and Gloo required"
    )
    def test_direct_linker_two_rank_completion_and_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "gloo")
            mp.spawn(_rank, args=(path,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
