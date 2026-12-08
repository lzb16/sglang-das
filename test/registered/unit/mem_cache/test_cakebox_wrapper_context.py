"""Best-effort single-route external linker completion tests."""

import types
import unittest

import torch

from sglang.srt.mem_cache.unified_cache_linker import UnifiedCacheLinkerWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class Backend:
    def __init__(self):
        self.calls = []
        self.results = []
        self.accept = True

    def offload(self, transfers, req=None):
        if req is None:
            return False
        self.calls.append(dict(req.business_params))
        return self.accept

    def cancel_queued_load(self, rid):
        return False

    def num_completed_offloads(self):
        return len(self.results)

    def pop_completed_offload(self):
        return self.results.pop(0) in ("COMMITTED", "ACCEPTED")


class Cache:
    def __init__(self):
        self.nodes = {
            1: types.SimpleNamespace(id=1, external_cache_stored=False)
        }
        self._components_tuple = ()
        self.tree_core = self
        self.unlocked = []

    def resolve_node_handle(self, node_id):
        return self.nodes[node_id]

    def inc_lock_ref(self, node_id):
        return types.SimpleNamespace(to_dec_params=lambda: "lock")

    def dec_lock_ref(self, node_id, lock):
        self.unlocked.append(node_id)

    def _all_reduce_attn_groups(self, tensor, op):
        pass


def build():
    wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
    wrapper.cache = Cache()
    wrapper.cache_linker = Backend()
    wrapper._waiting_queue_prefetch_enabled = False
    wrapper.pending_loads = {}
    wrapper.pending_offloads = []
    wrapper.grouped_offloads = {}
    wrapper.hit_markers = {}
    wrapper.pending_host_prefetch_submissions = None
    wrapper.host_prefetch_hits = None
    wrapper.failed_chains = {}
    wrapper.taken_loads = []
    return wrapper


def req(rid, app):
    return types.SimpleNamespace(rid=rid, business_params={"appid": app})


class TestCakeBoxWrapperContext(CustomTestCase):
    def test_cakebox_without_request_skips_offload(self):
        w = build()
        w.offload_nodes([1])
        self.assertFalse(w.cache_linker.calls)
        self.assertFalse(w.pending_offloads)
        self.assertEqual(w.cache.unlocked, [1])
        self.assertFalse(w.cache.nodes[1].external_cache_stored)

    def test_skipped_write_allows_a_later_request_to_try(self):
        w = build()
        a, b = req("a", "deny"), req("b", "allow")
        w.offload_nodes([1], req=a)
        w.offload_nodes([1], req=a)
        w.offload_nodes([1], req=b)
        self.assertEqual(w.cache_linker.calls, [{"appid": "deny"}])
        self.assertTrue(w.cache.nodes[1].external_cache_stored)
        self.assertEqual(w.pending_offloads, [(1, "lock")])
        w.cache_linker.results.append("SKIPPED")
        w.drain_offloads(1)
        self.assertFalse(w.cache.nodes[1].external_cache_stored)
        self.assertFalse(w.has_pending_operations())
        w.offload_nodes([1], req=b)
        self.assertEqual(w.cache_linker.calls, [{"appid": "deny"}, {"appid": "allow"}])
        w.cache_linker.results.append("COMMITTED")
        w.drain_offloads(1)
        self.assertTrue(w.cache.nodes[1].external_cache_stored)
        self.assertFalse(w.pending_offloads)
        self.assertEqual(w.cache.unlocked, [1, 1])

    def test_committed_write_skips_other_route(self):
        for trigger_while_pending in (False, True):
            with self.subTest(trigger_while_pending=trigger_while_pending):
                w = build()
                w.offload_nodes([1], req=req("a", "a"))
                if trigger_while_pending:
                    w.offload_nodes([1], req=req("b", "b"))
                w.cache_linker.results.append("COMMITTED")
                w.drain_offloads(1)
                w.offload_nodes([1], req=req("b", "b"))
                self.assertEqual(w.cache_linker.calls, [{"appid": "a"}])
                self.assertTrue(w.cache.nodes[1].external_cache_stored)
                self.assertFalse(w.has_pending_operations())

    def test_accepted_write_releases_source_and_skips_other_route(self):
        w = build()
        w.offload_nodes([1], req=req("a", "a"))
        w.cache_linker.results.append("ACCEPTED")
        w.drain_offloads(1)
        w.offload_nodes([1], req=req("b", "b"))
        self.assertEqual(w.cache_linker.calls, [{"appid": "a"}])
        self.assertTrue(w.cache.nodes[1].external_cache_stored)
        self.assertEqual(w.cache.unlocked, [1])

    def test_rejected_submission_releases_lock_immediately(self):
        w = build()
        w.cache_linker.accept = False
        w.offload_nodes([1], req=req("a", "deny"))
        self.assertEqual(w.num_completed_offloads(), 0)
        self.assertFalse(w.cache.nodes[1].external_cache_stored)
        self.assertFalse(w.pending_offloads)
        self.assertEqual(w.cache.unlocked, [1])

    def test_backend_can_accept_offload_without_request(self):
        w = build()
        w.cache_linker.offload = lambda transfers, req=None: True
        w.offload_nodes([1])
        self.assertEqual(len(w.pending_offloads), 1)
        w.cache_linker.results.append("COMMITTED")
        w.drain_offloads(1)
        self.assertTrue(w.cache.nodes[1].external_cache_stored)
        self.assertEqual(w.cache.unlocked, [1])

    def test_context_does_not_determine_source_ownership(self):
        w = build()

        def fail(transfers, req):
            self.assertEqual(req.business_params, {"appid": "a"})
            raise RuntimeError("not submitted")

        w.cache_linker.offload = fail
        with self.assertRaisesRegex(RuntimeError, "not submitted"):
            w.offload_nodes([1], req=req("r", "a"))
        self.assertEqual(w.cache.unlocked, [1])
        self.assertFalse(w.pending_offloads)

    def test_other_rank_failed_write_keeps_node_unstored(self):
        w = build()
        w.offload_nodes([1], req=req("a", "allow"))
        w.cache_linker.results.append("COMMITTED")

        def rank_agreement(values, op):
            if op == torch.distributed.ReduceOp.MIN and values.dtype == torch.int:
                values.zero_()

        w.cache._all_reduce_attn_groups = rank_agreement
        w.drain_offloads(1)
        self.assertFalse(w.cache.nodes[1].external_cache_stored)
        self.assertEqual(w.cache.unlocked, [1])

    def test_queue_load_forwards_request_and_retains_lock(self):
        w = build()
        calls = []
        request = types.SimpleNamespace(rid="a")
        w.cache_linker.load = lambda req, transfers: calls.append(req) or True
        w._queue_load(request, 1, [object()], 0)
        self.assertIs(calls[0], request)
        self.assertIn("a", w.pending_loads)
        self.assertFalse(w.cache.unlocked)

    def test_queue_rejection_releases_local_lock(self):
        w = build()
        w.cache_linker.load = lambda req, transfers: False
        w.cache_linker.abort_prepared_load = lambda rid: None
        with self.assertRaisesRegex(RuntimeError, "Failed to queue"):
            w._queue_load(req("a", "allow"), 1, [object()], 0)
        self.assertFalse(w.pending_loads)
        self.assertEqual(w.cache.unlocked, [1])

    def test_mock_uses_base_backend_signatures(self):
        w = build()
        calls = []

        def offload(transfers, req):
            calls.append((transfers, req))
            return True

        w.cache_linker = types.SimpleNamespace(
            offload=offload,
            num_completed_offloads=lambda: 2,
            pop_completed_offload=lambda: True,
            start_layer_wise_loading=lambda: 2,
        )
        request = object()
        w.offload_nodes([1], req=request)
        self.assertEqual(calls, [([], request)])
        self.assertEqual(w.num_completed_offloads(), 1)
        w.drain_offloads(1)
        self.assertEqual(w.cache.unlocked, [1])
        self.assertTrue(w.cache.nodes[1].external_cache_stored)
        self.assertEqual(w.start_layer_wise_loading(), 2)

    def test_plain_mooncake_submit_exception_releases_lock(self):
        w = build()
        error = RuntimeError("submit failed")

        def fail(transfers, req=None):
            raise error

        w.cache_linker = types.SimpleNamespace(offload=fail)
        with self.assertRaises(RuntimeError) as raised:
            w.offload_nodes([1])
        self.assertIs(raised.exception, error)
        self.assertEqual(w.cache.unlocked, [1])
        self.assertFalse(w.pending_offloads)

    def test_plain_mooncake_does_not_release_tree_locks_on_reset_or_close(self):
        for action in ("reset", "close"):
            with self.subTest(action=action):
                w = build()
                w.cache_linker = types.SimpleNamespace(
                    offload=lambda transfers, req=None: True, reset=lambda: None, close=lambda: None
                )
                w.offload_nodes([1])
                getattr(w, action)()
                self.assertFalse(w.cache.unlocked)
                self.assertTrue(w.cache.nodes[1].external_cache_stored)
                if action == "reset":
                    self.assertFalse(w.pending_offloads)

    def test_grouped_mooncake_releases_pending_write_on_reset_and_close(self):
        for action in ("reset", "close"):
            with self.subTest(action=action):
                w = build()
                w.cache_linker = types.SimpleNamespace(
                    grouped_storage=True, reset=lambda: None, close=lambda: None
                )
                w.pending_offloads = [(1, "lock")]
                w.grouped_offloads = {1: True}
                w.storage_plan_sequence = 5
                w.cache.nodes[1].external_cache_stored = True
                getattr(w, action)()
                self.assertEqual(w.cache.unlocked, [1])
                self.assertFalse(w.cache.nodes[1].external_cache_stored)
                self.assertFalse(w.pending_offloads)
                self.assertFalse(w.grouped_offloads)
                self.assertEqual(w.storage_plan_sequence, 0)

    def test_close_keeps_locks_until_backend_drains(self):
        w = build()
        w.offload_nodes([1], req=req("a", "allow"))

        def close():
            self.assertFalse(w.cache.unlocked)
            raise RuntimeError("still transferring")

        w.cache_linker.close = close
        with self.assertRaisesRegex(RuntimeError, "still transferring"):
            w.close()
        self.assertFalse(w.cache.unlocked)
        self.assertEqual(len(w.pending_offloads), 1)
        w.cache_linker.close = lambda: self.assertFalse(w.cache.unlocked)
        w.close()
        # Closing a non-grouped backend does not synthesize a write ACK.
        self.assertFalse(w.cache.unlocked)
        self.assertTrue(w.cache.nodes[1].external_cache_stored)


if __name__ == "__main__":
    unittest.main()
