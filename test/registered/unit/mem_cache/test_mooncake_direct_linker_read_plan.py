import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    DFS_BATCH_GET_ADMISSION_TIMEOUT,
    DFS_BATCH_GET_TIMEOUT,
    MooncakeDirectLinker,
    ReadPlanLoadCounter,
)
from sglang.srt.mem_cache.unified_cache_linker import DevicePoolEntry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMooncakeDirectLinkerReadPlan(CustomTestCase):
    def _layout_linker(self, *, packed=True):
        linker = self._read_plan_linker(prefetch=False)
        linker.read_plan_enabled = False
        linker.read_layout_enabled = True
        linker.num_layers = 2
        buffers = [
            [torch.zeros((4, 2), dtype=torch.uint8) for _ in range(2)] for _ in range(2)
        ]
        pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=buffers,
            layer_mapping={0: 0, 1: 1},
            page_size=1,
            rows_are_pages=True,
            packed=packed,
        )
        pool.get_prepared_layer_range_meta = Mock(
            side_effect=AssertionError("ReadLayout must expand addresses in C++")
        )
        linker.pools = {PoolName.KV: pool}
        linker.layer_done_counter = Mock()
        linker.storage._get_hybrid_page_component_keys = lambda keys, _: (
            keys if packed else [f"{key}:{i}" for key in keys for i in range(2)],
            1 if packed else 2,
        )
        linker.storage._tag_keys = lambda keys: keys
        linker.storage.store.batch_get_session_start.return_value = (
            [0, 0] if packed else [0, 0, 0, 0]
        )
        linker.storage.store.batch_get_into_layouts.return_value = (
            [[4, 4]] if packed else [[2, 2, 2, 2]]
        )
        transfers = [
            [
                PoolTransfer(
                    name=PoolName.KV, keys=["a", "b"], host_indices=torch.tensor([3, 1])
                )
            ]
        ]
        native = types.SimpleNamespace(
            ReadComponent=lambda **kw: types.SimpleNamespace(**kw),
            ReadLayout=lambda **kw: types.SimpleNamespace(**kw),
            ReadKeyMapping=types.SimpleNamespace(
                PER_ROW="row", PER_ROW_COMPONENT="component"
            ),
        )
        return linker, transfers, native

    def test_read_layout_uses_native_strides_and_preserves_key_mapping(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                linker, transfers, native = self._layout_linker(packed=packed)
                with patch.dict("sys.modules", {"mooncake.store": native}):
                    self.assertTrue(linker.load_layer_wise(0, transfers))
                store = linker.storage.store
                self.assertEqual(store.batch_get_into_layouts.call_count, 2)
                store.batch_get_into_multi_buffer_ranges.assert_not_called()
                store.batch_get_session_end.assert_called_once()
                for layer, invocation in enumerate(
                    store.batch_get_into_layouts.call_args_list
                ):
                    layout = invocation.args[0][0]
                    self.assertEqual(layout.rows, [3, 1])
                    self.assertEqual(
                        layout.key_mapping, "row" if packed else "component"
                    )
                    self.assertEqual(
                        [c.source_offset for c in layout.components],
                        [layer * 2, 4 + layer * 2] if packed else [layer * 2] * 2,
                    )
                self.assertEqual(
                    linker.layer_done_counter.complete.call_args_list,
                    [call(0, 0), call(0, 1)],
                )

    def test_read_layout_failure_releases_sessions_without_exposing_layer(self):
        # Incomplete results fail before publication. A later short read
        # leaves an already published layer available.
        for bad_result, failed_layer in (([], 0), ([[4, 3]], 1)):
            with self.subTest(result=bad_result, layer=failed_layer):
                linker, transfers, native = self._layout_linker()
                store = linker.storage.store
                store.batch_get_into_layouts.side_effect = (
                    [[[4, 4]]] * failed_layer + [bad_result]
                )
                with patch.dict("sys.modules", {"mooncake.store": native}), self.assertLogs(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
                    level="ERROR",
                ):
                    self.assertFalse(linker.load_layer_wise(0, transfers))

                self.assertEqual(
                    store.batch_get_into_layouts.call_count, failed_layer + 1
                )
                store.batch_get_session_end.assert_called_once_with(["a", "b"])
                linker.layer_done_counter.fail.assert_called_once()
                self.assertEqual(
                    linker.layer_done_counter.complete.call_args_list,
                    [call(0, layer) for layer in range(failed_layer)],
                )

    def test_read_layout_skips_unmapped_layers(self):
        linker, transfers, native = self._layout_linker()
        linker.pools[PoolName.KV].layer_mapping = {1: 1}
        with patch.dict("sys.modules", {"mooncake.store": native}):
            self.assertTrue(linker.load_layer_wise(0, transfers))
        linker.storage.store.batch_get_into_layouts.assert_called_once()
        self.assertEqual(
            linker.layer_done_counter.complete.call_args_list, [call(0, 0), call(0, 1)]
        )

    def test_read_plan_failure_is_deferred_until_after_forward(self):
        counter = ReadPlanLoadCounter(num_layers=2)
        index = counter.update_producer()
        counter.set_consumer(index)
        plan = Mock()
        plan.wait.side_effect = RuntimeError("range get failed: rc=-707")
        counter.bind(index, plan)

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ) as logs:
            counter.wait_until(0)
            counter.wait_until(1)

        self.assertEqual(len(logs.output), 1)
        self.assertNotIn(index, counter.plans)
        self.assertNotIn(index, counter.reported)

    def test_successful_read_plan_load_reports_success(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.read_plan_enabled = True
        linker.host_prefetch_enabled = False
        linker.tp_rank = 0
        linker.load_with_read_plan = Mock()

        success = linker.load_layer_wise(7, [])

        self.assertIs(success, True)
        linker.load_with_read_plan.assert_called_once_with(7, [])

    def _read_plan_linker(self, *, prefetch):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.load_layer_group = 1
        linker.load_threads = 1
        linker.load_io_executor = ThreadPoolExecutor(1)
        self.addCleanup(linker.load_io_executor.shutdown)
        linker.read_plan_enabled = True
        linker.host_prefetch_enabled = prefetch
        linker.read_plan_reuse_ranges = False
        linker.enable_page_wise_load = False
        linker.tp_rank = 0
        linker.num_layers = 1
        linker.pools = {}
        linker.storage = types.SimpleNamespace(
            store=Mock(),
            get_local_dfs_health_policy=Mock(return_value=(True, True)),
            _report_dfs_operation_timeout=Mock(),
        )
        linker._prepare_read_plan_layouts = Mock(return_value=[])
        linker._prepare_expanded_load = Mock(
            side_effect=AssertionError("unexpected Python session preparation")
        )
        linker.abort_prepared_load = Mock()
        linker.layer_done_counter = ReadPlanLoadCounter(num_layers=1)
        linker.layer_done_counter.update_producer()
        return linker

    def test_prefetch_off_read_plan_owns_sessions(self):
        linker = self._read_plan_linker(prefetch=False)
        transfers = [[PoolTransfer(name=PoolName.KV, keys=["page"])]]

        self.assertTrue(linker.load_layer_wise(0, transfers))

        linker._prepare_expanded_load.assert_not_called()
        linker.abort_prepared_load.assert_not_called()
        linker.storage.store.create_read_plan.assert_called_once_with(
            [],
            1,
            reuse_ranges=False,
            page_wise=False,
            borrowed_sessions=False,
            buffer_owners=linker.pools,
        )
        linker.storage.store.create_read_plan.return_value.run.assert_called_once()

    def test_prefetch_on_read_plan_borrows_prepared_sessions(self):
        linker = self._read_plan_linker(prefetch=True)
        linker.session_lock = threading.Lock()
        linker.prepared_load_sessions = {"rid": ["tagged-page"]}
        transfers = [[PoolTransfer(name=PoolName.KV, keys=["page"])]]

        self.assertTrue(linker.load_layer_wise(0, transfers, request_ids=["rid"]))

        linker._prepare_expanded_load.assert_not_called()
        self.assertTrue(
            linker.storage.store.create_read_plan.call_args.kwargs["borrowed_sessions"]
        )
        linker.abort_prepared_load.assert_called_once_with("rid")

    def test_prefetch_load_without_prepared_session_fails_closed(self):
        for read_plan_enabled in (True, False):
            with self.subTest(read_plan_enabled=read_plan_enabled):
                linker = self._read_plan_linker(prefetch=True)
                linker.read_plan_enabled = read_plan_enabled
                linker.session_lock = threading.Lock()
                linker.prepared_load_sessions = {}
                transfers = [[PoolTransfer(name=PoolName.KV, keys=["page"])]]

                with self.assertLogs(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
                    level="ERROR",
                ) as logs:
                    self.assertFalse(
                        linker.load_layer_wise(
                            0, transfers, request_ids=["missing-rid"]
                        )
                    )

                self.assertIn(
                    "Load admitted without prepared session: rid=missing-rid",
                    logs.output[0],
                )
                linker._prepare_expanded_load.assert_not_called()
                store = linker.storage.store
                store.create_read_plan.assert_not_called()
                store.batch_get_session_start.assert_not_called()
                store.batch_get_session_start_with_sources.assert_not_called()
                store.batch_get_session_refresh.assert_not_called()
                store.batch_get_session_prefetch.assert_not_called()
                store.batch_get_into_multi_buffer_ranges.assert_not_called()
                linker.abort_prepared_load.assert_called_once_with("missing-rid")

    def test_prefetch_off_read_plan_failure_skips_python_session_cleanup(self):
        linker = self._read_plan_linker(prefetch=False)
        linker.storage.store.create_read_plan.return_value.run.side_effect = (
            RuntimeError("read failed")
        )
        transfers = [[PoolTransfer(name=PoolName.KV, keys=["page"])]]

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, transfers))

        linker._prepare_expanded_load.assert_not_called()
        linker.abort_prepared_load.assert_not_called()

    def test_read_plan_timeout_marks_dfs_read_unavailable(self):
        linker = self._read_plan_linker(prefetch=False)
        linker.storage.store.create_read_plan.return_value.run.side_effect = (
            RuntimeError(
                "Mooncake read plan range get failed at group=-1 "
                "key_index=0 rc=-1607 expected=4096"
            )
        )

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, []))

        linker.storage._report_dfs_operation_timeout.assert_called_once_with(
            "read", -1607
        )

    def test_read_plan_non_timeout_error_does_not_change_dfs_policy(self):
        linker = self._read_plan_linker(prefetch=False)
        linker.storage.store.create_read_plan.return_value.run.side_effect = (
            RuntimeError(
                "Mooncake read plan range get failed at group=-1 "
                "key_index=0 rc=-1601 expected=4096"
            )
        )

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, []))

        linker.storage._report_dfs_operation_timeout.assert_not_called()

    def test_read_plan_admission_timeout_does_not_change_dfs_policy(self):
        linker = self._read_plan_linker(prefetch=False)
        linker.storage.store.create_read_plan.return_value.run.side_effect = (
            RuntimeError(
                "Mooncake read plan range get failed at group=-1 "
                "key_index=0 rc=-1608 expected=4096"
            )
        )

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, []))

        linker.storage._report_dfs_operation_timeout.assert_not_called()

    def test_borrowed_read_plan_reselects_memory_when_dfs_is_disabled(self):
        linker = self._read_plan_linker(prefetch=True)
        linker.storage.get_local_dfs_health_policy.return_value = (False, True)
        linker.session_lock = threading.Lock()
        linker.prepared_load_sessions = {"rid": ["tagged-page"]}
        linker.session_refcounts = {"tagged-page": 1}
        linker.session_sources = {"tagged-page": "dfs"}
        linker.session_lease_base = {"tagged-page": 1.0}
        linker._prepare_read_plan_layouts.return_value = [
            (["tagged-page"], [0], True, [[]])
        ]
        store = linker.storage.store
        store.batch_get_session_start_with_sources.return_value = (
            [0],
            ["memory"],
        )

        self.assertTrue(linker.load_layer_wise(0, [], request_ids=["rid"]))

        store.batch_get_session_start_with_sources.assert_called_once_with(
            ["tagged-page"]
        )
        self.assertEqual(linker.session_sources["tagged-page"], "memory")
        store.create_read_plan.return_value.run.assert_called_once()

    def test_borrowed_read_plan_rejects_dfs_source_when_dfs_is_disabled(self):
        linker = self._read_plan_linker(prefetch=True)
        linker.storage.get_local_dfs_health_policy.return_value = (False, True)
        linker.storage.store.batch_get_session_start_with_sources.return_value = (
            [0],
            ["dfs"],
        )
        layouts = [(["tagged-page"], [0], True, [[]])]

        with self.assertRaisesRegex(
            RuntimeError, "no usable memory replica.*sources=\\['dfs'\\]"
        ):
            linker._reselect_read_plan_sessions_if_needed(layouts)

    def test_prefetch_off_legacy_load_batches_sessions_by_pool(self):
        for page_wise in (False, True):
            with self.subTest(page_wise=page_wise):
                linker = self._read_plan_linker(prefetch=False)
                linker.read_plan_enabled = False
                linker.enable_page_wise_load = page_wise
                linker.page_wise_load_threshold = 1
                del linker._prepare_read_plan_layouts
                linker.storage._get_hybrid_page_component_keys = Mock(
                    side_effect=lambda keys, _: (keys, 1)
                )
                linker.storage._tag_keys = lambda keys: [
                    f"tagged:{key}" for key in keys
                ]
                linker.pools = {
                    PoolName.KV: types.SimpleNamespace(
                        prepare_locations=lambda indices: list(indices),
                        get_prepared_layer_range_meta=lambda locations, _: (
                            [[index] for index in locations],
                            [[8] for _ in locations],
                            [[0] for _ in locations],
                        ),
                    )
                }
                store = linker.storage.store
                store.batch_get_session_start.return_value = [0, 0]
                store.batch_get_into_multi_buffer_ranges.return_value = [8, 8]
                linker.layer_done_counter = Mock()
                events = []
                store.batch_get_session_end.side_effect = lambda _: events.append("end")
                linker.layer_done_counter.complete.side_effect = (
                    lambda *_: events.append("complete")
                )
                transfers = [
                    [PoolTransfer(name=PoolName.KV, keys=["a"], host_indices=[1])],
                    [PoolTransfer(name=PoolName.KV, keys=["b"], host_indices=[2])],
                ]

                self.assertTrue(linker.load_layer_wise(0, transfers))

                store.batch_get_session_start.assert_called_once_with(
                    ["tagged:a", "tagged:b"]
                )
                store.batch_get_session_end.assert_called_once_with(
                    ["tagged:a", "tagged:b"]
                )
                self.assertEqual(
                    events, ["end", "complete"] if page_wise else ["complete", "end"]
                )
                self.assertEqual(
                    linker.storage._get_hybrid_page_component_keys.call_count, 2
                )
                linker._prepare_expanded_load.assert_not_called()
                linker.abort_prepared_load.assert_not_called()

    def _legacy_load_linker(self, store):
        linker = self._read_plan_linker(prefetch=False)
        linker.read_plan_enabled = False
        linker.storage.store = store
        linker.pools = {
            name: types.SimpleNamespace(prepare_locations=lambda indices: list(indices))
            for name in (PoolName.KV, PoolName.SWA)
        }
        linker.storage._get_hybrid_page_component_keys = lambda keys, _: (keys, 1)
        linker.storage._tag_keys = lambda keys: list(keys)
        linker.storage.failed_get_cache = Mock()
        linker.layer_done_counter = Mock()
        return linker

    def test_partial_session_start_releases_keys_across_pools(self):
        store = Mock()
        sessions = set()
        keys = ["present", "missing"]

        def start(batch):
            sessions.update(key for key in batch if key != "missing")
            return [0 if key == "present" else -702 for key in batch]

        store.batch_get_session_start.side_effect = start
        store.batch_get_session_end.side_effect = sessions.difference_update
        linker = self._legacy_load_linker(store)
        transfers = [
            [
                PoolTransfer(name=PoolName.KV, keys=["present"], host_indices=[0]),
                PoolTransfer(name=PoolName.SWA, keys=["missing"], host_indices=[1]),
            ]
        ]

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, transfers))

        self.assertFalse(sessions)
        self.assertEqual(store.batch_get_session_start.call_args_list, [call(keys)] * 2)
        store.batch_get_session_end.assert_called_once_with(keys)
        linker.storage.failed_get_cache.update_batch.assert_called_once_with(
            [], ["missing"]
        )
        linker.layer_done_counter.complete.assert_not_called()

    def test_partial_session_start_retry_exception_releases_current_batch(self):
        store = Mock()
        sessions = set()
        retry_error = RuntimeError("retry failed")

        def start(keys):
            if store.batch_get_session_start.call_count == 1:
                sessions.add("present")
                return [0, -702]
            raise retry_error

        store.batch_get_session_start.side_effect = start
        store.batch_get_session_end.side_effect = (
            lambda keys: sessions.difference_update(keys)
        )
        linker = self._legacy_load_linker(store)
        transfers = [
            [
                PoolTransfer(
                    name=PoolName.KV,
                    keys=["present", "missing"],
                    host_indices=[0, 1],
                )
            ]
        ]

        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
            level="ERROR",
        ):
            self.assertFalse(linker.load_layer_wise(0, transfers))

        self.assertEqual(sessions, set())
        store.batch_get_session_start.assert_has_calls(
            [call(["present", "missing"])] * 2
        )
        store.batch_get_session_end.assert_called_once_with(["present", "missing"])
        linker.storage.failed_get_cache.update_batch.assert_not_called()
        linker.layer_done_counter.fail.assert_called_once_with(0, retry_error)
        linker.layer_done_counter.complete.assert_not_called()

    def test_combined_session_start_follows_destination_fence(self):
        store = Mock()
        linker = self._legacy_load_linker(store)
        events = Mock()
        events.attach_mock(store.batch_get_session_start, "start")
        events.attach_mock(store.batch_get_session_end, "end")
        ready = types.SimpleNamespace(synchronize=events.fence)
        store.batch_get_session_start.return_value = [0, 0]
        for name, pool in linker.pools.items():
            prepare_locations = pool.prepare_locations

            def locations(indices, name=name, prepare=prepare_locations):
                events.locations(name)
                return prepare(indices)

            def metadata(rows, layer, name=name):
                self.assertIsInstance(rows, np.ndarray)
                self.assertEqual(rows.dtype, np.int64)
                events.metadata(name, rows.tolist(), layer)
                return [[int(rows[0])]], [[8]], [[0]]

            pool.prepare_locations = locations
            pool.get_prepared_layer_range_meta = metadata
        store.batch_get_into_multi_buffer_ranges.return_value = [8]

        transfers = [
            [
                PoolTransfer(name=PoolName.KV, keys=["kv"], host_indices=[0]),
                PoolTransfer(name=PoolName.SWA, keys=["swa"], host_indices=[1]),
            ]
        ]

        self.assertTrue(linker.load_layer_wise(0, transfers, ready_event=ready))

        self.assertEqual(
            events.mock_calls,
            [
                call.fence(),
                call.start(["kv", "swa"]),
                call.locations(PoolName.KV),
                call.locations(PoolName.SWA),
                call.metadata(PoolName.KV, [0], 0),
                call.metadata(PoolName.SWA, [1], 0),
                call.end(["kv", "swa"]),
            ],
        )

    def test_range_reads_report_dfs_io_timeout(self):
        transfers = [
            [PoolTransfer(name=PoolName.KV, keys=["a", "b"], host_indices=[0, 1])]
        ]
        for page_wise in (False, True):
            with self.subTest(page_wise=page_wise):
                store = Mock()
                store.batch_get_session_start.return_value = [0, 0]
                store.batch_get_into_multi_buffer_ranges.return_value = [DFS_BATCH_GET_TIMEOUT] * 2
                linker = self._legacy_load_linker(store)
                linker.enable_page_wise_load = page_wise
                linker.page_wise_load_threshold = 1
                linker.pools[PoolName.KV].get_prepared_layer_range_meta = Mock(
                    return_value=([[100], [108]], [[8], [8]], [[0], [0]])
                )

                with self.assertLogs(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
                    level="ERROR",
                ):
                    self.assertFalse(linker.load_layer_wise(0, transfers))

                linker.storage._report_dfs_operation_timeout.assert_called_once_with(
                    "read", DFS_BATCH_GET_TIMEOUT
                )
                linker.layer_done_counter.fail.assert_called_once()
                linker.layer_done_counter.complete.assert_not_called()
                store.batch_get_session_end.assert_called_once_with(["a", "b"])



    def test_compact_read_checks_every_pool_before_completing_a_layer(self):
        transfers = [
            [
                PoolTransfer(name=PoolName.KV, keys=["kv"], host_indices=[0]),
                PoolTransfer(name=PoolName.SWA, keys=["swa"], host_indices=[1]),
            ]
        ]
        cases = (
            (
                [[DFS_BATCH_GET_ADMISSION_TIMEOUT], [DFS_BATCH_GET_ADMISSION_TIMEOUT]],
                False,
            ),
            ([[DFS_BATCH_GET_ADMISSION_TIMEOUT], [DFS_BATCH_GET_TIMEOUT]], True),
        )
        for results, report_timeout in cases:
            with self.subTest(results=results):
                store = Mock()
                store.batch_get_session_start.return_value = [0, 0]
                store.batch_get_into_layouts.return_value = results
                linker = self._legacy_load_linker(store)
                linker.read_layout_enabled = True
                for name, size in ((PoolName.KV, 8), (PoolName.SWA, 4)):
                    pool = linker.pools[name]
                    pool.get_layer_range_components = Mock(return_value=[(100, 8, size, 0)])
                    pool.packed = True
                store_module = types.ModuleType("mooncake.store")
                store_module.ReadComponent = types.SimpleNamespace
                store_module.ReadLayout = types.SimpleNamespace
                store_module.ReadKeyMapping = types.SimpleNamespace(PER_ROW="packed")
                with patch.dict("sys.modules", {"mooncake.store": store_module}), self.assertLogs(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
                    level="ERROR",
                ):
                    self.assertFalse(linker.load_layer_wise(0, transfers))

                layouts = store.batch_get_into_layouts.call_args.args[0]
                self.assertEqual([layout.keys for layout in layouts], [["kv"], ["swa"]])
                report = linker.storage._report_dfs_operation_timeout
                if report_timeout:
                    report.assert_called_once_with("read", DFS_BATCH_GET_TIMEOUT)
                else:
                    report.assert_not_called()
                linker.layer_done_counter.fail.assert_called_once()
                linker.layer_done_counter.complete.assert_not_called()
                store.batch_get_session_end.assert_called_once_with(["kv", "swa"])

    def test_layer_ranges_preserve_layout_and_row_order(self):
        buffers = [torch.zeros((6, width), dtype=torch.uint8) for width in (3, 5)]
        for packed in (True, False):
            pool = DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[[buffer] for buffer in buffers],
                layer_mapping={0: 0},
                page_size=1,
                rows_are_pages=True,
                packed=packed,
            )
            for rows in ([4, 0, 4], []):
                ptrs = [[buffer[row].data_ptr() for buffer in buffers] for row in rows]
                offsets = [0, 3 if packed else 0]
                expected = (ptrs, [[3, 5]] * len(rows), [offsets] * len(rows))
                if not packed:
                    expected = tuple(
                        [[value] for row in part for value in row] for part in expected
                    )
                for locations in (rows, np.asarray(rows, dtype=np.int64)):
                    with self.subTest(packed=packed, rows=rows, kind=type(locations)):
                        self.assertEqual(
                            pool.get_prepared_layer_range_meta(locations, 0), expected
                        )

    def test_layout_expands_packed_layer_mapping(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.num_layers = 3
        linker.storage = types.SimpleNamespace(
            _get_hybrid_page_component_keys=lambda keys, _: (keys, 1),
            _tag_keys=lambda keys: [f"tagged:{key}" for key in keys],
        )

        pool = types.SimpleNamespace(
            layer_mapping={0: (0, 2), 1: 1},
            buffer_meta=[
                [(100, 10, 1), (110, 11, 2), (120, 12, 3)],
                [(200, 20, 4), (210, 21, 5), (220, 22, 6)],
            ],
            _component_offsets=[[7, 8, 9], [17, 18, 19]],
            packed=True,
            prepare_locations=lambda indices: [int(value) for value in indices],
        )
        linker.pools = {PoolName.KV: pool}

        transfer = PoolTransfer(
            name=PoolName.KV,
            host_indices=torch.tensor([4, 5]),
            keys=["page-0"],
        )
        layouts = linker._prepare_read_plan_layouts([[transfer]])

        self.assertEqual(len(layouts), 1)
        keys, locations, packed, layers = layouts[0]
        self.assertEqual(keys, ["tagged:page-0"])
        self.assertEqual(locations, [4, 5])
        self.assertTrue(packed)
        self.assertEqual(
            layers,
            [
                [
                    (100, 10, 1, 7),
                    (120, 12, 3, 9),
                    (200, 20, 4, 17),
                    (220, 22, 6, 19),
                ],
                [(110, 11, 2, 8), (210, 21, 5, 18)],
                [],
            ],
        )

    def test_host_prefetch_submission_does_not_prepare_inline(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.host_prefetch_enabled = True
        linker.host_prefetch_limit = 8
        linker.host_prefetch_generation = 0
        linker.host_prefetch_lock = threading.Lock()
        linker.host_prefetch_entries = {}
        linker.host_prefetch_queue = Queue()
        linker.prepare_load = Mock(
            side_effect=AssertionError(
                "session preparation must run on the prefetch worker"
            )
        )
        transfer = PoolTransfer(name=PoolName.KV, keys=["page-a"])

        self.assertTrue(linker.submit_host_prefetch("rid", [transfer]))
        linker.prepare_load.assert_not_called()
        self.assertEqual(linker.get_host_prefetch_status("rid"), "queued")
        queued_rid, queued_transfers = linker.host_prefetch_queue.get_nowait()
        self.assertEqual(queued_rid, "rid")
        self.assertEqual(queued_transfers, [transfer])
        linker.host_prefetch_queue.task_done()


if __name__ == "__main__":
    unittest.main()
