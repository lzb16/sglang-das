"""Grouped objects must restore subpages through native strided layouts."""

import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import test_mooncake_direct_linker_storage_groups as groups

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.linker_storage_groups import StoragePageRef
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class LayoutMemoryStore(groups.MemoryStore):
    """Execute the native descriptor contract against byte-addressed objects."""

    def __init__(self):
        super().__init__()
        self.layout_calls = []
        self.prefetch_batch_calls = []

    def batch_get_into_layouts(self, layouts):
        from mooncake.store import ReadKeyMapping

        self.layout_calls.append(layouts)
        results = []
        for layout in layouts:
            assert layout.key_mapping == ReadKeyMapping.PER_ROW
            assert len(layout.keys) == len(layout.rows)
            transferred = []
            for key, row in zip(layout.keys, layout.rows):
                assert key in self.sessions
                if self.fail_get:
                    transferred.append(-1)
                    continue
                blob = self.prefetched.get(key, self.objects[key])
                total = 0
                for item in layout.components:
                    value = blob[
                        item.source_offset : item.source_offset + item.byte_count
                    ]
                    if len(value) != item.byte_count:
                        total = -1
                        break
                    ctypes.memmove(
                        item.destination_base + row * item.destination_stride,
                        value,
                        item.byte_count,
                    )
                    total += item.byte_count
                transferred.append(total)
            results.append(transferred)
        return results

    def batch_get_session_prefetch_batch(self, requests):
        self.prefetch_batch_calls.append(requests)
        return [self.batch_get_session_prefetch(keys) for keys in requests]


@pytest.fixture(params=["python", "native"])
def layout_api(monkeypatch, request):
    if request.param == "native":
        native = pytest.importorskip("mooncake.store")
        if not hasattr(native, "ReadLayout"):
            pytest.skip("Mooncake wheel does not export ReadLayout")
    else:
        native = SimpleNamespace(
            ReadComponent=SimpleNamespace,
            ReadKeyMapping=SimpleNamespace(
                PER_ROW="row", PER_ROW_COMPONENT="component"
            ),
            ReadLayout=SimpleNamespace,
        )
        monkeypatch.setitem(sys.modules, "mooncake.store", native)
    monkeypatch.setattr(groups, "MemoryStore", LayoutMemoryStore)
    return native


def configure_layout(linker, *, page_wise=False, parallel=False):
    linker.read_layout_enabled = True
    linker._initialize_read_layout()
    assert linker.read_layout_enabled
    linker.enable_page_wise_load = page_wise
    linker.load_threads = 2 if parallel else 1
    linker.load_layer_group = 2 if parallel else 1
    linker.load_io_executor = ThreadPoolExecutor(2) if parallel else None


@pytest.mark.parametrize("size", [128, 256])
@pytest.mark.parametrize("mode", ["layer", "page", "parallel"])
def test_grouped_layout_subpages_and_shared_targets(layout_api, size, mode):
    """Keep object-relative offsets for partial hits and repeated destinations."""
    linker = groups.make_linker(storage_page_size=size)
    width = size // 64
    keys = list("abcdefgh"[: 2 * width])
    source_rows = list(range(2 * width))
    assert linker._offload_grouped(
        groups.expanded(
            linker, groups.transfer(keys, source_rows, pages_per_object=width)
        )
    )
    # Interleave objects, cover every half, and restore the same subpage twice.
    sources = [width + half for half in range(width)] + [width - 1, width + 1]
    destinations = list(range(8, 8 + width)) + [6, 7]
    transfers = []
    for source, destination in zip(sources, destinations):
        anchor = keys[(source // width + 1) * width - 1]
        transfers.append(
            groups.expanded(
                linker,
                PoolTransfer(
                    name=PoolName.KV,
                    keys=[keys[source]],
                    storage_refs=[StoragePageRef(anchor, source % width, width)],
                    device_indices=torch.arange(
                        destination * 64, (destination + 1) * 64
                    ),
                ),
            )
        )
    expected = {
        name: [
            [buffer[src * span : (src + 1) * span].clone() for buffer in pool.kv_buffer]
            for src in sources
        ]
        for name, pool in linker.pools.items()
        for span in [1 if name == PoolName.INDEXER else 64]
    }
    configure_layout(linker, page_wise=mode == "page", parallel=mode == "parallel")
    try:
        counter = linker.layer_done_counter.update_producer()
        assert linker.load_layer_wise(counter, transfers)
        assert all(
            f.done() and f.exception() is None
            for f in linker.layer_done_counter.futures[counter]
        )
        store = linker.storage.store
        assert store.layout_calls and not store.get_calls
        if mode == "page":
            assert len(store.layout_calls) == 1
        for name, pool in linker.pools.items():
            span = 1 if name == PoolName.INDEXER else 64
            for destination, gold in zip(destinations, expected[name]):
                for buffer, value in zip(pool.kv_buffer, gold):
                    assert torch.equal(
                        buffer[destination * span : (destination + 1) * span], value
                    )
        assert not store.sessions
    finally:
        if linker.load_io_executor is not None:
            linker.load_io_executor.shutdown()


@pytest.mark.parametrize("size", [128, 256])
@pytest.mark.parametrize("page_wise", [False, True])
@pytest.mark.parametrize("batching", [False, True])
def test_grouped_layout_borrows_prefetch_sessions(
    layout_api, monkeypatch, size, page_wise, batching
):
    monkeypatch.setenv("SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING", str(int(batching)))
    linker = groups.make_linker(storage_page_size=size)
    configure_layout(linker, page_wise=page_wise)
    width = size // 64
    lookup = groups.transfer(
        list("abcd"[:width]), list(range(width)), pages_per_object=width
    )
    assert linker._offload_grouped(groups.expanded(linker, lookup))
    groups.enable_prefetch(linker)
    store = linker.storage.store
    with groups.prefetch_worker(linker):
        for rid in ["keep", "cancel"]:
            assert linker.submit_host_prefetch(
                rid, [replace(lookup, device_indices=None)]
            )
        linker.host_prefetch_queue.join()
        linker.cancel_host_prefetch("cancel")
        assert store.sessions and not store.session_end_calls
        assert linker.claim_ready_host_prefetch("keep")
        read = groups.expanded(
            linker,
            groups.transfer(
                lookup.keys[-1:], [10], start=width - 1, pages_per_object=width
            ),
        )
        counter = linker.layer_done_counter.update_producer()
        assert linker.load_layer_wise(counter, [read], request_ids=["keep"])
    assert store.layout_calls and not store.get_calls
    assert bool(store.prefetch_batch_calls) == batching
    assert len(store.session_start_calls) == len(store.session_end_calls) == 1
    assert not store.sessions and not store.prefetched
    assert not linker.prepared_load_sessions and not linker.session_refcounts
    for name, pool in linker.pools.items():
        span = 1 if name == PoolName.INDEXER else 64
        for buffer in pool.kv_buffer:
            assert torch.equal(
                buffer[10 * span : 11 * span], buffer[(width - 1) * span : width * span]
            )


@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize("failure", ["short", "exception"])
def test_grouped_layout_failure_does_not_publish_readiness(
    layout_api, borrowed, failure
):
    linker = groups.make_linker()
    configure_layout(linker)
    transfers = groups.expanded(linker, groups.transfer(["a", "b"], [0, 1]))
    assert linker._offload_grouped(transfers)
    store = linker.storage.store
    if borrowed:
        groups.enable_prefetch(linker)
        assert linker._prepare_expanded_load("rid", transfers)
    if failure == "short":
        store.fail_get = True
    else:

        def raise_read(layouts):
            raise RuntimeError("injected layout failure")

        store.batch_get_into_layouts = raise_read
    counter = linker.layer_done_counter.update_producer()
    assert not linker.load_layer_wise(
        counter, [transfers], request_ids=["rid"] if borrowed else None
    )
    assert all(
        f.done() and f.exception() is not None
        for f in linker.layer_done_counter.futures[counter]
    )
    assert not store.sessions
    if borrowed:
        assert not linker.prepared_load_sessions and not linker.session_refcounts


@pytest.mark.parametrize("size", [128, 256])
def test_packed_dsa_layout_prefetch_round_trip(layout_api, monkeypatch, size):
    """Packed KV and indexer components share the same object source offsets."""
    monkeypatch.setenv("SGLANG_MOONCAKE_READ_LAYOUT", "1")
    groups.test_packed_dsa_grouped_prefetch_range_round_trip(monkeypatch, size)


@pytest.mark.parametrize("borrowed", [False, True])
def test_grouped_layout_cleanup_failure_preserves_readiness(layout_api, borrowed):
    linker = groups.make_linker()
    configure_layout(linker)
    transfers = groups.expanded(linker, groups.transfer(["a", "b"], [0, 1]))
    assert linker._offload_grouped(transfers)
    store = linker.storage.store
    if borrowed:
        groups.enable_prefetch(linker)
        assert linker._prepare_expanded_load("rid", transfers)
    original_end = store.batch_get_session_end
    counter = linker.layer_done_counter.update_producer()
    futures = linker.layer_done_counter.futures[counter]

    def fail_end(keys):
        assert all(f.done() and f.exception() is None for f in futures)
        original_end(keys)
        return -1

    store.batch_get_session_end = fail_end
    assert not linker.load_layer_wise(
        counter, [transfers], request_ids=["rid"] if borrowed else None
    )
    assert all(f.exception() is None for f in futures)
    assert not store.sessions


@pytest.mark.parametrize("memory_only", [True, False])
def test_grouped_page_layout_uses_active_session_source(layout_api, memory_only):
    linker = groups.make_linker()
    configure_layout(linker, page_wise=True)
    transfers = groups.expanded(linker, groups.transfer(["a", "b"], [0, 1]))
    assert linker._offload_grouped(transfers)
    store = linker.storage.store

    def all_memory(keys):
        assert set(keys) == store.sessions
        return memory_only

    store.all_get_sessions_memory = all_memory
    counter = linker.layer_done_counter.update_producer()
    assert linker.load_layer_wise(counter, [transfers])
    assert len(store.layout_calls) == (linker.num_layers if memory_only else 1)
    assert not store.sessions


def test_parallel_layout_failure_waits_for_inflight_writes(layout_api):
    """A failed sibling cannot release sessions while another worker writes."""
    linker = groups.make_linker()
    configure_layout(linker, parallel=True)
    transfers = groups.expanded(linker, groups.transfer(["a", "b"], [0, 1]))
    assert linker._offload_grouped(transfers)
    store = linker.storage.store
    original_read = store.batch_get_into_layouts
    reading = threading.Event()
    failed = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def read(layouts):
        if layouts[0].components[0].source_offset == 0:
            reading.set()
            assert release.wait(10)
            return original_read(layouts)
        assert reading.wait(10)
        failed.set()
        raise RuntimeError("injected sibling failure")

    store.batch_get_into_layouts = read
    counter = linker.layer_done_counter.update_producer()
    result = []

    def load():
        result.append(linker.load_layer_wise(counter, [transfers]))
        finished.set()

    worker = threading.Thread(target=load)
    worker.start()
    try:
        assert failed.wait(10)
        assert not finished.is_set() and store.sessions
        assert not store.session_end_calls
        assert not any(f.done() for f in linker.layer_done_counter.futures[counter])
    finally:
        release.set()
        worker.join(10)
        linker.load_io_executor.shutdown()
    assert not worker.is_alive() and result == [False]
    assert not store.sessions


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
