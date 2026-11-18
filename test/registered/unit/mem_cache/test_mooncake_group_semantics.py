import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class ReplicateConfigWithGroupIds:
    def __init__(self):
        self.group_ids = None


class ReplicateConfigWithoutGroupIds:
    __slots__ = ()


class ReplicateConfigWithClassGroupIdsAndRequiredInit:
    group_ids = None

    def __init__(self, required):
        self.group_ids = required


def _fake_mooncake_modules(fake_store_cls, replicate_config_cls):
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = fake_store_cls
    mooncake_store.ReplicateConfig = replicate_config_cls
    return {
        "mooncake": mooncake,
        "mooncake.store": mooncake_store,
    }


def _fake_pool_host_mla_module():
    pool_host_mla = types.ModuleType("sglang.srt.mem_cache.pool_host.mla")

    class MLATokenToKVPoolHost:
        pass

    pool_host_mla.MLATokenToKVPoolHost = MLATokenToKVPoolHost
    return pool_host_mla


def _fake_pool_host_module():
    pool_host = types.ModuleType("sglang.srt.mem_cache.pool_host")

    class HostKVCache:
        pass

    class HostTensorAllocator:
        pass

    pool_host.HostKVCache = HostKVCache
    pool_host.HostTensorAllocator = HostTensorAllocator
    return pool_host


def _fake_host_pool_modules():
    return {
        "sglang.srt.mem_cache.pool_host": _fake_pool_host_module(),
        "sglang.srt.mem_cache.pool_host.mla": _fake_pool_host_mla_module(),
    }


def _fake_store_class():
    class FakeMooncakeDistributedStore:
        instances = []

        def __init__(self):
            self.batch_put_calls = []
            self.batch_exist_calls = []
            self.existing_keys = set()
            self.objects = {}
            type(self).instances.append(self)

        def setup(self, *args, **kwargs):
            return 0

        def register_buffer(self, *args, **kwargs):
            return 0

        def put(self, key, value, *args):
            self.objects[key] = value
            return 0

        def is_exist(self, key):
            return 1 if key in self.objects or key in self.existing_keys else 0

        def get(self, key):
            return self.objects.get(key)

        def batch_is_exist(self, keys):
            self.batch_exist_calls.append(list(keys))
            return [1 if key in self.existing_keys else 0 for key in keys]

        def batch_put_from(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(keys)
            return [0] * len(keys)

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from_multi_buffers",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(keys)
            return [0] * len(keys)

    return FakeMooncakeDistributedStore


class FakeHostKVCache:
    def __init__(self, objects_per_page):
        self.objects_per_page = objects_per_page
        self.kv_buffer = torch.empty((1024,), dtype=torch.uint8)
        self.layout = "page_first"
        self.page_size = 1

    def get_ksize_per_token(self):
        return 1

    def get_page_buffer_meta(self, indices):
        page_count = len(indices) // self.page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(self.objects_per_page):
                ptrs.append(1000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes

    def get_split_heads_page_buffer_meta(self, indices, split_factor):
        page_count = len(indices) // self.page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(2 * split_factor):
                ptrs.append(2000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes


class FakeIndexerPool:
    page_size = 1

    def __init__(self):
        self.buffer = torch.empty((128,), dtype=torch.uint8)

    def get_hybrid_pool_buffer(self):
        return [self.buffer]

    def get_page_buffer_meta(self, indices):
        return [3000 + i for i in indices.tolist()], [8] * len(indices)


class FakeMultiBufferPool:
    page_size = 1

    def __init__(self):
        self.buffers = [
            torch.empty((128,), dtype=torch.uint8),
            torch.empty((128,), dtype=torch.uint8),
        ]

    def get_hybrid_pool_buffer(self):
        return self.buffers

    def get_page_buffer_meta(self, indices):
        ptrs = []
        sizes = []
        for i in indices.tolist():
            ptrs.extend([4000 + i * 10, 4001 + i * 10])
            sizes.extend([8, 16])
        return ptrs, sizes


def _make_config(
    *,
    enable_group_semantics=True,
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
):
    extra_config = {
        "master_server_address": "127.0.0.1:50051",
        "check_server": False,
        "global_segment_size": 1024 * 1024,
        "enable_group_semantics": enable_group_semantics,
    }
    if extra_backend_tag is not None:
        extra_config["extra_backend_tag"] = extra_backend_tag

    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=is_mla_model,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
        tp_lcm_size=tp_lcm_size,
        should_split_heads=should_split_heads,
        extra_config=extra_config,
    )


def _make_store(
    *,
    enable_group_semantics=True,
    replicate_config_cls=ReplicateConfigWithGroupIds,
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
):
    fake_store_cls = _fake_store_class()
    cfg = _make_config(
        enable_group_semantics=enable_group_semantics,
        extra_backend_tag=extra_backend_tag,
        model_name=model_name,
        is_mla_model=is_mla_model,
        should_split_heads=should_split_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_lcm_size=tp_lcm_size,
    )

    with patch.dict(
        "sys.modules",
        {
            **_fake_mooncake_modules(fake_store_cls, replicate_config_cls),
            **_fake_host_pool_modules(),
        },
    ):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        store = MooncakeStore(cfg)

    return store, fake_store_cls.instances[-1]


class TestMooncakeGroupSemantics(CustomTestCase):
    def test_group_id_detection_uses_class_attribute_without_instantiating(self):
        fake_store_cls = _fake_store_class()
        with patch.dict(
            "sys.modules",
            {
                **_fake_mooncake_modules(
                    fake_store_cls,
                    ReplicateConfigWithClassGroupIdsAndRequiredInit,
                ),
                **_fake_host_pool_modules(),
            },
        ):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeBaseStore,
            )

            replicate_config_cls, supports_group_ids = (
                MooncakeBaseStore()._import_mooncake_group_semantics()
            )

        self.assertIs(
            replicate_config_cls, ReplicateConfigWithClassGroupIdsAndRequiredInit
        )
        self.assertTrue(supports_group_ids)

    def test_flag_off_uses_three_arg_batch_put(self):
        store, fake_store = _make_store(enable_group_semantics=False)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        self.assertEqual(
            fake_store.batch_put_calls[0]["keys"], ["page0_0_k", "page0_0_v"]
        )
        self.assertEqual(fake_store.batch_put_calls[0]["args"], ())

    def test_mha_group_ids_use_tagged_logical_page_key(self):
        store, fake_store = _make_store(extra_backend_tag="tag")
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(result, [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            [
                "tag_page0_0_k",
                "tag_page0_0_v",
                "tag_page1_0_k",
                "tag_page1_0_v",
            ],
        )
        self.assertEqual(len(call["args"]), 1)
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page1",
                "sglang-hicache:tag_page1",
            ],
        )

    def test_old_mooncake_falls_back_to_three_arg_batch_put(self):
        store, fake_store = _make_store(
            enable_group_semantics=True,
            replicate_config_cls=ReplicateConfigWithoutGroupIds,
        )
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        self.assertEqual(fake_store.batch_put_calls[0]["args"], ())

    def test_mla_group_ids(self):
        store, fake_store = _make_store(is_mla_model=True)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=1))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["page0__k"])
        self.assertEqual(call["args"][0].group_ids, ["sglang-hicache:page0"])

    def test_split_heads_group_ids(self):
        store, fake_store = _make_store(
            should_split_heads=True,
            tp_rank=1,
            tp_size=2,
            tp_lcm_size=4,
        )
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=4))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            ["page0_2_k", "page0_2_v", "page0_3_k", "page0_3_v"],
        )
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:page0"] * 4,
        )

    def test_existing_filter_keeps_group_ids_aligned_with_missing_keys(self):
        store, fake_store = _make_store()
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        fake_store.existing_keys.update({"page0_0_k", "page1_0_v"})

        result = store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(result, [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["page0_0_v", "page1_0_k"])
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:page0", "sglang-hicache:page1"],
        )

    def test_v2_indexer_group_ids_use_logical_page_key(self):
        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        indexer_pool = FakeIndexerPool()
        store.register_mem_host_pool_v2(indexer_pool, PoolName.INDEXER)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=["page0", "page1"],
                    host_indices=torch.tensor([0, 1]),
                )
            ]
        )

        self.assertEqual(result[PoolName.INDEXER], [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["tag_page0__indexer", "tag_page1__indexer"])
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:tag_page0", "sglang-hicache:tag_page1"],
        )

    def test_v2_multi_buffer_put_passes_group_ids(self):
        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        multi_buffer_pool = FakeMultiBufferPool()
        store.register_mem_host_pool_v2(multi_buffer_pool, PoolName.DEEPSEEK_V4_C4)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0", "page1"],
                    host_indices=torch.tensor([0, 1]),
                )
            ]
        )

        self.assertEqual(result[PoolName.DEEPSEEK_V4_C4], [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["method"], "batch_put_from_multi_buffers")
        self.assertEqual(
            call["keys"],
            ["tag_page0__deepseek_v4_c4", "tag_page1__deepseek_v4_c4"],
        )
        self.assertEqual(call["ptrs"], [[4000, 4001], [4010, 4011]])
        self.assertEqual(call["sizes"], [[8, 16], [8, 16]])
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:tag_page0", "sglang-hicache:tag_page1"],
        )

    def test_v2_aggregates_all_pool_writes_into_one_put(self):
        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        indexer = FakeIndexerPool()
        store.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)
        fake_store.existing_keys.add("tag_page0__indexer")
        transfers = [
            PoolTransfer(name=name, keys=["page0", "page1"], host_indices=torch.arange(2))
            for name in (PoolName.INDEXER, PoolName.DEEPSEEK_V4_C4)
        ]

        with patch.object(
            indexer, "get_page_buffer_meta", wraps=indexer.get_page_buffer_meta
        ) as get_meta:
            result = store.batch_set_v2(transfers)
            self.assertEqual(get_meta.call_args.args[0].tolist(), [1])
            self.assertEqual(store.batch_set_v2(transfers), result)
            get_meta.assert_called_once()

        self.assertEqual(result, {transfer.name: [True, True] for transfer in transfers})
        self.assertEqual(len(fake_store.batch_exist_calls), 2)
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["method"], "batch_put_from_multi_buffers")
        self.assertEqual(
            call["keys"],
            [
                "tag_page1__indexer",
                "tag_page0__deepseek_v4_c4",
                "tag_page1__deepseek_v4_c4",
            ],
        )
        self.assertEqual(call["ptrs"], [[3001], [4000, 4001], [4010, 4011]])
        self.assertEqual(call["sizes"], [[8], [8, 16], [8, 16]])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page1",
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page1",
            ],
        )

    def test_v2_partly_stored_multi_object_page_puts_only_missing_objects(self):
        class RecordingDraftPool(FakeHostKVCache):
            def get_page_buffer_meta(self, indices):
                ptrs = [
                    5000 + (index // self.page_size) * 10 + part
                    for index in indices.tolist()[:: self.page_size]
                    for part in (0, 1)
                ]
                return ptrs, [8] * len(ptrs)

        store, fake_store = _make_store(extra_backend_tag="tag")
        draft_pool = RecordingDraftPool(objects_per_page=2)
        draft_pool.page_size = 2
        store.register_mem_host_pool_v2(draft_pool, PoolName.DRAFT)
        fake_store.existing_keys.update(
            {"tag_page0_0_draft_k", "tag_page1_0_draft_k", "tag_page1_0_draft_v"}
        )

        results = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DRAFT,
                    keys=["page0", "page1", "page2"],
                    host_indices=torch.arange(10, 16),
                )
            ]
        )

        self.assertEqual(results[PoolName.DRAFT], [True, True, True])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            ["tag_page0_0_draft_v", "tag_page2_0_draft_k", "tag_page2_0_draft_v"],
        )
        self.assertEqual(call["ptrs"], [5051, 5070, 5071])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
                "sglang-hicache:tag_page2",
            ],
        )

    def test_v2_batches_reads_and_splits_results_by_pool(self):
        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)
        keys = ["page0", "page1"]
        host_indices = torch.tensor([5, 6])
        pool_names = (PoolName.INDEXER, PoolName.DEEPSEEK_V4_C4)
        transfers = [
            PoolTransfer(name=name, keys=keys, host_indices=host_indices)
            for name in pool_names
        ]

        with patch.object(
            fake_store,
            "batch_get_into_multi_buffers",
            create=True,
            return_value=[8, -1, -1, 24],
        ) as get:
            self.assertEqual(
                store.batch_get_v2(transfers),
                {
                    PoolName.INDEXER: [True, False],
                    PoolName.DEEPSEEK_V4_C4: [False, True],
                },
            )

        get.assert_called_once_with(
            [f"tag_{page}__{name}" for name in pool_names for page in keys],
            [[3005], [3006], [4050, 4051], [4060, 4061]],
            [[8], [8], [8, 16], [8, 16]],
        )

    def test_v2_rejects_incomplete_read_buffer_metadata_before_get(self):
        store, fake_store = _make_store(is_mla_model=True)
        pool = FakeIndexerPool()
        store.register_mem_host_pool_v2(pool, PoolName.INDEXER)
        transfer = PoolTransfer(
            name=PoolName.INDEXER, keys=["page0", "page1"], host_indices=torch.arange(2)
        )
        with (
            patch.object(pool, "get_page_buffer_meta", return_value=([3000, 3001], [8])),
            patch.object(fake_store, "batch_get_into", create=True) as get,
            self.assertRaisesRegex(ValueError, "keys=2, ptrs=2, sizes=1"),
        ):
            store.batch_get_v2([transfer])
        get.assert_not_called()

    def test_v2_batches_pp_existence_checks_with_trailing_window(self):
        store, fake_store = _make_store(is_mla_model=True)
        store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
        store.pp_size = 2
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)
        keys = [f"page{i}_pp0_key" for i in range(5)]
        pool_keys = [
            f"page{i}_pp{pp}_key__{name}"
            for name in (PoolName.INDEXER, PoolName.DEEPSEEK_V4_C4)
            for i in range(5)
            for pp in range(2)
        ]
        fake_store.existing_keys.update(pool_keys)
        fake_store.existing_keys.difference_update(
            {"page4_pp1_key__indexer", "page1_pp1_key__deepseek_v4_c4"}
        )

        result = store.batch_exists_v2(
            keys,
            [
                PoolTransfer(name=PoolName.INDEXER),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    keys=keys[-2:],
                ),
            ],
            query_all_pp=True,
        )

        self.assertEqual(fake_store.batch_exist_calls, [pool_keys])
        self.assertEqual(result.kv_hit_pages, 4)
        self.assertEqual(result.restorable_prefix_pages, [1, 4])
        self.assertEqual(
            result.extra_pool_hit_pages,
            {PoolName.KV: 5, PoolName.INDEXER: 4, PoolName.DEEPSEEK_V4_C4: 5},
        )

    def test_v2_long_cold_prefix_stops_after_first_page(self):
        store, fake_store = _make_store(is_mla_model=True)
        store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
        store.register_mem_host_pool_v2(FakeIndexerPool(), PoolName.INDEXER)

        result = store.batch_exists_v2(
            [f"page{i}" for i in range(4097)],
            [PoolTransfer(name=PoolName.INDEXER)],
        )

        self.assertEqual(fake_store.batch_exist_calls, [["page0__indexer"]])
        self.assertEqual(result.kv_hit_pages, 0)
        self.assertEqual(result.restorable_prefix_pages, [])

    def test_model_names_isolate_the_same_logical_key(self):
        store_a, fake_store_a = _make_store(
            enable_group_semantics=False, model_name="org/model-a"
        )
        store_b, fake_store_b = _make_store(
            enable_group_semantics=False, model_name="org/model-b"
        )
        store_a.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        store_b.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        self.assertEqual(store_a.batch_set_v1(["page0"], torch.tensor([0])), [True])
        self.assertEqual(store_b.batch_set_v1(["page0"], torch.tensor([0])), [True])

        keys_a = fake_store_a.batch_put_calls[0]["keys"]
        keys_b = fake_store_b.batch_put_calls[0]["keys"]
        self.assertEqual(keys_a, ["org-model-a_page0_0_k", "org-model-a_page0_0_v"])
        self.assertEqual(keys_b, ["org-model-b_page0_0_k", "org-model-b_page0_0_v"])
        self.assertTrue(set(keys_a).isdisjoint(keys_b))


if __name__ == "__main__":
    unittest.main(verbosity=3)
