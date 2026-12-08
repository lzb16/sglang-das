import importlib.util
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class ExistOptions:
    def __init__(self, prefetch_to_memory=False, read_policy=0):
        self.prefetch_to_memory = prefetch_to_memory
        self.read_policy = read_policy


class ReplicateConfig:
    group_ids = None


class Native:
    instances = []
    fail_health = False

    def __init__(self):
        self.setups, self.registrations, self.closed = [], [], 0
        self.__class__.instances.append(self)

    def setup(self, local_hostname, metadata_server, global_segment_size,
              local_buffer_size, protocol, rdma_devices, master_server_addr,
              engine, metadata_cluster_id, tenant_id="default",
              enable_ssd_offload=False, ssd_offload_path=None, dfs_options=None):
        self.setups.append((local_hostname, metadata_server, global_segment_size,
                            local_buffer_size, protocol, rdma_devices,
                            master_server_addr, engine, metadata_cluster_id,
                            tenant_id, enable_ssd_offload, ssd_offload_path, dfs_options))
        return -42 if master_server_addr.startswith("failed") else 0

    def register_buffer(self, ptr, size):
        self.registrations.append((ptr, size))
        return 0

    def health_check(self):
        return -1 if self.fail_health else 0

    def get_dfs_enabled(self):
        return 1

    def set_service_endpoint(self, endpoint):
        self.endpoint = endpoint
        return 0

    def close(self):
        self.closed += 1

    def unused(self, *args):
        raise AssertionError("unexpected I/O")

    batch_is_exist = batch_get_session_start_with_policy = unused
    batch_get_into_multi_buffer_ranges = batch_get_session_end = unused
    batch_put_from_multi_buffers = batch_put_from_multi_buffers_with_policy = unused


class Controller:
    @staticmethod
    def parse_storage_backend_extra_config(value):
        return json.loads(value or "{}"), 256, 1, 0.25, False


def backend(name):
    return dict(backend_id=name, discovery_mode="etcd", etcd_endpoints=["http://etcd:2379"],
                mc_cluster_id="cluster-" + name, master_address=name + ":50051")


requires_sdk = unittest.skipUnless(
    importlib.util.find_spec("cakebox_sdk") is not None, "requires cakebox_sdk"
)


class CakeBoxClientInitTest(unittest.TestCase):
    def setUp(self):
        Native.instances.clear()
        Native.fail_health = False

    @requires_sdk
    def test_real_factory_two_backends_and_failed_setup(self):
        from cakebox_sdk.integrations.sglang import production_bridge as module
        from sglang.srt.mem_cache.storage.mooncake_store import dfs_health
        from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store as common
        import sglang.srt.utils as utils

        native_module = types.ModuleType("mooncake.store")
        native_module.MooncakeDistributedStore = Native
        native_module.ExistOptions = ExistOptions
        native_module.ReplicateConfig = ReplicateConfig
        mooncake = types.ModuleType("mooncake")
        mooncake.store = native_module
        controller = types.ModuleType("sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller")
        controller.HybridCacheController = Controller
        managers = []
        manager_type = dfs_health.MooncakeDfsHealthManager

        def health_manager(*args, **kwargs):
            # Exercise real policy transitions deterministically without a timer.
            native = args[0]
            native.probe_dfs_read = Mock(return_value=0)
            native.probe_dfs_write = Mock(return_value=0)
            native.set_dfs_access_policy = Mock(return_value=0)
            manager = manager_type(*args, **kwargs)
            manager.start = Mock()
            manager.close = Mock(wraps=manager.close)
            managers.append((manager, args, kwargs))
            return manager

        tensor = torch.zeros(16, dtype=torch.uint8)
        entry = NS(get_hybrid_pool_buffer=lambda: (tensor, tensor[1:]))
        group = NS(num_layers=1, entries=[entry], entry_map={"kv": entry}, is_mla_backend=False)
        encoder = NS(is_mla_backend=False, config_prefix="model", mla_suffix="", mha_suffix="0")
        layout = NS(group=group, encoder=encoder)
        args = NS(tp_size=2, model_path="model", served_model_name="model",
                  cakebox_config=json.dumps({"endpoint": "localhost:5555"}),
                  hicache_storage_backend_extra_config=json.dumps({
                      "global_segment_size": 0, "local_hostname": "client", "protocol": "tcp",
                      "metadata_server": "P2PHANDSHAKE", "device_name": "{\"0\":\"ib0\"}",
                      "tenant_id": "tenant", "check_server": False, "enable_ssd_offload": False,
                      "dfs_options": "ignored",
                      "cakebox_dfs_options_by_backend": "ignored",
                  }))
        params = NS(tp_cache_group=None, pp_size=1, attn_cp_size=1)
        modules = {"mooncake": mooncake, "mooncake.store": native_module,
                   controller.__name__: controller}
        with (patch.dict("sys.modules", modules),
              patch.dict(os.environ, {
                  "MOONCAKE_MASTER": "", "MOONCAKE_CLIENT": "",
                  "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": "/unused/cakebox-mooncake.json",
                  "MOONCAKE_DFS_FS_ADAPTER": "posix",
                  "SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD": "4",
                  "SGLANG_MOONCAKE_DFS_HEALTH_SUCCESS_THRESHOLD": "1",
                  "SGLANG_MOONCAKE_LOCAL_BUFFER_SIZE": "4096",
              }),
              patch.object(torch.distributed, "is_available", return_value=True),
              patch.object(torch.distributed, "is_initialized", return_value=True),
              patch.object(torch.distributed, "get_rank", return_value=0),
              patch.object(dfs_health, "MooncakeDfsHealthManager", side_effect=health_manager),
              patch.object(utils, "get_device_module", return_value=NS(), create=True),
              patch.object(module, "sglang_layout", return_value=layout),
              patch.object(module, "sglang_layer_counter", return_value=NS()),
              patch.object(module, "CakeBoxClient", return_value=Mock()),
              patch.object(module.SglangBridge, "start_warmup"),
              patch.object(common, "_get_service_endpoint", return_value="127.0.0.1:3000"),
              patch.object(common, "get_server_args", return_value=args),
              patch.object(common, "supports_feature", return_value=True),
              patch.object(common.MooncakeStoreConfig, "from_file", side_effect=AssertionError("SGLang JSON")),
              patch.object(common.MooncakeStoreConfig, "load_from_env", side_effect=AssertionError("SGLang ENV loader")),
              patch.object(common.MooncakeStore, "__init__", side_effect=AssertionError("SGLang constructor"))):
            with (
                patch.object(Native, "batch_put_from_multi_buffers", None),
                self.assertRaisesRegex(module.UnsupportedError, "batch_put_from_multi_buffers$"),
            ):
                module.create_sglang_bridge(args, params, components=[])
            self.assertEqual(Native.instances, [])
            bridge = module.create_sglang_bridge(args, params, components=[])
            with patch.dict(os.environ, {
                "SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD": "9",
                "SGLANG_MOONCAKE_LOCAL_BUFFER_SIZE": "8192",
            }):
                a, b = [bridge.transport_factory(backend(name)) for name in ("a", "b")]
            self.assertIsNot(a, b)
            self.assertEqual(a.write_supported_tiers, (3, 4))
            self.assertEqual(b.write_supported_tiers, (3, 4))
            self.assertIs(bridge.transport_factory(backend("a")), a)
            self.assertEqual(len(Native.instances), 2)
            for name, client in zip(("a", "b"), Native.instances):
                setup, = client.setups
                self.assertEqual((setup[0], setup[2], setup[5], setup[6], setup[7]),
                                 ("client", 0, "ib0", name + ":50051", None))
                self.assertEqual((setup[8], setup[9], setup[10]), ("cluster-" + name, "tenant", False))
                self.assertEqual(setup[3], 4096)
                self.assertIsNone(setup[12])
                self.assertEqual(client.endpoint, "127.0.0.1:3000")
                self.assertEqual(len(client.registrations), 1)
            self.assertEqual(len(managers), 2)
            self.assertEqual([kwargs["mount_root"] for _, _, kwargs in managers], [None, None])
            for manager, call_args, kwargs in managers:
                self.assertEqual(call_args[1].failure_threshold, 4)
                manager.start.assert_called_once()
                self.assertFalse(kwargs["defer_policy_application"])

            first, second = Native.instances
            first.set_dfs_access_policy.assert_called_once_with(False, False)
            second.set_dfs_access_policy.assert_called_once_with(False, False)
            first.set_dfs_access_policy.side_effect = [-1, 0]
            with self.assertRaisesRegex(RuntimeError, "set_dfs_access_policy"):
                managers[0][0].probe_once()
            second.probe_dfs_read.return_value = -1
            managers[1][0].probe_once()
            second.set_dfs_access_policy.assert_called_with(False, True)
            managers[0][0].probe_once()
            first.set_dfs_access_policy.assert_called_with(True, True)
            self.assertEqual(first.set_dfs_access_policy.call_count, 3)
            second.probe_dfs_read.return_value = 0
            managers[1][0].probe_once()
            second.set_dfs_access_policy.assert_called_with(True, True)

            with self.assertRaises(RuntimeError):
                bridge.transport_factory(backend("failed"))
            self.assertEqual(Native.instances[-1].closed, 1)
            bridge.close()
            self.assertEqual([client.closed for client in Native.instances], [1, 1, 1])
            for manager, _, _ in managers:
                manager.close.assert_called_once()

    def test_only_ordinary_store_uses_legacy_mount_root(self):
        from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store as common
        from sglang.srt.mem_cache.storage.mooncake_store import dfs_health, dfs_mount_health
        from sglang.srt.mem_cache.storage.cakebox_store.cakebox_store import CakeBoxMooncakeStore

        options = {
            "_mooncake_dfs_mount_check": {
                "disabled": False,
                "endpoint": "127.0.0.1:19230",
            }
        }
        with (
            patch.dict(os.environ, {"MOONCAKE_DFS_ROOT_DIR": "/legacy/dfs"}),
            patch.object(common, "get_server_args", return_value=NS()),
            patch.object(common, "supports_feature", return_value=True),
            patch.object(dfs_mount_health, "mount_check_enabled", return_value=True),
            patch.object(dfs_health, "MooncakeDfsHealthManager") as manager,
        ):
            cakebox = object.__new__(CakeBoxMooncakeStore)
            cakebox.store = Native()
            settings = dfs_health.read_dfs_health_settings(options, NS())
            cakebox._init_dfs_health_manager(settings, coordinate_health_policy=False)
            self.assertIsNone(manager.call_args.kwargs["mount_root"])

            ordinary = object.__new__(common.MooncakeStore)
            ordinary.store = Native()
            settings = dfs_health.read_dfs_health_settings(
                options, NS(), legacy_mount_root=True
            )
            ordinary._init_dfs_health_manager(settings, coordinate_health_policy=False)
            self.assertEqual(manager.call_args.kwargs["mount_root"], "/legacy/dfs")

    def test_check_server_uses_selected_ipv6_master(self):
        from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store as common

        store = object.__new__(common.MooncakeStore)
        store.config = NS(master_server_address="old:123", master_metrics_port=9003)
        with patch.object(common.requests, "get", return_value=NS(text="ok")) as get:
            store.check_server("[2001:db8::1]:50051")
        get.assert_called_once_with("http://[2001:db8::1]:9003/get_all_segments", timeout=3)

    @requires_sdk
    def test_cakebox_config_uses_only_instance_settings_and_local_env(self):
        from cakebox_sdk.integrations.sglang.production_bridge import _local_mooncake_config

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mooncake.json"
            path.write_text(json.dumps({
                "tenant_id": "file-tenant",
                "enable_ssd_offload": False,
                "master_server_address": "file-master:50051",
                "dfs_options": {"storage_backend_type": "distributed"},
            }))
            env = {
                "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH": str(path),
                "MOONCAKE_MASTER": "env-master:50051",
                "MOONCAKE_CLIENT": "env-client:50052",
                "LOCAL_HOSTNAME": "legacy-host",
                "MOONCAKE_DEVICE": "shca_0,shca_1",
                "MOONCAKE_TENANT_ID": "env-tenant",
                "MOONCAKE_ENABLE_SSD_OFFLOAD": "true",
                "MOONCAKE_GLOBAL_SEGMENT_SIZE": "invalid",
            }
            with patch.dict(os.environ, env, clear=True):
                config = _local_mooncake_config({
                    "master_server_address": "extra-master:50051",
                    "global_segment_size": 0,
                })
                self.assertEqual(config.local_hostname, "legacy-host")
                self.assertEqual(config.device_name, "shca_0,shca_1")
                self.assertEqual(config.tenant_id, "env-tenant")
                self.assertTrue(config.enable_ssd_offload)
                self.assertEqual(config.global_segment_size, 0)
                self.assertFalse(config.master_server_address)
                self.assertFalse(config.client_server_address)

                config = _local_mooncake_config({
                    "enable_ssd_offload": False,
                    "tenant_id": "",
                    "global_segment_size": 0,
                    "dfs_options": {"storage_backend_type": "bucket"},
                })
                self.assertFalse(config.enable_ssd_offload)
                self.assertEqual(config.tenant_id, "default")


if __name__ == "__main__":
    unittest.main()
