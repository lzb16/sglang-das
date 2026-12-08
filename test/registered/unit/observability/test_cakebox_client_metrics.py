"""CPU-only SDK adapter and multiprocess HTTP tests; no model or device needed."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

if os.environ.get("CAKEBOX_METRICS_STANDALONE") == "1":

    def register_cpu_ci(**kwargs):
        pass

else:
    from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
ADAPTER = ROOT / "python/sglang/srt/observability/cakebox_client_metrics.py"
COMMON = ROOT / "python/sglang/srt/utils/common.py"
MOON = ROOT / "python/sglang/srt/observability/mooncake_client_metrics.py"


def save_artifact(name, value):
    root = os.environ.get("CAKEBOX_METRICS_TEST_OUTPUT")
    if root:
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")


def load_adapter():
    spec = importlib.util.spec_from_file_location(
        "cakebox_client_metrics_test_module", ADAPTER
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def host_functions():
    # Importing common.py requires the full GPU runtime. Compile the actual two
    # production function definitions with their explicit imports instead.
    import logging
    import re

    from starlette.routing import Mount

    tree = ast.parse(COMMON.read_text())
    funcs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("set_prometheus_multiproc_dir", "add_prometheus_middleware")
    ]
    namespace = dict(
        os=os, tempfile=tempfile, logger=logging.getLogger(__name__), re=re, Mount=Mount
    )
    exec(
        compile(ast.Module(body=funcs, type_ignores=[]), str(COMMON), "exec"), namespace
    )
    return namespace


def probe_worker():
    if "--init-prometheus-dir" in sys.argv:
        # Match the existing encoder DP worker's directory initialization.
        host_functions()["set_prometheus_multiproc_dir"]()
    adapter = load_adapter().get_cakebox_client_metrics()
    if importlib.util.find_spec("cakebox_sdk") is None:
        sys.modules["cakebox_sdk"] = fixture_sdk("http-worker")
    adapter.record_runtime(model="model-a", role="prefill")
    for _ in range(3):
        adapter.observe_rpc(
            model="model-a",
            method="GetModelConfig",
            result="success",
            duration_seconds=0.02,
        )
    adapter.observe_operation(
        model="model-a", operation="load", result="partial", duration_seconds=0.5
    )
    for backend, operation, tier, size in (
        ("backend-a", "read", "L4", 11),
        ("backend-b", "write", "L3", 13),
    ):
        adapter.observe_data_io(
            model="model-a",
            backend=backend,
            operation=operation,
            tier=tier,
            result="success",
            duration_seconds=0.03,
            bytes_by_tier={tier: size},
        )
    # Fixture representing a normal SGLang-style multiprocess metric family.
    from prometheus_client import CollectorRegistry, Counter

    Counter(
        "sglang:test_fixture_requests",
        "Synthetic worker test counter",
        registry=CollectorRegistry(),
    ).inc()
    instance = os.environ.get("CAKEBOX_METRICS_TEST_INSTANCE", "unknown")
    save_artifact(
        f"service-{instance}/worker-{os.getpid()}.json",
        json.dumps(
            {
                "pid": os.getpid(),
                "multiprocess_directory": os.environ["PROMETHEUS_MULTIPROC_DIR"],
                "rpc_events": 3,
                "load_events": 1,
                "sglang_test_fixture_events": 1,
            },
            indent=2,
        )
        + "\n",
    )


def probe_unit():
    import concurrent.futures

    from prometheus_client import CollectorRegistry, generate_latest, multiprocess

    module = load_adapter()
    adapter = module.get_cakebox_client_metrics()
    assert adapter is module.get_cakebox_client_metrics()

    def record(_):
        adapter.observe_rpc(
            model="model", method="unknown", result="unknown", duration_seconds=0.01
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(1000)))
    adapter.observe_rpc(
        model="model", method="GetModelWarmupConfig", result="success", duration_seconds=0.25
    )
    for i in range(127):
        adapter.record_fallback(model=f"m{i}", reason="invalid")
    for model in ("overflow", "", "bad\x80name", "\ud800", "a" * 1025):
        adapter.record_fallback(model=model, reason="other")
    adapter.record_fallback(model="model", reason="unsupported")
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    text = generate_latest(registry).decode()
    save_artifact("probe-unit.prom", text)
    assert (
        'cakebox_sdk_rpc_requests_total{method="GetModelWarmupConfig",model="model",result="success"} 1.0'
        in text
    )
    assert (
        'cakebox_sdk_rpc_duration_seconds_sum{method="GetModelWarmupConfig",model="model"} 0.25'
        in text
    )
    assert (
        'cakebox_sdk_rpc_requests_total{method="other",model="model",result="protocol_error"} 1000.0'
        in text
    )
    assert (
        'cakebox_sdk_rpc_duration_seconds_count{method="other",model="model"} 1000.0'
        in text
    )
    assert "cakebox_sdk_metrics_dropped_total 5.0" in text
    assert 'cakebox_sdk_fallbacks_total{model="model",reason="unsupported"} 1.0' in text


def probe_sdk():
    import types
    from unittest.mock import patch

    from prometheus_client import CollectorRegistry, generate_latest, multiprocess

    module = load_adapter()
    adapter = module.get_cakebox_client_metrics()
    # Actual SDK clients share one worker adapter, with distinct outcomes.
    from cakebox_sdk.client import KvmClient
    from cakebox_sdk.config import SdkConfig
    from cakebox_sdk.context import RequestContext
    from cakebox_sdk.errors import KvmCallError, ProtocolError

    class Transport:
        def __init__(self, code=0, malformed=False):
            self.code, self.malformed = code, malformed

        def invoke(self, method, request):
            return {
                "header": {
                    "request_id": request["header"]["request_id"],
                    "status": {"code": self.code},
                },
                "model": "sdk-model",
                "backend": {} if self.malformed else {"backend_id": "backend"},
            }

    config = SdkConfig("localhost:1234")
    context = RequestContext("sdk-model", {}, "test")
    clients = [
        KvmClient(config, transport=Transport(), metrics=adapter),
        KvmClient(config, transport=Transport(9), metrics=adapter),
        KvmClient(config, transport=Transport(malformed=True), metrics=adapter),
    ]
    clients[0].get_model_config(context)
    for client, error in zip(clients[1:], (KvmCallError, ProtocolError)):
        try:
            client.get_model_config(context)
            raise AssertionError("expected SDK error")
        except error:
            pass

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    text = generate_latest(registry).decode()
    save_artifact("probe-sdk.prom", text)
    for result in ("success", "server_error", "protocol_error"):
        assert (
            f'cakebox_sdk_rpc_requests_total{{method="GetModelConfig",model="sdk-model",result="{result}"}} 1.0'
            in text
        )

    # Load the whole module so annotations and runtime imports match production.

    direct = ROOT / "python/sglang/srt/mem_cache/storage/cakebox_store/cakebox_direct_linker.py"
    seen = []

    class Store:
        def __init__(self, args, params, components, metrics=None):
            seen.append(metrics)
            self.lookup_calls = []

        def lookup(self, rid, transfers, context=None):
            self.lookup_calls.append((rid, transfers, context))
            return "delegated"

    fake_modules = {}
    for name in ("sglang", "sglang.srt", "sglang.srt.observability"):
        package = types.ModuleType(name)
        package.__path__ = []
        fake_modules[name] = package
    fake_modules["sglang.srt.observability.cakebox_client_metrics"] = module
    base = types.ModuleType("sglang.srt.mem_cache.unified_cache_linker")
    base.UnifiedCacheLinker = object
    fake_modules[base.__name__] = base
    spec = importlib.util.spec_from_file_location("test_direct_linker", direct)
    direct_module = importlib.util.module_from_spec(spec)
    req = types.SimpleNamespace(rid="rid", business_params={"appid": "app-a"})
    expected = RequestContext("model", {"appid": "app-a"}, "rid")
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(direct_module)
        with patch.object(direct_module, "CakeBoxStore", Store):
            for enabled in (False, True):
                args = types.SimpleNamespace(
                    enable_metrics=enabled,
                    served_model_name="model",
                    disaggregation_mode="prefill",
                )
                linker = direct_module.CakeBoxDirectLinker(
                    args, types.SimpleNamespace(pp_size=1), components=set()
                )
                assert linker.lookup(req, ["transfer"]) == "delegated"
                assert linker.store.lookup_calls == [("rid", ["transfer"], expected)]
    assert seen == [None, adapter]
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    assert 'cakebox_sdk_runtime_start_time_seconds{' in generate_latest(registry).decode()
    assert 'model="model"' in generate_latest(registry).decode()
    assert 'role="prefill"' in generate_latest(registry).decode()


def serve():
    import types

    # Set host directory BEFORE either Prometheus or Mooncake modules import.
    namespace = host_functions()
    namespace["set_prometheus_multiproc_dir"]()
    directory = os.environ["PROMETHEUS_MULTIPROC_DIR"]
    subprocess.run([sys.executable, __file__, "--worker"], check=True)
    subprocess.run(
        [sys.executable, __file__, "--worker", "--init-prometheus-dir"], check=True
    )
    # Install only the package modules needed by production middleware; the
    # collector itself is the real source file, not a substitute implementation.
    for name in ("sglang", "sglang.srt", "sglang.srt.observability"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    name = "sglang.srt.observability.mooncake_client_metrics"
    spec = importlib.util.spec_from_file_location(name, MOON)
    moon = importlib.util.module_from_spec(spec)
    sys.modules[name] = moon
    spec.loader.exec_module(moon)
    moon.receive_snapshot(
        {
            "client_id": "a" * 32,
            "sequence": 1,
            "labels": {
                "mooncake_client": "a" * 32,
                "mooncake_host": "test",
                "mooncake_pid": "1",
                "mooncake_rank": "0",
            },
            "metrics": "# TYPE mooncake_test counter\nmooncake_test_total 7\n",
        }
    )
    import uvicorn
    from starlette.applications import Starlette

    app = Starlette()
    namespace["add_prometheus_middleware"](app)
    print(json.dumps({"directory": directory}), flush=True)
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="error")


def probe_bad_initialization(mode):
    os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
    if mode == "early":
        importlib.import_module("prometheus_client")
        directory = tempfile.TemporaryDirectory()
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = directory.name
    module = load_adapter()
    try:
        module.get_cakebox_client_metrics()
        raise AssertionError("invalid Prometheus initialization unexpectedly succeeded")
    except RuntimeError as error:
        expected = (
            "before multiprocess setup" if mode == "early" else "multiprocess directory"
        )
        assert expected in str(error), str(error)


def probe_fork():
    module = load_adapter()
    parent = module.get_cakebox_client_metrics()
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(read_fd)
            child = module.get_cakebox_client_metrics()
            os.write(write_fd, b"ok" if child is not parent else b"inherited")
        finally:
            os._exit(0)
    os.close(write_fd)
    result = os.read(read_fd, 100)
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    assert status == 0 and result == b"ok", (status, result)


def probe_data_io():
    import concurrent.futures

    from prometheus_client import CollectorRegistry, generate_latest, multiprocess

    module = load_adapter()
    module._MAX_DATA_IO_MODEL_BACKENDS = 3
    adapter = module.get_cakebox_client_metrics()

    def record(i):
        if i % 2:
            adapter.observe_data_io(
                model="shared-model",
                backend="backend-a",
                operation="read",
                tier="mixed",
                result="success",
                duration_seconds=0.02,
                bytes_by_tier={"L3": 7, "L4": 11},
            )
        else:
            adapter.observe_data_io(
                model="shared-model",
                backend="backend-b",
                operation="write",
                tier="L3",
                result="success",
                duration_seconds=0.03,
                bytes_by_tier={"L3": 13},
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(200)))
    # Legacy SDK calls retain their bytes, under an explicit unknown backend.
    adapter.observe_data_io(
        model="shared-model",
        operation="read",
        tier="L4",
        result="success",
        duration_seconds=0.01,
        bytes_by_tier={"L4": 17},
    )
    for backend in ("overflow", "", "bad\x80name", "\ud800", "a" * 1025, 42):
        adapter.observe_data_io(
            model="shared-model",
            backend=backend,
            operation="read",
            tier="L3",
            result="success",
            duration_seconds=0.01,
            bytes_by_tier={"L3": 999},
        )
    # Existing pairs continue accumulating after the admission limit is reached.
    record(1)
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    text = generate_latest(registry).decode()
    save_artifact("probe-backend-io.prom", text)
    expected = (
        ('backend="backend-a",model="shared-model",operation="read",tier="L3"', 707),
        ('backend="backend-a",model="shared-model",operation="read",tier="L4"', 1111),
        ('backend="backend-b",model="shared-model",operation="write",tier="L3"', 1300),
        ('backend="unknown",model="shared-model",operation="read",tier="L4"', 17),
    )
    for labels, value in expected:
        assert f"cakebox_sdk_data_io_bytes_total{{{labels}}} {value}.0" in text, text
    assert (
        'cakebox_sdk_data_io_duration_seconds_count{backend="backend-a",'
        'model="shared-model",operation="read",result="success",tier="mixed"} 101.0'
        in text
    ), text
    assert "cakebox_sdk_metrics_dropped_total 6.0" in text, text
    assert 'backend="overflow"' not in text


def fixture_sdk(build_id):
    # Exporter tests only need the SDK build identity.
    from types import ModuleType

    info = {
        "version": "0.0.1.dev0",
        "build_id": build_id,
        "build_time": "2026-11-27T01:00:00Z",
    }
    sdk = ModuleType("cakebox_sdk")
    sdk.get_build_info = lambda: info
    return sdk


def probe_runtime_worker(build_id):
    from unittest.mock import patch

    adapter = load_adapter().get_cakebox_client_metrics()
    with patch.dict(sys.modules, {"cakebox_sdk": fixture_sdk(build_id)}):
        adapter.record_runtime(model="runtime-model", role="prefill")
        adapter.record_runtime(model="runtime-model", role="prefill")


def probe_runtime():
    from prometheus_client import CollectorRegistry, generate_latest, multiprocess
    from prometheus_client.parser import text_string_to_metric_families

    for build_id in ("build-a", "build-b"):
        subprocess.run(
            [sys.executable, __file__, "--runtime-worker", build_id], check=True
        )
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    text = generate_latest(registry).decode()
    save_artifact("probe-runtime.prom", text)
    samples = [
        s for family in text_string_to_metric_families(text) for s in family.samples
    ]
    starts = [s for s in samples if s.name == "cakebox_sdk_runtime_start_time_seconds"]
    beats = [s for s in samples if s.name == "cakebox_sdk_runtime_heartbeat_seconds"]
    assert len(starts) == len(beats) == 2, text
    assert len({s.labels["pid"] for s in starts}) == 2
    assert {s.labels["build_id"] for s in starts} == {"build-a", "build-b"}
    assert all(s.labels["model"] == "runtime-model" for s in starts)
    assert all(s.labels["role"] == "prefill" for s in starts)
    assert all(0 <= time.time() - s.value < 10 for s in starts)
    for sample in starts:
        heartbeat = next(s for s in beats if s.labels == sample.labels)
        assert heartbeat.value >= sample.value
        assert sample.labels["started_at"]


class CakeBoxMetricsTest(unittest.TestCase):
    def test_runtime_workers_mixed_builds(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=directory)
            subprocess.run([sys.executable, __file__, "--runtime"], env=env, check=True)

    def test_data_io_backends_threads_and_legacy_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=directory)
            subprocess.run([sys.executable, __file__, "--data-io"], env=env, check=True)

    def test_adapter_threads_and_cardinality(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=directory)
            subprocess.run([sys.executable, __file__, "--unit"], env=env, check=True)

    @unittest.skipUnless(
        importlib.util.find_spec("cakebox_sdk") is not None, "requires cakebox_sdk"
    )
    def test_sdk_clients_and_direct_linker(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=directory)
            subprocess.run([sys.executable, __file__, "--sdk"], env=env, check=True)

    def test_missing_directory_and_early_prometheus_import(self):
        for mode in ("missing", "early"):
            subprocess.run([sys.executable, __file__, "--bad-init", mode], check=True)

    @unittest.skipUnless(hasattr(os, "fork"), "fork is unavailable")
    def test_fork_does_not_reuse_parent_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=directory)
            subprocess.run([sys.executable, __file__, "--fork"], env=env, check=True)

    def test_two_workers_http_and_service_restart(self):
        import socket

        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ)
            env.pop("PROMETHEUS_MULTIPROC_DIR", None)
            for instance, configured_directory in enumerate((None, root)):
                service_env = dict(env, CAKEBOX_METRICS_TEST_INSTANCE=str(instance))
                if configured_directory is not None:
                    service_env["PROMETHEUS_MULTIPROC_DIR"] = configured_directory
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                proc = subprocess.Popen(
                    [sys.executable, __file__, "--serve", str(port)],
                    env=service_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    line = proc.stdout.readline()
                    if not line:
                        self.fail(proc.stderr.read())
                    directory = json.loads(line)["directory"]
                    save_artifact(
                        f"service-{instance}/service.json",
                        json.dumps(
                            {
                                "service_pid": proc.pid,
                                "multiprocess_directory": directory,
                                "before_worker_count": 2,
                                "after_worker_count": 3,
                                "rpc_events_per_worker": 3,
                                "load_events_per_worker": 1,
                                "sglang_test_fixture_events_per_worker": 1,
                            },
                            indent=2,
                        )
                        + "\n",
                    )
                    self.assertTrue(Path(directory).is_dir())
                    if configured_directory is not None:
                        self.assertEqual(directory, configured_directory)
                    for attempt in range(100):
                        try:
                            with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}/metrics", timeout=1
                            ) as response:
                                metrics = response.read().decode()
                            break
                        except OSError:
                            time.sleep(0.05)
                    else:
                        self.fail("HTTP metrics did not start")
                    self.assertIn(
                        'cakebox_sdk_rpc_requests_total{method="GetModelConfig",model="model-a",result="success"} 6.0',
                        metrics,
                    )
                    self.assertIn(
                        'cakebox_sdk_rpc_duration_seconds_count{method="GetModelConfig",model="model-a"} 6.0',
                        metrics,
                    )
                    self.assertIn(
                        'cakebox_sdk_operations_total{model="model-a",operation="load",result="partial"} 2.0',
                        metrics,
                    )
                    for backend, operation, tier, value in (
                        ("backend-a", "read", "L4", 22),
                        ("backend-b", "write", "L3", 26),
                    ):
                        self.assertIn(
                            f'cakebox_sdk_data_io_bytes_total{{backend="{backend}",'
                            f'model="model-a",operation="{operation}",tier="{tier}"}} {value}.0',
                            metrics,
                        )
                    save_artifact(
                        f"service-{instance}/before-replacement.prom", metrics
                    )
                    self.assertIn("sglang:test_fixture_requests_total 2.0", metrics)
                    self.assertEqual(
                        metrics.count("\ncakebox_sdk_runtime_start_time_seconds{"), 2
                    )
                    self.assertIn("mooncake_test_total", metrics)
                    self.assertIn("sglang:mooncake_client_up", metrics)
                    # A replacement worker inherits the same directory: prior
                    # dead workers' counters remain in the host's cumulative sum.
                    worker_env = dict(service_env, PROMETHEUS_MULTIPROC_DIR=directory)
                    subprocess.run(
                        [sys.executable, __file__, "--worker"],
                        env=worker_env,
                        check=True,
                    )
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/metrics", timeout=1
                    ) as response:
                        restarted = response.read().decode()
                    save_artifact(
                        f"service-{instance}/after-replacement.prom", restarted
                    )
                    self.assertIn(
                        'cakebox_sdk_rpc_requests_total{method="GetModelConfig",model="model-a",result="success"} 9.0',
                        restarted,
                    )
                    for backend, operation, tier, value in (
                        ("backend-a", "read", "L4", 33),
                        ("backend-b", "write", "L3", 39),
                    ):
                        self.assertIn(
                            f'cakebox_sdk_data_io_bytes_total{{backend="{backend}",'
                            f'model="model-a",operation="{operation}",tier="{tier}"}} {value}.0',
                            restarted,
                        )
                    self.assertIn("sglang:test_fixture_requests_total 3.0", restarted)
                    self.assertEqual(
                        restarted.count("\ncakebox_sdk_runtime_start_time_seconds{"), 3
                    )
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
                    proc.stdout.close()
                    proc.stderr.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        probe_worker()
    elif len(sys.argv) > 1 and sys.argv[1] == "--runtime":
        probe_runtime()
    elif len(sys.argv) > 1 and sys.argv[1] == "--runtime-worker":
        probe_runtime_worker(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--data-io":
        probe_data_io()
    elif len(sys.argv) > 1 and sys.argv[1] == "--unit":
        probe_unit()
    elif len(sys.argv) > 1 and sys.argv[1] == "--sdk":
        probe_sdk()
    elif len(sys.argv) > 1 and sys.argv[1] == "--serve":
        serve()
    elif len(sys.argv) > 1 and sys.argv[1] == "--bad-init":
        probe_bad_initialization(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--fork":
        probe_fork()
    else:
        unittest.main()
