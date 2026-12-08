"""CakeBox SDK event adapter for SGLang's multiprocess Prometheus exporter.

Imported and instantiated only in the worker, after the host sets its directory.
"""

from datetime import datetime, timezone
import logging
import os
import threading
import time
import unicodedata

_METHODS = frozenset(
    (
        "GetModelConfig",
        "GetModelWarmupConfig",
        "GetModelHealth",
        "BatchGetReplicaList",
        "BatchGetReplicaListV2",
        "BatchGetReplicaListV3",
        "CakeResolveRead",
        "CakeResolveWrite",
        "AuthorizeWrite",
        "AuthorizeWriteV2",
        "BatchPutStart",
        "BatchPutEnd",
        "BatchPutRevoke",
    )
)
_RPC_RESULTS = frozenset(
    ("success", "transport_error", "protocol_error", "server_error")
)
_OPERATIONS = frozenset(("lookup", "load", "write"))
_OPERATION_RESULTS = frozenset(
    ("success", "accepted", "miss", "skip", "partial", "error", "unknown")
)
_MAX_DATA_IO_MODEL_BACKENDS = 1024
_DATA_IO_OPERATIONS = frozenset(("read", "write"))
_DATA_IO_TIERS = frozenset(("L3", "L4"))
_DATA_IO_BATCH_TIERS = _DATA_IO_TIERS | {"mixed", "unknown"}
_DATA_IO_RESULTS = frozenset(("success", "present", "partial", "error"))
_REASONS = frozenset(("server_unavailable", "unsupported", "storage_error", "other"))
_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class CakeBoxClientMetrics:
    def __init__(self):
        directory = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        if not directory or not os.path.isdir(directory):
            raise RuntimeError("CakeBox metrics require SGLang multiprocess directory")
        from prometheus_client import CollectorRegistry, Counter, Histogram, values

        if not values.ValueClass._multiprocess:
            raise RuntimeError(
                "prometheus_client was imported before multiprocess setup"
            )
        # A private registry prevents duplicate registration while the files are
        # collected by the existing MultiProcessCollector in the HTTP process.
        registry = CollectorRegistry()
        self._rpc = Counter(
            "cakebox_sdk_rpc_requests_total",
            "SDK RPC calls",
            ("model", "method", "result"),
            registry=registry,
        )
        self._rpc_duration = Histogram(
            "cakebox_sdk_rpc_duration_seconds",
            "SDK RPC duration",
            ("model", "method"),
            buckets=_BUCKETS,
            registry=registry,
        )
        self._operations = Counter(
            "cakebox_sdk_operations_total",
            "SDK completed operations",
            ("model", "operation", "result"),
            registry=registry,
        )
        self._operation_duration = Histogram(
            "cakebox_sdk_operation_duration_seconds",
            "SDK operation duration",
            ("model", "operation"),
            buckets=_BUCKETS,
            registry=registry,
        )
        self._data_io_bytes = Counter(
            "cakebox_sdk_data_io_bytes_total",
            "Completed read bytes or successful L3 write-call logical bytes",
            ("model", "backend", "operation", "tier"),
            registry=registry,
        )
        self._data_io_duration = Histogram(
            "cakebox_sdk_data_io_duration_seconds",
            "CakeBox native batch completion time by data tier and result",
            ("model", "backend", "operation", "tier", "result"),
            buckets=_BUCKETS,
            registry=registry,
        )
        self._fallbacks = Counter(
            "cakebox_sdk_fallbacks_total",
            "SDK fallback entries",
            ("model", "reason"),
            registry=registry,
        )
        self._dropped = Counter(
            "cakebox_sdk_metrics_dropped_total",
            "Dropped SDK metric events",
            registry=registry,
        )
        self._models = set()
        self._data_io_model_backends = set()
        self._lock = threading.Lock()
        self._runtime_recorded = False
        self._registry = registry

    def record_runtime(self, model, role):
        """Publish one import-time SDK identity per worker, with a live heartbeat."""
        try:
            with self._lock:
                if self._runtime_recorded:
                    return
                self._runtime_recorded = True
            import cakebox_sdk
            from prometheus_client import Gauge

            info = cakebox_sdk.get_build_info()
            if not self._accept(model):
                return
            role = role if role in ("prefill", "decode") else "unified"
            started = time.time()
            labels = (
                "model",
                "role",
                "version",
                "build_id",
                "build_time",
                "started_at",
            )
            values = (
                model,
                role,
                info["version"],
                info["build_id"],
                info["build_time"],
                datetime.fromtimestamp(started, timezone.utc).isoformat(),
            )
            start = Gauge(
                "cakebox_sdk_runtime_start_time_seconds",
                "Time this worker successfully initialized its CakeBox SDK",
                labels,
                registry=self._registry,
                multiprocess_mode="liveall",
            ).labels(*values)
            heartbeat = Gauge(
                "cakebox_sdk_runtime_heartbeat_seconds",
                "Last heartbeat of the initialized CakeBox SDK worker",
                labels,
                registry=self._registry,
                multiprocess_mode="liveall",
            ).labels(*values)
            start.set(started)
            heartbeat.set(started)

            def refresh():
                while True:
                    time.sleep(15)
                    heartbeat.set_to_current_time()

            threading.Thread(
                target=refresh, name="cakebox-runtime-metrics", daemon=True
            ).start()
        except Exception:
            # Identity reporting must not prevent the engine from starting.
            logging.getLogger(__name__).warning(
                "CakeBox runtime metrics failed", exc_info=True
            )

    def _accept(self, model):
        try:
            valid = (
                isinstance(model, str)
                and bool(model)
                and len(model.encode("utf-8")) <= 1024
                and not any(unicodedata.category(c) == "Cc" for c in model)
            )
        except UnicodeError:
            valid = False
        with self._lock:
            if not valid or (model not in self._models and len(self._models) >= 128):
                self._dropped.inc()
                return False
            self._models.add(model)
            return True

    def observe_rpc(self, model, method, result, duration_seconds):
        if self._accept(model):
            method = method if method in _METHODS else "other"
            result = result if result in _RPC_RESULTS else "protocol_error"
            self._rpc.labels(model, method, result).inc()
            self._rpc_duration.labels(model, method).observe(duration_seconds)

    def observe_operation(self, model, operation, result, duration_seconds):
        if self._accept(model):
            # Unknown operation must not introduce another label value.
            if operation not in _OPERATIONS:
                self._dropped.inc()
                return
            result = result if result in _OPERATION_RESULTS else "unknown"
            self._operations.labels(model, operation, result).inc()
            self._operation_duration.labels(model, operation).observe(duration_seconds)

    def observe_data_io(
        self,
        model,
        operation,
        tier,
        result,
        duration_seconds,
        bytes_by_tier,
        backend="unknown",
    ):
        if not self._accept(model):
            return
        if (
            operation not in _DATA_IO_OPERATIONS
            or tier not in _DATA_IO_BATCH_TIERS
            or result not in _DATA_IO_RESULTS
            or any(
                source not in _DATA_IO_TIERS or type(size) is not int or size <= 0
                for source, size in bytes_by_tier.items()
            )
        ):
            self._dropped.inc()
            return
        if not self._accept_data_backend(model, backend):
            return
        for source, size in bytes_by_tier.items():
            self._data_io_bytes.labels(model, backend, operation, source).inc(size)
        self._data_io_duration.labels(model, backend, operation, tier, result).observe(
            duration_seconds
        )

    def _accept_data_backend(self, model, backend):
        # Old SDKs omit backend. Preserve their events as unknown rather than
        # inferring a backend from mutable routing configuration.
        try:
            valid_backend = (
                isinstance(backend, str)
                and bool(backend)
                and len(backend.encode("utf-8")) <= 1024
                and not any(unicodedata.category(c) == "Cc" for c in backend)
            )
        except UnicodeError:
            valid_backend = False
        with self._lock:
            pair = (model, backend) if valid_backend else None
            if not valid_backend or (
                pair not in self._data_io_model_backends
                and len(self._data_io_model_backends) >= _MAX_DATA_IO_MODEL_BACKENDS
            ):
                self._dropped.inc()
                return False
            self._data_io_model_backends.add(pair)
        return True

    def record_fallback(self, model, reason):
        if self._accept(model):
            reason = reason if reason in _REASONS else "other"
            self._fallbacks.labels(model, reason).inc()


_instance = None
_lock = threading.Lock()


def _after_fork():
    global _instance, _lock
    _instance = None
    _lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def get_cakebox_client_metrics():
    """Return the one adapter owned by this worker, never by its parent."""
    global _instance
    with _lock:
        if _instance is None:
            _instance = CakeBoxClientMetrics()
        return _instance
