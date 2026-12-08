from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from queue import Empty, Queue
from typing import TYPE_CHECKING

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.linker_experiment_trace import emit, make_trace
from sglang.srt.mem_cache.linker_storage_groups import (
    group_storage_refs,
    storage_namespace,
)
from sglang.srt.mem_cache.storage.mooncake_store.compat import (
    disable_dfs_prefetch,
    supports_feature,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.linker_fault_injection import (
    arm_load_failure_injection,
)
from sglang.srt.mem_cache.unified_cache_linker import UnifiedCacheLinker
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_STORAGE,
    StorageMetricsCollector,
    resolve_collector_class,
)
from sglang.srt.utils import freeze_gc, get_device_module

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)
device_module = get_device_module()

DEFAULT_LOAD_LAYER_GROUP = 1
DEFAULT_LOAD_THREADS = 4

DFS_BATCH_GET_TIMEOUT = -1607
DFS_BATCH_GET_ADMISSION_TIMEOUT = -1608


def _get_mooncake_storage_metrics_dp_rank(server_args, params) -> int:
    if getattr(server_args, "enable_dp_attention", False):
        from sglang.srt.layers.dp_attention import get_attention_dp_rank

        return get_attention_dp_rank()
    return getattr(params, "dp_rank", None) or 0


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _windowed_draft_storage_config(extra_config, *, windowed_draft):
    if not windowed_draft:
        return extra_config
    config = dict(extra_config or {})
    tag = config.get("extra_backend_tag")
    prefix = str(tag) + "_" if tag is not None else ""
    config["extra_backend_tag"] = prefix + "dspark_ring_v1"
    return config


def _session_refresh_age_config() -> float:
    """Refresh-skip age in seconds from the environment.

    The master's TTL is not visible to the client, so the deployment declares
    it; an age that would not leave any of that TTL disables skipping.
    """
    age_s = float(os.environ.get("SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S", "0") or 0)
    lease_ttl_s = float(os.environ.get("SGLANG_MOONCAKE_LEASE_TTL_S", "10") or 10)
    if not math.isfinite(age_s) or age_s < 0:
        raise ValueError(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S must be a finite value >= 0"
        )
    if not math.isfinite(lease_ttl_s) or lease_ttl_s <= 0:
        raise ValueError("SGLANG_MOONCAKE_LEASE_TTL_S must be a finite value > 0")
    if age_s >= lease_ttl_s:
        logger.warning(
            "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S=%.3f is not below the lease "
            "TTL %.3f s; disabling refresh skipping",
            age_s,
            lease_ttl_s,
        )
        age_s = 0.0
    return age_s


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}
        self.reported: set[int] = set()

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        failure = RuntimeError(f"{type(error).__name__}: {error}")
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(failure)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        try:
            futures[threshold].result()
        except BaseException as error:
            if index not in self.reported:
                self.reported.add(index)
                logger.error(
                    "Mooncake layer-wise KV load failed for batch %d: %s",
                    index,
                    error,
                )
            error.__traceback__ = None
        finally:
            if threshold == self.num_layers - 1:
                self.futures.pop(index, None)
                self.reported.discard(index)

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()
        self.reported.clear()


class _DraftLayerLoadCounter:
    """Translate draft-local layers into the target + MTP load sequence."""

    def __init__(self, counter: LayerWiseLoadCounter, offset: int):
        self.counter = counter
        self.offset = offset

    def wait_until(self, layer: int) -> None:
        self.counter.wait_until(self.offset + layer)


class MooncakeDirectLinker(UnifiedCacheLinker):
    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        storage=None,
    ):
        self.host_prefetch_enabled = bool(
            getattr(
                server_args,
                "mooncake_enable_waiting_queue_dfs_prefetch",
                False,
            )
        )
        if self.host_prefetch_enabled and (
            server_args.schedule_policy != "fcfs"
            or server_args.disaggregation_mode not in ("null", "prefill")
            or params.pp_size != 1
        ):
            self.host_prefetch_enabled = False
            logger.warning(
                "Waiting-queue DFS prefetch disabled: requires FCFS scheduling, "
                "a prefill or non-disaggregated role, and pp_size=1."
            )
        self.page_size = params.page_size
        self.enable_page_wise_load = server_args.mooncake_enable_page_wise_load
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        self.read_layout_enabled = envs.SGLANG_MOONCAKE_READ_LAYOUT.get()
        self._load_revalidation_groups = ()
        if (
            getattr(kvcache, "layer_shard_enabled", False)
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            self._load_revalidation_groups = tuple(
                group
                for group in (params.attn_cp_cache_group, params.attn_tp_cache_group)
                if group is not None
                and torch.distributed.get_world_size(group=group) > 1
            )
        self._experiment_trace = make_trace(params.attn_cp_rank)

        tp_rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=params.tp_cache_group)
        self.tp_rank = tp_rank
        extra_config, *_ = HybridCacheController.parse_storage_backend_extra_config(
            server_args.hicache_storage_backend_extra_config
        )
        extra_config = _windowed_draft_storage_config(
            extra_config,
            windowed_draft=bool(params.mtp_draft_device_pools)
            and envs.SGLANG_DSPARK_SWA_KV_POOL.get(),
        )
        self.load_layer_group = max(
            1,
            int(extra_config.get("linker_load_layer_group", DEFAULT_LOAD_LAYER_GROUP)),
        )
        # Explicit backend JSON wins over the environment. Invalid environment
        # values must reach the same validation collectives on every rank.
        if "direct_storage_page_size" in extra_config:
            value = extra_config["direct_storage_page_size"]
        else:
            raw = envs.SGLANG_HICACHE_DIRECT_STORAGE_PAGE_SIZE.get()
            try:
                value = self.page_size if raw is None else int(raw)
            except (ValueError, TypeError):
                value = None
        supported = (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value in (self.page_size, 128, 256)
        )
        self.storage_page_size = value if supported else -1
        self.grouped_storage = (
            supported and value in (128, 256) and self.page_size == 64
        )
        if value in (128, 256) and value != self.page_size:
            supported = supported and self.page_size == 64
        if self.grouped_storage:
            supported = supported and (
                params.pp_size == 1
                and len(components) == 1
                and next(iter(components)).name == "FULL"
                and hasattr(kvcache, "index_k_with_scale_buffer")
                and self.pool_group.is_mla_backend
                # Agree on unsupported combinations before starting any I/O.
                and all(
                    entry.name in (PoolName.KV, PoolName.INDEXER)
                    and entry.indices_from_pool == PoolName.KV
                    and entry.packed
                    and len(entry.components) == 1
                    for entry in self.pools.values()
                )
            )
        # All ranks validate before any mode-specific storage initialization.
        # Keep these collectives on the scheduler thread, never in I/O workers.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            state = torch.tensor(
                [
                    int(supported),
                    self.storage_page_size,
                    -self.storage_page_size,
                    self.page_size,
                    -self.page_size,
                ],
                dtype=torch.int64,
            )
            for group in (params.attn_cp_cache_group, params.attn_tp_cache_group):
                if group is not None and torch.distributed.get_world_size(group) > 1:
                    torch.distributed.all_reduce(
                        state, torch.distributed.ReduceOp.MIN, group
                    )
            supported = bool(state[0].item()) and (
                state[1].item() == -state[2].item()
                and state[3].item() == -state[4].item()
            )
        if not supported:
            raise ValueError(
                "direct_storage_page_size / SGLANG_HICACHE_DIRECT_STORAGE_PAGE_SIZE "
                "must agree across CP/TP ranks; 128 or 256 "
                "requires GPU page_size=64, DSA FULL-only packed pools and PP1."
            )
        # FULL feeds both KV and indexer with ALL_PAGES. Use the model-wide
        # component set so every CP/TP rank chooses the same collective shape.
        self.lookup_has_dense_prefix = not self.grouped_storage and set(components) == {
            ComponentType.FULL
        }
        if self.grouped_storage and torch.distributed.is_initialized():
            # Revalidation is another scheduler-side branch: a missing object
            # on one rank must make every rank recompute the same prefix.
            self._load_revalidation_groups = tuple(
                group
                for group in (params.attn_cp_cache_group, params.attn_tp_cache_group)
                if group is not None
                and torch.distributed.get_world_size(group=group) > 1
            )
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=server_args.tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=self.pool_group.is_mla_backend,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=server_args.model_path,
            extra_config=extra_config,
            dp_rank=getattr(params, "dp_rank", None),
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(
                storage_config,
                mem_pool=None,
                enable_client_http_server=params.enable_metrics,
                enable_dfs_prefetch=self.host_prefetch_enabled,
            )
        else:
            self.storage = storage
        if self.grouped_storage:
            prefix = getattr(self.storage, "config_prefix", None)
            layout = [
                self.page_size,
                server_args.tp_size,
                params.attn_cp_size,
                params.pp_size,
                self.num_layers,
                [
                    [
                        name.value,
                        sorted(pool.layer_mapping.items()),
                        [
                            [
                                str(buffer.dtype),
                                list(buffer.shape[1:]),
                                list(buffer.stride()[1:]),
                            ]
                            for buffer in pool.kv_buffer
                        ],
                        [
                            [size for _, _, size in component]
                            for component in pool.buffer_meta
                        ],
                    ]
                    for name, pool in self.pools.items()
                ],
            ]
            tag = storage_namespace(layout, self.storage_page_size)
            self.storage.config_prefix = f"{prefix}_{tag}" if prefix else tag
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        rank_suffix = f"tp{tp_rank}_cp{params.attn_cp_rank}_pp{params.pp_rank}"
        self.storage.mla_suffix = rank_suffix
        self.storage.mha_suffix = rank_suffix
        # Skip the admission-time lease refresh of a prefetched request whose
        # oldest session key was leased less than this many seconds ago. The
        # master never evicts a leased object, so the refresh only buys lease
        # time; 0 keeps the refresh unconditional. Must leave enough of the
        # deployment's lease TTL to cover admission through load completion.
        if self.host_prefetch_enabled:
            self.session_refresh_age_s = _session_refresh_age_config()
            self._disable_refresh_skip_for_groups()
            self.host_prefetch_limit = int(
                getattr(
                    server_args, "mooncake_waiting_queue_dfs_prefetch_max_requests", 8
                )
            )
            self.host_prefetch_worker_count = int(
                getattr(server_args, "mooncake_waiting_queue_dfs_prefetch_workers", 2)
            )
            if self.host_prefetch_limit <= 0:
                raise ValueError(
                    "--mooncake-waiting-queue-dfs-prefetch-max-requests must be "
                    f"positive, got {self.host_prefetch_limit}."
                )
            if self.host_prefetch_worker_count <= 0:
                raise ValueError(
                    "--mooncake-waiting-queue-dfs-prefetch-workers must be "
                    f"positive, got {self.host_prefetch_worker_count}."
                )
            self.host_prefetch_worker_count = min(
                self.host_prefetch_worker_count, self.host_prefetch_limit
            )
        self._initialize_read_layout()
        default_load_threads = DEFAULT_LOAD_THREADS if self.read_layout_enabled else 1
        self.load_threads = max(
            1, int(extra_config.get("linker_load_threads", default_load_threads))
        )
        prefetch_enabled = self._resolve_host_prefetch_enabled(
            params, requested=self.host_prefetch_enabled
        )
        if self.host_prefetch_enabled and not prefetch_enabled:
            self.disable_waiting_queue_prefetch()
        self.host_prefetch_enabled = prefetch_enabled

        self.storage_metrics_collector = None
        if params.enable_metrics:
            labels = {
                "storage_backend": "mooncake_direct",
                "tp_rank": tp_rank,
                "dp_rank": _get_mooncake_storage_metrics_dp_rank(server_args, params),
                "pp_rank": params.pp_rank,
                "pp_size": params.pp_size,
                "attn_cp_rank": params.attn_cp_rank,
                "attn_cp_size": params.attn_cp_size,
            }
            if server_args.extra_metric_labels:
                labels.update(server_args.extra_metric_labels)
            collector_cls = resolve_collector_class(
                server_args, STAT_LOGGER_ROLE_STORAGE, StorageMetricsCollector
            )
            self.storage_metrics_collector = collector_cls(labels=labels)
        emit(
            self,
            "storage_ready",
            gpu_page_size=self.page_size,
            storage_page_size=self.storage_page_size,
            namespace=self.storage.config_prefix,
            pools={str(n): len(p.kv_buffer) for n, p in self.pools.items()},
        )

        self.register_buffers()
        self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)
        draft_offset = kvcache.layer_num
        for pool in params.mtp_draft_device_pools:
            pool.register_layer_transfer_counter(
                _DraftLayerLoadCounter(self.layer_done_counter, draft_offset)
            )
            draft_offset += pool.layer_num
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.pending_load_tokens: dict[str, int] = {}
        self.pending_load_started: dict[str, float] = {}
        self.gc_frozen = False
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object] | None
        ] = Queue()
        self.completed_loads: Queue[tuple[list[str], bool]] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, float, object] | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0}
        if (self.load_layer_group > 1 or self.load_threads > 1) and (
            not self.grouped_storage or self.read_layout_enabled
        ):
            self.load_io_executor = ThreadPoolExecutor(
                self.load_threads, thread_name_prefix=f"mooncake-load-io-tp{tp_rank}"
            )
            logger.info(
                "Mooncake layer-wise %s loads: layer_group=%d threads=%d",
                "ReadLayout" if self.read_layout_enabled else "range",
                self.load_layer_group,
                self.load_threads,
            )
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        self.host_prefetch_threads: list[threading.Thread] = []
        if self.host_prefetch_enabled:
            self.prepared_load_sessions: dict[str, list[str]] = {}
            self.session_refcounts: dict[str, int] = {}
            self.session_sources: dict[str, str] = {}
            # Conservative base of the RPC that last granted a read lease.
            self.session_lease_base: dict[str, float] = {}
            self.session_lock = threading.Lock()
            self.host_prefetch_lock = threading.Lock()
            self.host_prefetch_entries: dict[str, dict[str, object]] = {}
            self.host_prefetch_generation = 0
            self.host_prefetch_queue: Queue[tuple[str, list[PoolTransfer]] | None] = (
                Queue()
            )
            for worker_id in range(self.host_prefetch_worker_count):
                thread = threading.Thread(
                    target=self.host_prefetch_thread_func,
                    daemon=True,
                    name=f"mooncake-host-prefetch-tp{tp_rank}-{worker_id}",
                )
                self.host_prefetch_threads.append(thread)
                thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()
        logger.info(
            "Mooncake direct linker ready: rank=%s layers=%d draft_layers=%d pools=%s",
            rank_suffix,
            self.num_layers,
            sum(p.layer_num for p in params.mtp_draft_device_pools),
            {name.value: len(pool.kv_buffer) for name, pool in self.pools.items()},
        )

    # Defaults for instances built without __init__ (unit-test fixtures).
    session_refresh_age_s = 0.0
    load_io_executor: ThreadPoolExecutor | None = None

    def _disable_refresh_skip_for_groups(self) -> None:
        group_semantics = getattr(self.storage, "_can_use_group_semantics", None)
        if (
            self.session_refresh_age_s > 0
            and callable(group_semantics)
            and group_semantics()
        ):
            # A grouped object's lease is only extended once half of it is
            # left, yet every reply reports the full TTL: the client-side
            # deadline can run up to TTL/2 past the master's.
            logger.warning(
                "SGLANG_MOONCAKE_SESSION_REFRESH_AGE_S is ignored with Mooncake "
                "group semantics"
            )
            self.session_refresh_age_s = 0.0

    def _lease_bases(self) -> dict[str, float]:
        bases = getattr(self, "session_lease_base", None)
        if bases is None:
            bases = self.session_lease_base = {}
        return bases

    def _local_host_prefetch_capability(self, requested: bool) -> tuple[bool, str]:
        """Return whether this rank can run waiting-queue DFS prefetch."""
        if not requested:
            return False, "disabled by --mooncake-enable-waiting-queue-dfs-prefetch"
        store = self.storage.store
        missing = [
            name
            for name in (
                "batch_get_session_start_with_sources",
                "batch_get_session_prefetch",
                "batch_get_session_refresh",
                "dfs_prefetch_arena_available",
                "disable_dfs_prefetch",
            )
            if not callable(getattr(store, name, None))
        ]
        if missing:
            return False, "Mooncake package lacks " + ", ".join(missing)
        if not supports_feature(store, "dfs_prefetch"):
            return False, "Mooncake client mode does not support waiting-queue prefetch"
        try:
            if store.dfs_prefetch_arena_available():
                return True, "ready"
            status = getattr(store, "dfs_prefetch_arena_status", None)
            reason = status() if callable(status) else "unavailable"
        except Exception as exc:
            reason = f"arena query failed: {exc!r}"
        return False, (
            f"DFS prefetch arena unavailable ({reason}); set "
            "MC_STORE_DFS_PREFETCH_ARENA_SIZE_BYTES on prefill"
        )

    def _resolve_host_prefetch_enabled(
        self, params: CacheInitParams, *, requested: bool
    ) -> bool:
        """Agree on waiting-queue prefetch once, before any worker starts.

        Every rank that builds this linker takes part unconditionally, so the
        scheduler's per-request prefetch collectives are entered by all ranks
        or by none. The groups and their order match
        ``UnifiedRadixCache._all_reduce_attn_groups``.
        """
        local_ok, reason = self._local_host_prefetch_capability(requested)
        verdict = torch.tensor([int(local_ok)], dtype=torch.int)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            reduced = False
            for group in (params.attn_cp_cache_group, params.attn_tp_cache_group):
                if (
                    group is not None
                    and torch.distributed.get_world_size(group=group) > 1
                ):
                    torch.distributed.all_reduce(
                        verdict, op=torch.distributed.ReduceOp.MIN, group=group
                    )
                    reduced = True
            tp_group = params.tp_cache_group
            if (
                not reduced
                and tp_group is not None
                and torch.distributed.get_world_size(group=tp_group) > 1
            ):
                torch.distributed.all_reduce(
                    verdict, op=torch.distributed.ReduceOp.MIN, group=tp_group
                )
        enabled = bool(verdict.item())
        if requested and not enabled:
            logger.warning(
                "Mooncake waiting-queue DFS prefetch disabled on all ranks; "
                "local status: %s (if ready, another rank is unavailable)",
                reason,
            )
        elif enabled:
            logger.info("Mooncake waiting-queue DFS prefetch enabled")
        return enabled

    def waiting_queue_prefetch_enabled(self) -> bool:
        return self.host_prefetch_enabled

    def get_local_dfs_health_policy(self) -> tuple[bool, bool] | None:
        return self.storage.get_local_dfs_health_policy()

    def apply_dfs_health_policy(self, allow_read: bool, allow_write: bool) -> None:
        self.storage.apply_dfs_health_policy(allow_read, allow_write)

    def _report_dfs_operation_timeout(self, capability: str, error: int) -> None:
        self.storage._report_dfs_operation_timeout(capability, error)

    def _report_range_read_timeout(self, *result_groups: object) -> None:
        # Report one DFS I/O timeout per native batch. Admission backpressure
        # is local to the client and does not affect DFS health.
        if any(
            isinstance(group, (list, tuple)) and DFS_BATCH_GET_TIMEOUT in group
            for group in result_groups
        ):
            self._report_dfs_operation_timeout("read", DFS_BATCH_GET_TIMEOUT)

    def _dfs_read_policy_allows_read(self) -> bool:
        getter = getattr(self.storage, "get_local_dfs_health_policy", None)
        if not callable(getter):
            return True
        policy = getter()
        return policy is None or (bool(policy[0]) and bool(policy[1]))

    def disable_waiting_queue_prefetch(self) -> None:
        # Startup only, before any request or prefetch submission. Keep the
        # native client and its pinned arena consistent with the final switch.
        disable_dfs_prefetch(self.storage.store)
        self.host_prefetch_enabled = False

    def _initialize_read_layout(self) -> None:
        if self.read_layout_enabled is False:
            return
        requested = self.read_layout_enabled is True
        self.read_layout_enabled = supports_feature(self.storage.store, "read_layout")
        if not self.read_layout_enabled:
            if requested:
                raise RuntimeError(
                    "Mooncake package does not support compact layout reads"
                )
            return
        from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

        self._read_layout_types = ReadComponent, ReadKeyMapping, ReadLayout
        logger.info("Mooncake compact layout reads enabled (Python layer scheduling)")

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                result = self.storage.store.register_buffer(*allocation)
                if result not in (0, None):
                    raise RuntimeError(
                        "Failed to register GPU KV buffer with Mooncake, "
                        f"error code: {result}."
                    )

    def lookup(self, req: Req, transfers: list[PoolTransfer]) -> list[int]:
        rid = req.rid
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        if getattr(self, "grouped_storage", False):
            try:
                result = self._lookup_grouped(expanded)
                emit(self, "lookup", rid=rid, pages=max(result) if result else 0)
                return result
            except Exception:
                # A failed metadata RPC on one rank is a local miss. The
                # scheduler still enters the common-prefix intersection.
                logger.exception("Mooncake grouped lookup failed; treating as miss")
                return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        # Every PP stage checks every PP shard. The wrapper's existing TP/CP
        # reduction then selects a boundary that all ranks can restore.
        result = self.storage.batch_exists_v2(page_keys, expanded, query_all_pp=True)
        restorable = result.restorable_prefix_pages or []
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )
        return restorable

    def revalidate_load(
        self, transfers: list[PoolTransfer], req: Req | None = None
    ) -> bool:
        try:
            valid = self._revalidate_load_local(transfers)
        except BaseException:
            logger.exception("Mooncake direct linker load revalidation error")
            valid = False
        groups = getattr(self, "_load_revalidation_groups", ())
        if groups:
            # LayerSplit shards can be evicted independently after lookup.
            # All CP ranks must either restore or recompute the same prefix.
            verdict = torch.tensor([int(valid)], dtype=torch.int)
            for group in groups:
                torch.distributed.all_reduce(
                    verdict, op=torch.distributed.ReduceOp.MIN, group=group
                )
            valid = bool(verdict.item())
        return valid

    def _revalidate_load_local(self, transfers: list[PoolTransfer]) -> bool:
        """Re-check remote objects before committing device slots to a load.

        The match-time lookup and ``batch_get_session_start`` can be minutes
        apart; master-side memory-watermark eviction in that window expires
        replicas and would fail the layer-wise load fatally. Re-checking here
        lets the caller degrade the request to a plain cache miss instead.

        Errors fail closed so a failed session check cannot be admitted again.
        """
        resolved = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not resolved:
            return True
        if getattr(self, "grouped_storage", False):
            self._validate_grouped_transfers(resolved)
        key_strs: list[str] = []
        for transfer in resolved:
            if getattr(self, "grouped_storage", False):
                groups = group_storage_refs(transfer.storage_refs)
                key_strs.extend(
                    self._storage_object_keys([key for key, _ in groups], transfer)
                )
            else:
                component_keys, _ = self.storage._get_hybrid_page_component_keys(
                    list(transfer.keys), transfer
                )
                key_strs.extend(self.storage._tag_keys(component_keys))
        if not key_strs:
            return True
        exist = self.storage._batch_exist(key_strs)
        if len(exist) != len(key_strs):
            return False
        missing = [key for key, state in zip(key_strs, exist) if state != 1]
        if missing:
            logger.warning(
                "Mooncake direct linker load revalidation failed: "
                "missing=%d/%d keys (master eviction race), "
                "degrading request to cache miss",
                len(missing),
                len(key_strs),
            )
            failed_get_cache = getattr(self.storage, "failed_get_cache", None)
            if failed_get_cache is not None:
                failed_get_cache.update_batch([], missing)
            return False
        return True

    def load(self, req: Req, transfers: list[PoolTransfer]) -> bool:
        rid = req.rid
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if getattr(self, "grouped_storage", False):
            self._validate_grouped_transfers(expanded)
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        if self.host_prefetch_enabled:
            with self.host_prefetch_lock:
                entry = self.host_prefetch_entries.get(rid)
                if entry is not None and entry.get("state") == "claimed":
                    entry["state"] = "loading"
        logical_pages = {
            page_key for transfer in expanded for page_key in transfer.keys
        }
        pending_load_tokens = getattr(self, "pending_load_tokens", None)
        if pending_load_tokens is None:
            pending_load_tokens = self.pending_load_tokens = {}
        pending_load_tokens[rid] = len(logical_pages) * self.page_size
        pending_load_started = getattr(self, "pending_load_started", None)
        if pending_load_started is None:
            pending_load_started = self.pending_load_started = {}
        pending_load_started[rid] = time.perf_counter()
        return True

    def prepare_load(self, req: Req, transfers: list[PoolTransfer]) -> bool:
        """Acquire key-indexed Mooncake sessions for a future range read."""
        return self._prepare_load_by_rid(req.rid, transfers)

    def _prepare_load_by_rid(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        if not self.host_prefetch_enabled:
            return False
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        return self._prepare_expanded_load(rid, expanded)

    def _transfer_session_keys(self, transfer: PoolTransfer) -> list[str]:
        if getattr(self, "grouped_storage", False):
            groups = group_storage_refs(transfer.storage_refs)
            return self._storage_object_keys([key for key, _ in groups], transfer)
        keys, _ = self.storage._get_hybrid_page_component_keys(
            list(transfer.keys), transfer
        )
        return self.storage._tag_keys(keys)

    def _prepare_expanded_load(self, rid: str, expanded: list[PoolTransfer]) -> bool:
        if getattr(self, "grouped_storage", False):
            self._validate_grouped_transfers(expanded)
        keys = []
        seen = set()
        for transfer in expanded:
            for key in self._transfer_session_keys(transfer):
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        if not keys:
            return False

        with self.session_lock:
            if rid in self.prepared_load_sessions:
                if self.prepared_load_sessions[rid] != keys:
                    return False
                reused_keys = keys
            else:
                acquired = []
                new_keys = []
                reused_keys = []
                for key in keys:
                    if key in self.session_refcounts:
                        self.session_refcounts[key] += 1
                        if self.host_prefetch_enabled:
                            self.session_sources.setdefault(key, "unknown")
                            # Shared keys have no reliable lease-age shortcut.
                            self._lease_bases().pop(key, None)
                        acquired.append(key)
                        reused_keys.append(key)
                    else:
                        new_keys.append(key)

                lease_base = time.monotonic() if self.host_prefetch_enabled else 0.0
                try:
                    if new_keys and self.host_prefetch_enabled:
                        results, sources = (
                            self.storage.store.batch_get_session_start_with_sources(
                                new_keys
                            )
                        )
                        results = list(results)
                        sources = list(sources)
                    elif new_keys:
                        results = list(
                            self.storage.store.batch_get_session_start(new_keys)
                        )
                        sources = []
                    else:
                        results = []
                        sources = []
                except BaseException:
                    logger.warning(
                        "Mooncake get session start raised for rid=%s",
                        rid,
                        exc_info=True,
                    )
                    self._rollback_session_refs_locked(acquired + new_keys)
                    return False

                failed = len(results) != len(new_keys) or any(
                    result != 0 for result in results
                )
                for index, key in enumerate(new_keys):
                    if index < len(results) and results[index] == 0:
                        self.session_refcounts[key] = 1
                        if self.host_prefetch_enabled:
                            source = (
                                sources[index] if index < len(sources) else "unknown"
                            )
                            self.session_sources[key] = str(source).lower()
                            self._lease_bases()[key] = lease_base
                        acquired.append(key)
                if failed:
                    self._rollback_session_refs_locked(acquired)
                    return False

                self.prepared_load_sessions[rid] = acquired

        # New keys already queried the master; only reused sessions need checking.
        if reused_keys and not self._refresh_session_keys(reused_keys):
            self._abort_prepared_load_now(rid)
            return False
        return True

    def _refresh_session_keys(self, keys: list[str]) -> bool:
        """Apply the admission lease-age check before explicitly refreshing."""
        with self.session_lock:
            bases = [self._lease_bases().get(key) for key in keys]
            private = all(self.session_refcounts.get(key, 0) == 1 for key in keys)
        if not keys:
            return False
        oldest = None if None in bases else min(bases)
        # Include time spent waiting for another request's session-start RPC.
        age = float("inf") if oldest is None else time.monotonic() - oldest
        if (
            self._dfs_read_policy_allows_read()
            and self.session_refresh_age_s > 0
            and private
            and age < self.session_refresh_age_s
        ):
            return True
        lease_base = time.monotonic()
        try:
            results = list(self.storage.store.batch_get_session_refresh(keys))
        except BaseException:
            logger.warning("Mooncake session refresh failed", exc_info=True)
            results = []
        ok = len(results) == len(keys) and all(result == 0 for result in results)
        with self.session_lock:
            bases = self._lease_bases()
            for key in keys:
                if not ok:
                    bases.pop(key, None)
                elif key in bases:
                    # Shared or ended keys must not regain a private lease base.
                    bases[key] = lease_base
        return ok

    def submit_host_prefetch(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        if not self.host_prefetch_enabled:
            return False
        kv_transfer = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV), None
        )
        if kv_transfer is None or not kv_transfer.keys:
            return False
        with self.host_prefetch_lock:
            active = sum(
                entry.get("state")
                in {
                    "queued",
                    "preparing",
                    "reading",
                    "dfs_prefetched",
                    "claimed",
                    "loading",
                }
                for entry in self.host_prefetch_entries.values()
            )
            if rid in self.host_prefetch_entries or active >= self.host_prefetch_limit:
                return False
            self.host_prefetch_generation += 1
            generation = self.host_prefetch_generation
            queued_transfers = list(transfers)
            self.host_prefetch_entries[rid] = {
                "state": "queued",
                "queued_at": time.monotonic(),
                "cancelled": False,
                "transfers": queued_transfers,
                "session_rid": self._host_prefetch_session_rid(rid, generation),
            }

        # Session creation can contact DFS. The scheduler only publishes the
        # work item; this worker owns both preparation and the DFS read.
        self.host_prefetch_queue.put((rid, queued_transfers))
        self._log_host_prefetch_metric("event", "submitted")
        return True

    def get_host_prefetch_status(self, rid: str) -> str | None:
        if not self.host_prefetch_enabled:
            return None
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None:
                return None
            return str(entry.get("state"))

    def revalidate_host_prefetch(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return False
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if (
                entry is None
                or entry.get("state") != "dfs_prefetched"
                or entry.get("cancelled")
            ):
                return False
            session_rid = str(entry["session_rid"])
        with self.session_lock:
            keys = list(self.prepared_load_sessions.get(session_rid, ()))
        return self._refresh_session_keys(keys)

    def revalidate_no_prefetch_needed(self, rid: str) -> bool:
        """Re-check the keys of a request that needed no DFS prefetch.

        The worker released its session on finding no DFS keys, so nothing
        pins the objects while the request waits for admission. Returning
        False sends every rank back to the normal path, whose revalidation
        degrades an evicted prefix to a cache miss.
        """
        if not self.host_prefetch_enabled:
            return False
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if (
                entry is None
                or entry.get("state") != "no_prefetch_needed"
                or entry.get("cancelled")
            ):
                return False
            keys = list(entry.get("no_prefetch_keys", ()))
        if not keys:
            return False
        try:
            exist = list(self.storage._batch_exist(keys))
        except BaseException:
            logger.warning(
                "Mooncake waiting-queue existence check failed for rid=%s",
                rid,
                exc_info=True,
            )
            return False
        missing = len(keys) - sum(1 for state in exist if state == 1)
        if len(exist) != len(keys) or missing:
            logger.warning(
                "Mooncake waiting-queue keys changed while queued for rid=%s: "
                "missing=%d/%d, falling back to the normal load path",
                rid,
                missing,
                len(keys),
            )
            return False
        return True

    def claim_ready_host_prefetch(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return False
        # Session RPCs may hold session_lock; wait before locking worker state.
        # Keep session ownership and the claimed state atomic under both locks.
        with self.session_lock, self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None or entry.get("state") != "dfs_prefetched":
                return False
            session_rid = str(entry["session_rid"])
            if (
                rid in self.prepared_load_sessions
                or session_rid not in self.prepared_load_sessions
            ):
                return False
            self.prepared_load_sessions[rid] = self.prepared_load_sessions.pop(
                session_rid
            )
            entry["state"] = "claimed"
            ready_at = entry.get("ready_at")
        if ready_at is not None:
            self._log_host_prefetch_metric(
                "claim", "claimed", time.monotonic() - ready_at
            )
        return True

    def cancel_host_prefetch(self, rid: str) -> None:
        if not self.host_prefetch_enabled:
            return
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is None:
                return
            state = str(entry.get("state"))
            session_rid = str(entry["session_rid"])
            if state in {"preparing", "reading", "loading"}:
                entry["cancelled"] = True
                return
            self.host_prefetch_entries.pop(rid, None)
        if state == "queued":
            self._log_host_prefetch_metric(
                "result", "cancelled", time.monotonic() - entry["queued_at"]
            )
        elif state == "dfs_prefetched":
            self._log_host_prefetch_metric("event", "discarded_ready")
        self._abort_prepared_load_now(rid if state == "claimed" else session_rid)

    @staticmethod
    def _host_prefetch_session_rid(rid: str, generation: int) -> str:
        return f"__sglang_waiting_queue_prefetch__:{rid}:{generation}"

    def host_prefetch_thread_func(self) -> None:
        if envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.get():
            prefetch_batch = getattr(
                self.storage.store, "batch_get_session_prefetch_batch", None
            )
            if callable(prefetch_batch):
                self._host_prefetch_batch_thread_func(prefetch_batch)
                return
        self._host_prefetch_single_thread_func()

    def _host_prefetch_single_thread_func(self) -> None:
        while True:
            task = self.host_prefetch_queue.get()
            try:
                if task is None:
                    return
                rid, transfers = task
                with self.host_prefetch_lock:
                    entry = self.host_prefetch_entries.get(rid)
                    if entry is None or entry.get("transfers") is not transfers:
                        continue
                    session_rid = str(entry["session_rid"])
                    if entry.get("cancelled"):
                        self.host_prefetch_entries.pop(rid, None)
                        continue
                    entry["state"] = "preparing"

                try:
                    prepared = self._prepare_load_by_rid(session_rid, transfers)
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue session preparation failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
                    prepared = False
                with self.session_lock:
                    keys = list(self.prepared_load_sessions.get(session_rid, ()))
                if not prepared or not keys:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                    continue

                with self.session_lock:
                    sources = {
                        key: self.session_sources.get(key, "unknown") for key in keys
                    }
                dfs_keys = [key for key in keys if sources[key] in {"dfs", "unknown"}]
                if not dfs_keys:
                    self._finish_host_prefetch(
                        rid, entry, session_rid, "no_prefetch_needed", keys=keys
                    )
                    continue

                with self.host_prefetch_lock:
                    current = self.host_prefetch_entries.get(rid)
                    if current is not entry or current.get("cancelled"):
                        cancelled = True
                    else:
                        cancelled = False
                        current["state"] = "reading"
                if cancelled:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                    continue
                try:
                    results = list(
                        self.storage.store.batch_get_session_prefetch(dfs_keys)
                    )
                    success = len(results) == len(dfs_keys) and all(
                        result == 0 for result in results
                    )
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue DFS prefetch failed for rid=%s",
                        rid,
                        exc_info=True,
                    )
                    success = False
                self._finish_host_prefetch(
                    rid,
                    entry,
                    session_rid,
                    "dfs_prefetched" if success else "failed",
                )
            finally:
                self.host_prefetch_queue.task_done()

    def _host_prefetch_batch_thread_func(self, prefetch_batch) -> None:
        stop = False
        while not stop:
            task = self.host_prefetch_queue.get()
            tasks = [task]
            if callable(prefetch_batch) and task is not None:
                # Take the queued snapshot without waiting for more requests.
                for _ in range(self.host_prefetch_queue.qsize()):
                    try:
                        queued = self.host_prefetch_queue.get_nowait()
                    except Empty:
                        break
                    tasks.append(queued)
                    if queued is None:
                        break
            try:
                reading = []
                for task in tasks:
                    if task is None:
                        stop = True
                        break
                    rid, transfers = task
                    with self.host_prefetch_lock:
                        entry = self.host_prefetch_entries.get(rid)
                        if entry is None or entry.get("transfers") is not transfers:
                            continue
                        session_rid = str(entry["session_rid"])
                        if entry.get("cancelled"):
                            self.host_prefetch_entries.pop(rid, None)
                            continue
                        entry["state"] = "preparing"

                    try:
                        prepared = self._prepare_load_by_rid(session_rid, transfers)
                    except BaseException:
                        logger.warning(
                            "Mooncake waiting-queue session preparation failed for rid=%s",
                            rid,
                            exc_info=True,
                        )
                        prepared = False
                    with self.session_lock:
                        keys = list(self.prepared_load_sessions.get(session_rid, ()))
                        dfs_keys = [
                            key
                            for key in keys
                            if self.session_sources.get(key, "unknown")
                            in {"dfs", "unknown"}
                        ]
                    if not prepared or not keys:
                        self._finish_host_prefetch(rid, entry, session_rid, "failed")
                        continue
                    if not dfs_keys:
                        self._finish_host_prefetch(
                            rid, entry, session_rid, "no_prefetch_needed", keys=keys
                        )
                        continue
                    with self.host_prefetch_lock:
                        current = self.host_prefetch_entries.get(rid)
                        cancelled = current is not entry or current.get("cancelled")
                    if cancelled:
                        self._finish_host_prefetch(rid, entry, session_rid, "failed")
                        continue
                    reading.append((rid, entry, session_rid, dfs_keys))
                # Preparing a later request may block while an earlier one is
                # cancelled. Check the complete snapshot at the dispatch boundary.
                cancelled_reading = []
                retained = []
                with self.host_prefetch_lock:
                    for item in reading:
                        rid, entry, _, _ = item
                        current = self.host_prefetch_entries.get(rid)
                        if current is not entry or entry.get("cancelled"):
                            cancelled_reading.append(item)
                        else:
                            entry["state"] = "reading"
                            retained.append(item)
                for rid, entry, session_rid, _ in cancelled_reading:
                    self._finish_host_prefetch(rid, entry, session_rid, "failed")
                reading = retained
                if not reading:
                    continue
                try:
                    if callable(prefetch_batch):
                        batch_results = [
                            list(results)
                            for results in prefetch_batch([item[3] for item in reading])
                        ]
                    else:
                        batch_results = [
                            list(
                                self.storage.store.batch_get_session_prefetch(
                                    reading[0][3]
                                )
                            )
                        ]
                except BaseException:
                    logger.warning(
                        "Mooncake waiting-queue DFS prefetch batch failed",
                        exc_info=True,
                    )
                    batch_results = []
                for index, (rid, entry, session_rid, dfs_keys) in enumerate(reading):
                    results = batch_results[index] if index < len(batch_results) else []
                    success = (
                        len(batch_results) == len(reading)
                        and len(results) == len(dfs_keys)
                        and all(result == 0 for result in results)
                    )
                    self._finish_host_prefetch(
                        rid,
                        entry,
                        session_rid,
                        "dfs_prefetched" if success else "failed",
                    )
            finally:
                for _ in tasks:
                    self.host_prefetch_queue.task_done()

    def _finish_host_prefetch(
        self,
        rid: str,
        entry: dict[str, object],
        session_rid: str,
        outcome: str,
        *,
        keys: list[str] | None = None,
    ) -> None:
        keep_session = False
        with self.host_prefetch_lock:
            current = self.host_prefetch_entries.get(rid)
            cancelled = bool(
                current is not entry or current is None or current.get("cancelled")
            )
            if (
                current is entry
                and outcome in {"dfs_prefetched", "no_prefetch_needed"}
                and not cancelled
            ):
                if outcome == "no_prefetch_needed":
                    # The session is released below; keep the keys so
                    # admission can re-check them (see
                    # revalidate_no_prefetch_needed). Published together with
                    # the state under the same lock.
                    current["no_prefetch_keys"] = list(keys or ())
                current["state"] = outcome
                if outcome == "dfs_prefetched":
                    current["ready_at"] = time.monotonic()
                keep_session = outcome == "dfs_prefetched"
            if current is entry:
                if cancelled:
                    self.host_prefetch_entries.pop(rid, None)
                elif outcome not in {"dfs_prefetched", "no_prefetch_needed"}:
                    current["state"] = "failed"
        if current is entry:
            self._log_host_prefetch_metric(
                "result",
                "cancelled" if cancelled else outcome,
                time.monotonic() - entry["queued_at"],
            )
        if not keep_session:
            self._abort_prepared_load_now(session_rid)

    def _log_host_prefetch_metric(
        self, kind: str, event: str, duration: float = 0.0
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None:
            return
        try:
            if kind == "result":
                collector.log_waiting_queue_prefetch_result(event, duration)
            elif kind == "claim":
                collector.log_waiting_queue_prefetch_claim(duration)
            else:
                collector.log_waiting_queue_prefetch_event(event)
        except Exception:
            logger.warning(
                "Failed to record waiting-queue prefetch metrics.", exc_info=True
            )

    def _rollback_session_refs_locked(self, keys: list[str]) -> bool:
        to_end = []
        for key in keys:
            count = self.session_refcounts.get(key, 0)
            if count <= 1:
                self.session_refcounts.pop(key, None)
                if self.host_prefetch_enabled:
                    self.session_sources.pop(key, None)
                    self._lease_bases().pop(key, None)
                to_end.append(key)
            else:
                self.session_refcounts[key] = count - 1
        if to_end:
            try:
                result = self.storage.store.batch_get_session_end(to_end)
                if result not in (0, None):
                    raise RuntimeError(f"Mooncake session end failed: {result}")
            except BaseException:
                logger.warning(
                    "Mooncake get session cleanup failed for %d keys.",
                    len(to_end),
                    exc_info=True,
                )
                return False
        return True

    def _abort_prepared_load_now(self, rid: str) -> bool:
        with self.session_lock:
            keys = self.prepared_load_sessions.pop(rid, [])
            return self._rollback_session_refs_locked(keys)

    def abort_prepared_load(self, rid: str) -> bool:
        if not self.host_prefetch_enabled:
            return True
        with self.host_prefetch_lock:
            entry = self.host_prefetch_entries.get(rid)
            if entry is not None and entry.get("state") in {"claimed", "loading"}:
                self.host_prefetch_entries.pop(rid, None)
        return self._abort_prepared_load_now(rid)

    def cancel_queued_load(self, rid: str) -> bool:
        # Already-published loads cannot be safely canceled without tree rollback.
        return False

    def num_completed_loads(self) -> int:
        return self.completed_loads.qsize()

    def wait_for_pending_loads(self) -> None:
        self.load_queue.join()

    def pop_completed_load(self) -> tuple[list[str], bool]:
        return self.completed_loads.get_nowait()

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        ready_event = device_module.Event()
        ready_event.record()
        self.load_queue.put((counter_index, pending, ready_event))
        self.stats["load"] += len(pending)
        return counter_index

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                counter_index, pending, ready_event = task
                success = False
                try:
                    request_ids = list(pending) if self.host_prefetch_enabled else None
                    success = self.load_layer_wise(
                        counter_index,
                        list(pending.values()),
                        request_ids=request_ids,
                        ready_event=ready_event,
                    )
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load batch failed")
                    if self.host_prefetch_enabled:
                        for rid in pending:
                            try:
                                self.abort_prepared_load(rid)
                            except BaseException:
                                logger.exception(
                                    "Mooncake undispatched session cleanup failed"
                                )
                finally:
                    self._finish_prefetch_metrics(list(pending), success is True)
                    self.completed_loads.put((list(pending), success))
            finally:
                self.load_queue.task_done()

    def load_layer_wise(
        self,
        counter_index: int,
        request_transfers: list[list[PoolTransfer]],
        *,
        request_ids: list[str] | None = None,
        ready_event=None,
    ) -> bool:
        started = []
        success = False
        page_wise = False
        maybe_fail = arm_load_failure_injection(self.tp_rank)
        try:
            if self.host_prefetch_enabled:
                if request_ids is None:
                    raise ValueError("Prefetched loads require request IDs")
                grouped = getattr(self, "grouped_storage", False)
                if grouped and len(request_ids) != len(request_transfers):
                    raise ValueError(
                        "Grouped loads require one transfer list per request"
                    )
                for index, rid in enumerate(request_ids):
                    with self.session_lock:
                        prepared = rid in self.prepared_load_sessions
                        if prepared and grouped:
                            transfers = request_transfers[index]
                            self._validate_grouped_transfers(transfers)
                            held = set(self.prepared_load_sessions[rid])
                            prepared = all(
                                key in held
                                for transfer in transfers
                                for key in self._transfer_session_keys(transfer)
                            )
                    if not prepared:
                        raise RuntimeError(
                            f"Load admitted without prepared session: rid={rid}"
                        )
            if getattr(self, "grouped_storage", False):
                if ready_event is not None:
                    ready_event.synchronize()
                success = self._load_grouped_layer_wise(
                    counter_index, request_transfers
                )
            else:
                batches: dict[PoolName, tuple[list[str], list[int]]] = {}
                for transfers in request_transfers:
                    for transfer in transfers:
                        keys, _ = batches.setdefault(transfer.name, ([], []))
                        component_keys, _ = (
                            self.storage._get_hybrid_page_component_keys(
                                list(transfer.keys), transfer
                            )
                        )
                        keys.extend(self.storage._tag_keys(component_keys))
                # Key construction can overlap the previous forward. Open leases
                # and write the destination rows only after its recorded fence.
                if ready_event is not None:
                    ready_event.synchronize()
                # Session identity is key-based; read entries retain every destination.
                session_keys = list(
                    dict.fromkeys(key for keys, _ in batches.values() for key in keys)
                )
                if not self.host_prefetch_enabled and session_keys:
                    keys_to_start = session_keys
                    acquired = []
                    started.append(acquired)
                    for attempt in range(2):
                        try:
                            result = list(
                                self.storage.store.batch_get_session_start(
                                    keys_to_start
                                )
                            )
                        except BaseException:
                            # A binding/backend exception may follow a partial start.
                            acquired.extend(keys_to_start)
                            raise
                        acquired.extend(
                            key for key, code in zip(keys_to_start, result) if code == 0
                        )
                        failed = [
                            key
                            for i, key in enumerate(keys_to_start)
                            if i >= len(result) or result[i] != 0
                        ]
                        if not failed or len(result) > len(keys_to_start):
                            break
                        if attempt == 0:
                            logger.warning(
                                "Mooncake get session start partial failure "
                                "(keys=%d, failed=%d), retrying failed keys once: results=%s",
                                len(keys_to_start),
                                len(failed),
                                result,
                            )
                            keys_to_start = failed
                    if failed or len(result) != len(keys_to_start):
                        failed_get_cache = getattr(
                            self.storage, "failed_get_cache", None
                        )
                        if failed_get_cache is not None:
                            failed_get_cache.update_batch([], failed)
                        raise RuntimeError(
                            f"Mooncake get session start failed: keys={len(session_keys)}, "
                            f"failed={len(failed)}, results={result}"
                        )
                for transfers in request_transfers:
                    for transfer in transfers:
                        batches[transfer.name][1].extend(
                            self.pools[transfer.name].prepare_locations(
                                transfer.host_indices
                            )
                        )
                # This inspects selected session replicas locally, without restarting
                # sessions or invalidating their prefetched data. Older wheels are unknown.
                all_memory = getattr(
                    self.storage.store, "all_get_sessions_memory", None
                )
                page_wise = self.enable_page_wise_load
                if page_wise and callable(all_memory):
                    try:
                        page_wise = not all_memory(session_keys)
                    except Exception:
                        logger.warning(
                            "Mooncake session source inspection failed; treating sources as unknown",
                            exc_info=True,
                        )
                read_layout = getattr(self, "read_layout_enabled", False)
                if page_wise:
                    if read_layout:
                        self._load_page_wise_with_read_layout(batches, maybe_fail)
                    else:
                        self._load_page_wise_ranges(counter_index, batches, maybe_fail)
                    for layer in range(self.num_layers):
                        self.layer_done_counter.complete(counter_index, layer)
                else:
                    if read_layout:
                        self._load_with_read_layout(counter_index, batches, maybe_fail)
                    else:
                        self._load_layer_wise_ranges(counter_index, batches, maybe_fail)
                success = True
                logger.info(
                    "Mooncake direct linker load completed: mode=%s read_layout=%s requests=%d layers=%d pools=%s",
                    "page_wise" if page_wise else "layer_wise",
                    read_layout,
                    len(request_transfers),
                    self.num_layers,
                    {name.value: len(keys) for name, (keys, _) in batches.items()},
                )
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            if self.host_prefetch_enabled:
                for rid in request_ids or ():
                    try:
                        if self.abort_prepared_load(rid) is False:
                            raise RuntimeError(
                                f"Mooncake session cleanup failed: rid={rid}"
                            )
                    except BaseException as error:
                        self.layer_done_counter.fail(counter_index, error)
                        logger.exception("Mooncake load session cleanup failed")
                        success = False
            else:
                for keys in started:
                    if not keys:
                        continue
                    try:
                        result = self.storage.store.batch_get_session_end(keys)
                        if result not in (0, None):
                            raise RuntimeError(f"Mooncake session end failed: {result}")
                    except BaseException as error:
                        self.layer_done_counter.fail(counter_index, error)
                        logger.exception("Mooncake load session cleanup failed")
                        success = False
        return success

    def _load_layer_wise_ranges(self, counter_index: int, batches, maybe_fail) -> None:
        if not getattr(self, "read_layout_enabled", False):
            batches = {
                name: (keys, np.asarray(locations, dtype=np.int64))
                for name, (keys, locations) in batches.items()
            }
        if self.load_io_executor is not None:
            self._read_layer_groups(counter_index, batches, maybe_fail)
        else:
            for layer in range(self.num_layers):
                self._read_layer(batches, layer, maybe_fail)
                self.layer_done_counter.complete(counter_index, layer)

    def _load_with_read_layout(self, counter_index: int, batches, maybe_fail) -> None:
        self._load_layer_wise_ranges(counter_index, batches, maybe_fail)

    def _read_layer(self, batches, layer: int, maybe_fail) -> None:
        if getattr(self, "read_layout_enabled", False):
            self._read_layer_layouts(batches, layer, maybe_fail)
            return
        for name, (keys, locations) in batches.items():
            meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
            if meta is None:
                continue
            where = f"layer={layer}"
            maybe_fail(name, where)
            self._range_get(name, keys, *meta, where=where)

    def _read_layer_groups(self, counter_index: int, batches, maybe_fail) -> None:
        groups = [
            range(start, min(start + self.load_layer_group, self.num_layers))
            for start in range(0, self.num_layers, self.load_layer_group)
        ]
        futures: list[list[Future]] = []
        read_layout_enabled = getattr(self, "read_layout_enabled", False)
        try:
            for group in groups:
                group_futures = []
                futures.append(group_futures)
                where = f"layers={group.start}..{group.stop - 1}"
                for name, (keys, locations) in batches.items():
                    if read_layout_enabled:
                        group_futures.extend(
                            self._submit_layout_gets(
                                name, keys, locations, group, maybe_fail, where
                            )
                        )
                    else:
                        meta = self._group_range_meta(name, locations, group)
                        if meta is not None:
                            maybe_fail(name, where)
                            group_futures.extend(
                                self._submit_range_gets(name, keys, *meta)
                            )
            for group, group_futures in zip(groups, futures):
                for future in group_futures:
                    future.result()
                for layer in group:
                    self.layer_done_counter.complete(counter_index, layer)
        except BaseException:
            # Failure wakes consumers, which may recycle the destination rows.
            # Stop every submitted write before publishing it or ending sessions.
            pending = [future for group_futures in futures for future in group_futures]
            for future in pending:
                future.cancel()
            wait(pending)
            raise

    def _group_range_meta(self, name: PoolName, locations: np.ndarray, group: range):
        merged = None
        for layer in group:
            meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
            if meta is None:
                continue
            if merged is None:
                # Pool metadata may share read-only size/offset rows.
                # Grouping extends each row, so give it independent ownership.
                merged = tuple([list(row) for row in rows] for rows in meta)
                continue
            for merged_rows, rows in zip(merged, meta):
                for merged_row, row in zip(merged_rows, rows):
                    merged_row.extend(row)
        return merged

    def _submit_range_gets(
        self, name: PoolName, keys: list[str], ptrs, sizes, offsets
    ) -> Iterator[Future]:
        if not keys:
            return
        step = -(-len(keys) // self.load_threads)
        # Yield each future so the caller retains it even if a later submit fails.
        for start in range(0, len(keys), step):
            yield self.load_io_executor.submit(
                self._range_get,
                name,
                keys[start : start + step],
                ptrs[start : start + step],
                sizes[start : start + step],
                offsets[start : start + step],
            )

    def _range_get(
        self, name: PoolName, keys, ptrs, sizes, offsets, *, where=""
    ) -> None:
        result = self.storage.store.batch_get_into_multi_buffer_ranges(
            keys, ptrs, sizes, offsets
        )
        expected = [sum(item) for item in sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            self._report_range_read_timeout(result)
            context = f", {where}" if where else ""
            raise RuntimeError(
                f"Mooncake range get failed for pool={name}{context}: "
                f"transferred={result}, expected={expected}"
            )

    def _read_layer_layouts(self, batches, layer: int, maybe_fail) -> None:
        layouts = []
        expected_results = []
        where = f"layer={layer}"
        for name, (keys, locations) in batches.items():
            metadata = self._build_read_layout_components(name, layer)
            if metadata is None:
                continue
            maybe_fail(name, where)
            layout, expected = self._make_read_layout(name, keys, locations, *metadata)
            layouts.append(layout)
            expected_results.append(expected)
        self._read_layouts(layouts, expected_results, where)

    def _submit_layout_gets(
        self, name: PoolName, keys, locations, group: range, maybe_fail, where: str
    ) -> Iterator[Future]:
        layers = []
        for layer in group:
            metadata = self._build_read_layout_components(name, layer)
            if metadata is not None:
                layers.append(metadata)
        if not layers:
            return

        if self.pools[name].packed:
            # One key per row covers every range in the group.
            layers = [
                (
                    [component for components, _ in layers for component in components],
                    [size for _, sizes in layers for size in sizes],
                )
            ]
            keys_per_row = 1
        else:
            # Each layer keeps its per-component key mapping within the native batch.
            keys_per_row = len(layers[0][0])
            if any(len(components) != keys_per_row for components, _ in layers):
                raise ValueError(
                    f"Inconsistent Mooncake layout for pool={name}, {where}"
                )
        if len(keys) != len(locations) * keys_per_row:
            raise ValueError(
                f"Invalid Mooncake layout key count for pool={name}, {where}"
            )
        if not locations:
            return

        maybe_fail(name, where)
        step = -(-len(locations) // self.load_threads)
        for start in range(0, len(locations), step):
            stop = start + step
            shard_keys = keys[start * keys_per_row : stop * keys_per_row]
            shard_locations = locations[start:stop]
            layouts = []
            expected_results = []
            for components, sizes in layers:
                layout, expected = self._make_read_layout(
                    name, shard_keys, shard_locations, components, sizes
                )
                layouts.append(layout)
                expected_results.append(expected)
            yield self.load_io_executor.submit(
                self._read_layouts, layouts, expected_results, where
            )

    def _build_read_layout_components(self, name: PoolName, layer: int):
        items = self.pools[name].get_layer_range_components(layer)
        if not items:
            return None
        component_type = self._read_layout_types[0]
        components = [
            component_type(
                destination_base=base,
                destination_stride=stride,
                byte_count=size,
                source_offset=offset,
            )
            for base, stride, size, offset in items
        ]
        return components, [size for _, _, size, _ in items]

    def _make_read_layout(self, name: PoolName, keys, locations, components, sizes):
        _, mapping_type, layout_type = self._read_layout_types
        packed = self.pools[name].packed
        layout = layout_type(
            keys=keys,
            rows=locations,
            key_mapping=(
                mapping_type.PER_ROW if packed else mapping_type.PER_ROW_COMPONENT
            ),
            components=components,
        )
        return layout, (name, len(keys), len(locations), sizes)

    def _read_layouts(self, layouts, expected_results, where: str) -> None:
        if not layouts:
            return
        results = self.storage.store.batch_get_into_layouts(layouts)
        if not isinstance(results, (list, tuple)) or len(results) != len(layouts):
            raise RuntimeError("Mooncake layout get returned invalid layout results")
        for (name, count, row_count, sizes), transferred in zip(
            expected_results, results
        ):
            if not isinstance(transferred, (list, tuple)) or len(transferred) != count:
                self._report_range_read_timeout(*results)
                raise RuntimeError(
                    f"Mooncake layout get failed for pool={name}, {where}: "
                    f"transferred={transferred}, expected_count={count}"
                )
            expected = (
                [sum(sizes)] * count if self.pools[name].packed else sizes * row_count
            )
            actual = transferred if isinstance(transferred, list) else list(transferred)
            if actual != expected:
                self._report_range_read_timeout(*results)
                raise RuntimeError(
                    f"Mooncake layout get failed for pool={name}, {where}: "
                    f"transferred={transferred}, expected={expected}"
                )

    def _finish_prefetch_metrics(self, rids: list[str], success: bool) -> None:
        pending_load_tokens = getattr(self, "pending_load_tokens", {})
        pending_load_started = getattr(self, "pending_load_started", {})
        completed_at = time.perf_counter()
        tokens = 0
        for rid in rids:
            request_tokens = pending_load_tokens.pop(rid, 0)
            started = pending_load_started.pop(rid, completed_at)
            if request_tokens <= 0:
                continue
            self._log_l4_prefetch_metric(
                request_tokens, completed_at - started, success
            )
            tokens += request_tokens
        if not success or tokens <= 0:
            return
        recorder = getattr(
            getattr(self.storage, "store", None), "record_prefetched_tokens", None
        )
        if recorder is not None:
            try:
                recorder(tokens)
            except BaseException:
                logger.warning(
                    "Failed to record Mooncake prefetched token metric.",
                    exc_info=True,
                )

    def _log_l4_prefetch_metric(
        self, tokens: int, duration: float, success: bool
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None or tokens <= 0:
            return
        try:
            collector.log_l4_prefetch("mooncake", tokens, duration, success)
        except BaseException:
            logger.warning(
                "Failed to record SGLang direct-storage prefetch metrics.",
                exc_info=True,
            )

    def _load_page_wise_with_read_layout(self, batches, maybe_fail) -> None:
        from mooncake.store import ReadComponent, ReadKeyMapping, ReadLayout

        layouts = []
        expected = []
        for name, (keys, locations) in batches.items():
            pool = self.pools[name]
            # Non-packed keys are row-major, one object per physical component.
            object_count = 1 if pool.packed else len(pool.buffer_meta)
            if len(keys) != len(locations) * object_count:
                raise ValueError(f"Mooncake pool={name} page-wise key/row mismatch")
            object_items = [[] for _ in range(object_count)]
            for layer in range(self.num_layers):
                items = pool.get_layer_range_components(layer)
                if not items:
                    continue
                if len(items) % object_count:
                    raise ValueError(f"Mooncake pool={name} component count mismatch")
                width = len(items) // object_count
                for index in range(object_count):
                    object_items[index].extend(
                        items[index * width : (index + 1) * width]
                    )
            for index, items in enumerate(object_items):
                if not items:
                    continue
                object_keys = keys[index::object_count]
                layouts.append(
                    ReadLayout(
                        keys=object_keys,
                        rows=locations,
                        key_mapping=ReadKeyMapping.PER_ROW,
                        components=[
                            ReadComponent(
                                destination_base=base,
                                destination_stride=stride,
                                byte_count=size,
                                source_offset=offset,
                            )
                            for base, stride, size, offset in items
                        ],
                    )
                )
                expected.append([sum(item[2] for item in items)] * len(object_keys))
        maybe_fail("aggregated", "complete_page")
        if layouts:
            result = self.storage.store.batch_get_into_layouts(layouts)
            if result is None or list(map(list, result)) != expected:
                if result is not None:
                    self._report_range_read_timeout(*result)
                raise RuntimeError(
                    "Mooncake page-wise layout get failed: "
                    f"transferred={result}, expected={expected}"
                )

    def _load_page_wise_ranges(self, counter_index: int, batches, maybe_fail) -> None:
        """Load all layer ranges for each page before exposing the data."""
        all_keys: list[str] = []
        all_ptrs: list[list[int]] = []
        all_sizes: list[list[int]] = []
        all_offsets: list[list[int]] = []
        for name, (keys, locations) in batches.items():
            ptrs: list[list[int]] = [[] for _ in keys]
            sizes: list[list[int]] = [[] for _ in keys]
            offsets: list[list[int]] = [[] for _ in keys]

            for layer in range(self.num_layers):
                meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
                if meta is None:
                    continue
                layer_ptrs, layer_sizes, layer_offsets = meta
                if not (
                    len(layer_ptrs)
                    == len(layer_sizes)
                    == len(layer_offsets)
                    == len(keys)
                ):
                    raise ValueError(
                        f"Mooncake pool={name} layer={layer} produced "
                        f"{len(layer_ptrs)} range entries for {len(keys)} keys."
                    )
                for index in range(len(keys)):
                    ptrs[index].extend(layer_ptrs[index])
                    sizes[index].extend(layer_sizes[index])
                    offsets[index].extend(layer_offsets[index])

            all_keys.extend(keys)
            all_ptrs.extend(ptrs)
            all_sizes.extend(sizes)
            all_offsets.extend(offsets)

        lengths = {
            "keys": len(all_keys),
            "ptrs": len(all_ptrs),
            "sizes": len(all_sizes),
            "offsets": len(all_offsets),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Mooncake page-wise aggregated metadata mismatch: {lengths}."
            )

        # Mooncake's range API is key-major and does not take a pool argument,
        # so differently suffixed physical-pool objects can share one call.
        maybe_fail("aggregated", "complete_page")
        result = self.storage.store.batch_get_into_multi_buffer_ranges(
            all_keys, all_ptrs, all_sizes, all_offsets
        )
        expected = [sum(item) for item in all_sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            self._report_range_read_timeout(result)
            pool_counts = {str(name): len(keys) for name, (keys, _) in batches.items()}
            raise RuntimeError(
                "Mooncake aggregated range get failed for "
                f"pools={pool_counts}, complete_page: transferred={result}, "
                f"expected={expected}"
            )

    def offload(
        self, transfers: list[PoolTransfer], req: Req | None = None
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        if getattr(self, "grouped_storage", False):
            self._validate_grouped_transfers(expanded, complete=True)
        self.freeze_gc_once()
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready_event = device_module.Event()
        ready_event.record()
        self.offload_queue.put((expanded, tokens, time.perf_counter(), ready_event))
        return True

    def offload_thread_func(self) -> None:
        while True:
            task = self.offload_queue.get()
            metric_recorded = False
            try:
                if task is None:
                    return
                expanded, tokens, started, ready_event = task
                ready_event.synchronize()
                if getattr(self, "grouped_storage", False):
                    success = self._offload_grouped(expanded)
                else:
                    results = self.storage.batch_set_v2(expanded)
                    success = all(
                        all(pool_results) for pool_results in results.values()
                    )
                self._log_l4_backup_metric(
                    tokens, time.perf_counter() - started, success
                )
                metric_recorded = True
                if success:
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                if task is not None and not metric_recorded:
                    _, tokens, started, _ = task
                    self._log_l4_backup_metric(
                        tokens, time.perf_counter() - started, False
                    )
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def _log_l4_backup_metric(
        self, tokens: int, duration: float, success: bool
    ) -> None:
        collector = getattr(self, "storage_metrics_collector", None)
        if collector is None:
            return
        try:
            # This branch intentionally does not guess DFS versus local disk.
            # Its Mooncake configuration owns that routing decision.
            collector.log_l4_backup("mooncake", tokens, duration, success)
        except BaseException:
            logger.warning(
                "Failed to record SGLang L4 backup metrics.",
                exc_info=True,
            )

    def _validate_grouped_transfers(self, transfers, *, complete=False):
        for transfer in transfers:
            if (
                transfer.name not in self.pools
                or transfer.storage_refs is None
                or len(transfer.keys) != len(transfer.storage_refs)
                or transfer.hit_policy.value != "all_pages"
            ):
                raise ValueError("Invalid grouped transfer mapping.")
            group_storage_refs(transfer.storage_refs, complete=complete)
            if any(
                ref.pages_per_object != self.storage_page_size // self.page_size
                for ref in transfer.storage_refs
            ):
                raise ValueError(
                    "Storage references disagree with the configured object size."
                )
            if transfer.host_indices is not None:
                if len(transfer.host_indices) != len(transfer.keys) * self.page_size:
                    raise ValueError("Grouped transfer index count differs.")
        if complete and transfers:
            if any(t.storage_refs != transfers[0].storage_refs for t in transfers[1:]):
                raise ValueError("DSA write pools disagree on storage groups.")

    def _storage_object_keys(self, keys, transfer):
        objects, multiplier = self.storage._get_hybrid_page_component_keys(
            keys, transfer
        )
        if multiplier != 1:
            raise ValueError("Grouped DSA pools require one object per group.")
        return self.storage._tag_keys(objects)

    def _lookup_grouped(self, transfers):
        self._validate_grouped_transfers(transfers)
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        count = len(kv.keys)
        page_exists = [True] * count
        for transfer in transfers:
            if transfer.storage_refs != kv.storage_refs:
                raise ValueError("DSA pools disagree on logical storage groups.")
            groups = group_storage_refs(transfer.storage_refs)
            keys = self._storage_object_keys([key for key, _ in groups], transfer)
            # Preserve the cold-prefix fast path: probe the first object before
            # issuing metadata RPCs for the rest of a million-token request.
            states = self.storage._prefix_component_exists(keys, 1, len(keys))
            if len(states) != len(keys):
                raise RuntimeError("Mooncake returned a short existence response.")
            for (_, positions), state in zip(groups, states):
                for index in positions:
                    page_exists[index] &= state == 1
        self.stats["lookup"] += 1
        # Only complete absolute group endpoints are advertised. Relative to a
        # 64-token GPU prefix, a valid hit can still be an odd number of pages.
        restorable = []
        for index, exists in enumerate(page_exists):
            if not exists:
                break
            if (
                kv.storage_refs[index].half
                == self.storage_page_size // self.page_size - 1
            ):
                restorable.append(index + 1)
        return restorable

    def _offload_grouped(self, transfers):
        self._validate_grouped_transfers(transfers, complete=True)
        plans = []
        # Validate every pool before issuing any writes.
        for transfer in transfers:
            groups = group_storage_refs(transfer.storage_refs, complete=True)
            hashes = [key for key, _ in groups]
            keys = self._storage_object_keys(hashes, transfer)
            ptrs, sizes = self.pools[transfer.name].get_grouped_page_buffer_meta(
                transfer.host_indices, transfer.storage_refs
            )
            plans.append((hashes, keys, ptrs, sizes))
        success = True
        for hashes, keys, ptrs, sizes in plans:
            for start in range(0, len(keys), STORAGE_BATCH_SIZE):
                end = start + STORAGE_BATCH_SIZE
                batch = keys[start:end]
                states = self.storage._batch_exist(batch)
                if len(states) != len(batch):
                    raise RuntimeError("Mooncake returned a short existence response.")
                missing = [
                    start + index for index, state in enumerate(states) if state != 1
                ]
                if not missing:
                    continue  # Still exactly one task ACK, even without I/O.
                ids = None
                if self.storage._can_use_group_semantics():
                    ids = self.storage._expand_group_ids(
                        self.storage._tag_keys([hashes[index] for index in missing]), 1
                    )
                results = self.storage._put_batch_zero_copy_impl(
                    [keys[index] for index in missing],
                    [ptrs[index] for index in missing],
                    [sizes[index] for index in missing],
                    ids,
                )
                if (
                    results is None
                    or isinstance(results, int)
                    or len(results) != len(missing)
                ):
                    raise RuntimeError(
                        "Mooncake returned a short grouped PUT response."
                    )
                success &= all(result == 0 for result in results)
                emit(
                    self,
                    "put",
                    pool_keys=len(missing),
                    bytes=sum(sum(sizes[i]) for i in missing),
                    successes=sum(r == 0 for r in results),
                    failed=sum(r != 0 for r in results),
                    max_object_bytes=max(sum(sizes[i]) for i in missing),
                )
        return bool(success)

    def _prepare_grouped_read_batches(self, request_transfers):
        # Deduplicate sessions by object, retaining every GPU destination.
        batches = {}
        for transfers in request_transfers:
            self._validate_grouped_transfers(transfers)
            for transfer in transfers:
                rows = self.pools[transfer.name].prepare_locations(
                    transfer.host_indices
                )
                if len(rows) != len(transfer.storage_refs):
                    raise ValueError("Grouped load locations differ from references.")
                objects = batches.setdefault(transfer.name, {})
                for ref, row in zip(transfer.storage_refs, rows):
                    objects.setdefault(ref.key, []).append((row, ref.half))
        return {
            name: (
                self._storage_object_keys(list(objects), PoolTransfer(name=name)),
                list(objects.values()),
            )
            for name, objects in batches.items()
        }

    def _load_grouped_layer_wise(self, counter_index, request_transfers):
        started = []
        success = False
        maybe_fail = arm_load_failure_injection(self.tp_rank)
        try:
            prepared = self._prepare_grouped_read_batches(request_transfers)
            for keys, _ in prepared.values():
                if self.host_prefetch_enabled:
                    continue  # The request owns the borrowed object sessions.
                # Retain every successful session even if a sibling key fails.
                results = self.storage.store.batch_get_session_start(keys)
                if results is None or isinstance(results, int):
                    raise RuntimeError("Invalid Mooncake GET session response.")
                opened = [key for key, result in zip(keys, results) if result == 0]
                if opened:
                    started.append(opened)
                if len(results) != len(keys) or len(opened) != len(keys):
                    raise RuntimeError("Mooncake grouped GET session start failed.")
            if getattr(self, "read_layout_enabled", False):
                self._load_grouped_read_layout(counter_index, prepared, maybe_fail)
            else:
                for layer in range(self.num_layers):
                    for name, (keys, groups) in prepared.items():
                        meta = self.pools[name].get_grouped_layer_range_meta(
                            groups, layer, self.storage_page_size // self.page_size
                        )
                        if meta is None:
                            continue
                        ptrs, sizes, offsets = meta
                        maybe_fail(name, f"layer={layer}")
                        results = self.storage.store.batch_get_into_multi_buffer_ranges(
                            keys, ptrs, sizes, offsets
                        )
                        if (
                            results is None
                            or isinstance(results, int)
                            or list(results) != [sum(s) for s in sizes]
                        ):
                            self._report_range_read_timeout(results)
                            raise RuntimeError(
                                f"Mooncake grouped range GET failed: {name}, {layer}."
                            )
                    self.layer_done_counter.complete(counter_index, layer)
            success = True
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake grouped layer-wise load failed")
        finally:
            for keys in started:
                try:
                    result = self.storage.store.batch_get_session_end(keys)
                    if result not in (0, None):
                        raise RuntimeError(f"Mooncake session end failed: {result}")
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake grouped session cleanup failed")
                    success = False
        emit(self, "load_finished", success=success, grouped=True)
        return success

    def _build_grouped_read_layouts(self, prepared, layers, maybe_fail):
        """Restore grouped subpages with native strided layouts.

        A ReadLayout component has one source offset for every row. Grouped
        objects can request different halves of the same object, so split the
        rows by half while preserving duplicate keys and destination rows.
        """
        component_type = self._read_layout_types[0]
        layouts = []
        expected = []
        for name, (keys, groups) in prepared.items():
            pool = self.pools[name]
            items = [
                item
                for layer in layers
                for item in pool.get_layer_range_components(layer) or ()
            ]
            if not items:
                continue
            page_bytes = sum(
                size for component in pool.buffer_meta for _, _, size in component
            )
            by_half: dict[int, list[tuple[str, int]]] = {}
            for key, group in zip(keys, groups, strict=True):
                for row, half in group:
                    if not 0 <= half < self.storage_page_size // self.page_size:
                        raise ValueError("Invalid storage page offset.")
                    by_half.setdefault(half, []).append((key, row))
            maybe_fail(name, f"layers={layers.start}..{layers.stop - 1}")
            for half, entries in by_half.items():
                components = [
                    component_type(
                        destination_base=base,
                        destination_stride=stride,
                        byte_count=size,
                        source_offset=offset + half * page_bytes,
                    )
                    for base, stride, size, offset in items
                ]
                layout, result = self._make_read_layout(
                    name,
                    [key for key, _ in entries],
                    [row for _, row in entries],
                    components,
                    [size for _, _, size, _ in items],
                )
                layouts.append(layout)
                expected.append(result)
        return layouts, expected

    def _load_grouped_read_layout(self, counter_index, prepared, maybe_fail) -> None:
        session_keys = list(
            dict.fromkeys(key for keys, _ in prepared.values() for key in keys)
        )
        page_wise = self.enable_page_wise_load
        all_memory = getattr(self.storage.store, "all_get_sessions_memory", None)
        if page_wise and callable(all_memory):
            try:
                page_wise = not all_memory(session_keys)
            except Exception:
                logger.warning(
                    "Mooncake session source inspection failed; treating sources as unknown",
                    exc_info=True,
                )
        if page_wise:
            layouts, expected = self._build_grouped_read_layouts(
                prepared, range(self.num_layers), maybe_fail
            )
            self._read_layouts(layouts, expected, "complete_page")
            for layer in range(self.num_layers):
                self.layer_done_counter.complete(counter_index, layer)
            return

        executor = self.load_io_executor
        layer_groups = [
            range(start, min(start + self.load_layer_group, self.num_layers))
            for start in range(0, self.num_layers, self.load_layer_group)
        ]
        futures = []
        try:
            for layers in layer_groups:
                group_futures = []
                futures.append(group_futures)
                layouts, expected = self._build_grouped_read_layouts(
                    prepared, layers, maybe_fail
                )
                if executor is None:
                    self._read_layouts(
                        layouts, expected, f"layers={layers.start}..{layers.stop - 1}"
                    )
                    for layer in layers:
                        self.layer_done_counter.complete(counter_index, layer)
                    continue
                for layout, (name, _, _, sizes) in zip(layouts, expected):
                    step = max(1, -(-len(layout.rows) // self.load_threads))
                    for start in range(0, len(layout.rows), step):
                        shard, result = self._make_read_layout(
                            name,
                            layout.keys[start : start + step],
                            layout.rows[start : start + step],
                            layout.components,
                            sizes,
                        )
                        group_futures.append(
                            executor.submit(
                                self._read_layouts,
                                [shard],
                                [result],
                                f"layers={layers.start}..{layers.stop - 1}",
                            )
                        )
            if executor is not None:
                for layers, group_futures in zip(layer_groups, futures):
                    for future in group_futures:
                        future.result()
                    for layer in layers:
                        self.layer_done_counter.complete(counter_index, layer)
        except BaseException:
            pending = [future for group in futures for future in group]
            for future in pending:
                future.cancel()
            wait(pending)
            raise

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        if self.host_prefetch_threads:
            with self.host_prefetch_lock:
                for entry in self.host_prefetch_entries.values():
                    entry["cancelled"] = True
            self.host_prefetch_queue.join()
            for rid in list(self.pending_loads):
                self.abort_prepared_load(rid)
        self.pending_loads.clear()
        getattr(self, "pending_load_tokens", {}).clear()
        getattr(self, "pending_load_started", {}).clear()
        self.load_queue.join()
        self.offload_queue.join()
        if self.host_prefetch_threads:
            for rid in list(self.prepared_load_sessions):
                self.abort_prepared_load(rid)
            with self.host_prefetch_lock:
                self.host_prefetch_entries.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        while True:
            try:
                self.completed_loads.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        self.load_queue.put(None)
        self.offload_queue.put(None)
        for _ in self.host_prefetch_threads:
            self.host_prefetch_queue.put(None)
        self.load_thread.join()
        self.offload_thread.join()
        for thread in self.host_prefetch_threads:
            thread.join()
        if self.load_io_executor is not None:
            self.load_io_executor.shutdown()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        self.storage.close()
