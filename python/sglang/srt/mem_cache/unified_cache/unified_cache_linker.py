"""Direct L3 support for :class:`UnifiedRadixCache`.

Links the cache's device pools straight to an external KV store, with no host
tier in between. The transport contract and tree-side wrapper live here, while
each backend owns its device-pool layout and physical I/O.

* :class:`UnifiedCacheLinker` -- the transport interface a backend implements.
* :class:`UnifiedCacheLinkerWrapper` -- the tree-side flow that drives it. The
  cache owns one as a plain attribute, keeping the whole external-cache path out
  of the main tree file.

The tree only needs a handful of guarded hooks:

* ``match_prefix``      -> :meth:`UnifiedCacheLinkerWrapper.match`
* ``init_load_back``    -> :meth:`UnifiedCacheLinkerWrapper.load_back`
* ``BackupKV`` actions  -> :meth:`UnifiedCacheLinkerWrapper.offload_nodes`

"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from hashlib import blake2b
from typing import TYPE_CHECKING, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.session.streaming_session import _VirtualNode
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


logger = logging.getLogger(__name__)


class ExternalLinkerLoadError(RuntimeError):
    """A recoverable external-cache load failure for the current batch."""


class PrefetchContext(msgspec.Struct, frozen=True, kw_only=True):
    """Snapshot of the CPU request metadata for an asynchronous lookup."""

    request: CacheRequestHandle
    token_ids: bytes
    local_hit_tokens: int
    max_restore_tokens: int
    page_size: int
    extra_key: Optional[str] = None
    cache_salt: Optional[str] = None
    is_bigram: bool = False
    features: frozenset[str] = frozenset()


class UnifiedCacheLinker(ABC):
    """External KV store reached directly from the device pools."""

    layer_done_counter: object
    pools: dict[PoolName, object]
    load_mode = "layer_wise"
    prefetch_policy = "timeout"
    prefetch_async_lookup = False
    # Opt in to the request-aware API in device prefetch mode.
    request_prefetch = False
    # The stream the forward writes the device pools on; None when the current
    # stream is the pages' only writer.
    forward_stream: Optional[torch.cuda.Stream] = None

    def record_offload_ready(self) -> list[torch.cuda.Event]:
        """Record the events an offload waits on before it reads device pages.

        The current stream has computed which pages to offload, and the forward
        stream may still be writing them: prefill read-done lets the scheduler's
        stream run ahead of the forward that fills a stashed chunk.
        """
        device_module = get_device_module()
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            kv_written = device_module.Event()
            kv_written.record(self.forward_stream)
            events.append(kv_written)
        return events

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]] | None:
        """Default to synchronous lookup for existing dynamic linkers."""
        future: Future[list[int]] = Future()
        future.set_result(self.lookup(rid, transfers))
        return future

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Load all layers. Completion means the device writes have stopped."""
        return None

    def submit_prefetch_lookup(
        self, context: PrefetchContext, transfers: list[PoolTransfer]
    ) -> Future[list[int]] | None:
        """Submit a nonblocking lookup before any device slots are allocated.

        Returning a future transfers ownership to the wrapper, which calls
        release_prefetch_request once the lookup and any load have stopped.
        Raising or returning None declines the lookup without reserving state.
        """
        raise NotImplementedError

    def prefetch_request(
        self, request: CacheRequestHandle, transfers: list[PoolTransfer]
    ) -> Future[bool] | None:
        """Load the pages selected by this request's lookup.

        The future completes after all device writes stop. Raising or returning
        None means no device write was accepted.
        """
        raise NotImplementedError

    def cancel_prefetch_request(self, request: CacheRequestHandle) -> None:
        """Signal cancellation without waiting for the lookup or load."""

    def release_prefetch_request(self, request: CacheRequestHandle) -> None:
        """Release lookup state after the accepted operation has quiesced."""

    def poll_prefetch(self) -> None:
        """Make bounded scheduler-thread progress without waiting for RPCs or CUDA."""

    @abstractmethod
    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable.

        A length is included only when *all* pools satisfy their hit policy at
        that exact boundary (contiguous prefix pools, plus each trailing-window
        pool's window ending there). Trailing-window state (SWA / compress
        state) only exists at offloaded node boundaries, so the set is sparse
        and generally non-contiguous -- returning just the local maximum would
        let the tree pick a length that is invalid on another rank.

        Local to this rank; the tree intersects the sets across ranks.
        """

    @abstractmethod
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Queue a load into the given device indices.

        The transfer is executed by the next ``start_layer_wise_loading`` call,
        not here.
        """

    def waiting_queue_prefetch_enabled(self) -> bool:
        """Whether waiting-queue host prefetch is enabled on every rank."""
        return False

    def get_local_dfs_health_policy(self) -> tuple[bool, bool] | None:
        """Return a rank-local DFS policy candidate, if the backend has one."""
        return None

    def apply_dfs_health_policy(self, allow_read: bool, allow_write: bool) -> None:
        """Apply a cross-rank DFS policy, if the backend supports it."""

    def disable_waiting_queue_prefetch(self) -> None:
        """Turn waiting-queue host prefetch off before any job is submitted."""

    def prepare_load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Prepare a normal load while it can still degrade to a cache miss."""
        return False

    def submit_host_prefetch(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> bool:
        """Queue a request-scoped host prefetch without allocating device pages."""
        return False

    def get_host_prefetch_status(self, rid: str) -> str | None:
        """Return the backend host-prefetch state, or ``None`` if absent."""
        return None

    def revalidate_host_prefetch(self, rid: str) -> bool:
        """Refresh the prepared session without copying into device memory."""
        return False

    def revalidate_no_prefetch_needed(self, rid: str) -> bool:
        """Check that a prefetch finished without DFS reads is still loadable."""
        return False

    def claim_ready_host_prefetch(self, rid: str) -> bool:
        """Transfer a READY speculative session to the normal load path."""
        return False

    def cancel_host_prefetch(self, rid: str) -> None:
        """Cancel or retire a request-scoped host prefetch."""

    def abort_prepared_load(self, rid: str) -> None:
        """Release a session claimed by the normal load path."""

    @abstractmethod
    def start_layer_wise_loading(self) -> int:
        """Start queued loads and return the layer-counter consumer index."""

    @abstractmethod
    def wait_for_pending_loads(self) -> None:
        """Wait for loads already issued to the backend worker to finish.

        Loads still waiting for ``start_layer_wise_loading`` are not included.
        """

    @abstractmethod
    def cancel_queued_load(self, rid: str) -> bool:
        """Cancel a load that has not started yet."""

    @abstractmethod
    def num_completed_loads(self) -> int:
        """Return the number of completed load batches waiting to be consumed."""

    @abstractmethod
    def pop_completed_load(self) -> tuple[list[str], bool]:
        """Consume the oldest completed load batch.

        Returns its request IDs and whether every transfer in it landed. A
        failed batch must still be reported here, not raised, so the tree can
        release the locks it pinned and abort the requests that were reading
        it. Failure is per batch, not per request: the plans are merged, so
        one bad key costs every request in the batch its hit.
        """

    @abstractmethod
    def offload(self, transfers: list[PoolTransfer]) -> bool:
        """Queue every transfer for atomic persistence."""

    @abstractmethod
    def num_completed_offloads(self) -> int:
        """Return the number of completed offloads waiting to be consumed."""

    @abstractmethod
    def pop_completed_offload(self) -> bool:
        """Consume the oldest completed offload and return its result."""

    @abstractmethod
    def reset(self) -> None:
        """Quiesce all transfers and reset backend state before returning."""

    @abstractmethod
    def close(self) -> None:
        """Quiesce all transfers and release backend resources."""


class ExternalCacheHitMarker(NamedTuple):
    """What ``match`` found in the external store, consumed by ``load_back``.

    ``prefix_key`` covers the device-cached prefix plus the restorable tail, so
    it is what gets inserted once the tail lands. ``tail_hashes`` are the
    per-page storage hashes of that tail alone, starting at ``device_hit_len``.
    """

    prefix_key: RadixKey
    tail_hashes: list[str]
    device_hit_len: int


class PreparedHostPrefetch(NamedTuple):
    """Immutable request-local work for the scheduler's background prefetch round."""

    rid: str
    locally_eligible: bool
    transfers: tuple[PoolTransfer, ...]
    cache_linker: UnifiedCacheLinker
    cancelled: threading.Event
    bootstrap_room: int | None = None


class _HostPrefetchLookup(NamedTuple):
    candidate: ExternalCacheHitMarker
    future: Future[list[int]] | None
    digest: int
    bootstrap_room: int | None


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]


@dataclass
class _DevicePrefetch:
    key: RadixKey
    hashes: list[str]
    start: int
    anchor: NodeId
    lock: DecLockRefParams
    req: Req
    timeout_s: float
    lookup: Future[list[int]] | None = None
    load: Future[bool] | None = None
    transfers: list[tuple[TreeComponent, PoolTransfer]] = field(default_factory=list)
    wait_started: float | None = None
    discard: bool = False
    backend_owned: bool = False


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    load_mode = "layer_wise"

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
    ):
        self.cache = cache
        self.cache_linker = cache_linker
        self.load_mode = getattr(cache_linker, "load_mode", "layer_wise")
        self.request_prefetch = (
            self.load_mode == "prefetch"
            and getattr(cache_linker, "request_prefetch", False) is True
        )
        self.prefetch_async_lookup = self.request_prefetch or (
            getattr(cache_linker, "prefetch_async_lookup", False) is True
        )
        self.device_prefetches: dict[CacheRequestHandle, _DevicePrefetch] = {}
        self.prefetch_holds: dict[
            CacheRequestHandle, tuple[NodeId, DecLockRefParams]
        ] = {}
        self._waiting_queue_prefetch_enabled = (
            cache_linker.waiting_queue_prefetch_enabled()
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        self.pending_host_lookups: dict[str, _HostPrefetchLookup] = {}
        self.host_lookup_results: dict[str, tuple[ExternalCacheHitMarker, int]] = {}
        # Waiting-queue prefetches retain the original hit until admission can
        # rematch it. The backend owns the private session and readiness state.
        self.host_prefetch_hits: dict[str, ExternalCacheHitMarker] | None = (
            {} if self._waiting_queue_prefetch_enabled else None
        )
        # Submission work is prepared and committed only by the scheduler
        # thread. The background worker receives a snapshot and never touches
        # this dict or the cache tree.
        self.pending_host_prefetch_submissions: (
            dict[str, tuple[PreparedHostPrefetch, ExternalCacheHitMarker]] | None
        ) = {} if self._waiting_queue_prefetch_enabled else None
        # Loads in flight, each pinning its inserted endpoint until DMA
        # completes. The anchor is the request's node before the load, so a
        # failed load can walk back exactly the chain it published. Under PP
        # nothing is inserted, so endpoint and anchor are both req.last_node
        # and the loaded slots stay request-owned until the normal
        # post-prefill insert.
        self.pending_loads: dict[str, tuple[NodeId, DecLockRefParams, NodeId]] = {}
        # rid -> the chain a failed load published for it, endpoint-first.
        # The nodes hold no valid KV and are already cut out of the tree; the
        # cache frees them in that request's own cache_finished_req, which is
        # where its lock on them goes.
        self.failed_chains: dict[str, list[NodeId]] = {}
        # Load batches popped by take_completed_loads and awaiting the reduced
        # verdict in commit_completed_loads.
        self.taken_loads: list[tuple[list[str], bool]] = []
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []

        cache.tree_core.enable_external_cache_linker = True
        cache.write_through_threshold = 1

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers

    def waiting_queue_prefetch_enabled(self) -> bool:
        return self._waiting_queue_prefetch_enabled

    def get_local_dfs_health_policy(self) -> tuple[bool, bool] | None:
        linker = getattr(self, "cache_linker", None)
        getter = getattr(linker, "get_local_dfs_health_policy", None)
        return getter() if callable(getter) else None

    def apply_dfs_health_policy(self, allow_read: bool, allow_write: bool) -> None:
        linker = getattr(self, "cache_linker", None)
        apply_policy = getattr(linker, "apply_dfs_health_policy", None)
        if callable(apply_policy):
            apply_policy(allow_read, allow_write)

    def disable_waiting_queue_prefetch(self) -> None:
        self._waiting_queue_prefetch_enabled = False
        self.cache_linker.disable_waiting_queue_prefetch()

    def get_host_prefetch_admission_state(self, rid: str) -> str:
        if not self._waiting_queue_prefetch_enabled:
            return "not_tracked"
        if (
            rid in getattr(self, "pending_host_lookups", ())
            or rid in self.pending_host_prefetch_submissions
        ):
            return "pending"
        tracked = rid in self.host_prefetch_hits
        status = self.cache_linker.get_host_prefetch_status(rid)
        if status in {"queued", "preparing", "reading"}:
            return "pending"
        if tracked and status == "dfs_prefetched":
            return "dfs_prefetched"
        if tracked and status == "no_prefetch_needed":
            return "no_prefetch_needed"
        if not tracked and status is None:
            return "not_tracked"
        return "terminal"

    def cancel_waiting_queue_prefetch(self, rid: str) -> None:
        self.hit_markers.pop(rid, None)
        if not self._waiting_queue_prefetch_enabled:
            return
        lookups = getattr(self, "pending_host_lookups", None)
        if lookups:
            lookup = lookups.pop(rid, None)
            if lookup is not None and lookup.future is not None:
                lookup.future.cancel()
        tracked = self.host_prefetch_hits.pop(rid, None) is not None
        pending = self.pending_host_prefetch_submissions.pop(rid, None)
        if pending is not None:
            pending[0].cancelled.set()
        if tracked or pending is not None:
            self.cache_linker.cancel_host_prefetch(rid)

    def _clear_host_lookups(self) -> None:
        for lookup in self.pending_host_lookups.values():
            if lookup.future is not None:
                lookup.future.cancel()
        self.pending_host_lookups.clear()
        self.host_lookup_results.clear()

    def release_host_lookup_result(self, rid: str) -> None:
        """Drop the rematch snapshot once the request leaves the waiting queue."""
        snapshots = getattr(self, "host_lookup_results", None)
        if snapshots:
            snapshots.pop(rid, None)

    def _same_host_lookup(
        self,
        candidate: ExternalCacheHitMarker,
        key: RadixKey,
        start: int,
        hashes: list[str],
    ) -> bool:
        previous = candidate.prefix_key
        current = key[: start + len(hashes) * self.cache.page_size]
        return (
            candidate.device_hit_len == start
            and candidate.tail_hashes == hashes
            and previous.extra_key == current.extra_key
            and previous.cache_salt == current.cache_salt
            and previous.is_bigram == current.is_bigram
            and previous.raw_token_ids() == current.raw_token_ids()
        )

    def _submit_host_lookup(
        self, req: Req, candidate: ExternalCacheHitMarker, transfers: list[PoolTransfer]
    ) -> None:
        rid = req.rid
        if (
            rid in self.pending_host_lookups
            or rid in self.pending_host_prefetch_submissions
        ):
            return
        self.host_lookup_results.pop(rid, None)
        try:
            future = self.cache_linker.submit_lookup(rid, transfers)
        except Exception:
            logger.warning(
                "Mooncake Host prefetch lookup submission failed", exc_info=True
            )
            future = None
        plan = candidate.prefix_key
        digest_data = (
            rid,
            candidate.device_hit_len,
            candidate.tail_hashes,
            plan.extra_key,
            plan.cache_salt,
            plan.is_bigram,
        )
        digest = int.from_bytes(
            blake2b(repr(digest_data).encode(), digest_size=8).digest(), "big"
        ) >> 1
        self.pending_host_lookups[rid] = _HostPrefetchLookup(
            candidate, future, digest, req.bootstrap_room
        )

    def poll_host_prefetch_lookups(
        self, rids: Sequence[str], waiting_rids: set[str]
    ) -> list[PreparedHostPrefetch]:
        # Agree on presence, readiness and the lookup plan before intersecting
        # prefix hits. The latter reduction can have a different size per plan.
        rows = []
        for rid in rids:
            lookup = self.pending_host_lookups.get(rid)
            lookup_state = (
                (
                    1,
                    -1,
                    int(lookup.future is None or lookup.future.done()),
                    int(lookup.future is not None),
                    lookup.digest,
                    -lookup.digest,
                )
                if lookup is not None
                else (0, 0, 0, 0, 0, 0)
            )
            rows.append((*lookup_state, -int(rid in waiting_rids)))
        states = torch.tensor(rows, dtype=torch.int64)
        self.cache._all_reduce_attn_groups(states, torch.distributed.ReduceOp.MIN)
        jobs = []
        for rid, state in zip(rids, states.tolist()):
            (
                present,
                neg_any_present,
                ready,
                accepted,
                digest,
                neg_digest,
                neg_waiting,
            ) = state
            if not neg_any_present:
                continue
            if not present and not neg_waiting:
                # Give bootstrap/ingress on other ranks a chance to submit.
                continue
            if not present or digest != -neg_digest:
                self.cancel_waiting_queue_prefetch(rid)
                continue
            if not ready:
                continue
            candidate, future, _, bootstrap_room = self.pending_host_lookups.pop(rid)
            if not accepted:
                # Fall back to the regular match if a rank could not submit.
                continue
            assert future is not None
            try:
                restorable = future.result()
            except Exception:
                logger.warning("Mooncake Host prefetch lookup failed", exc_info=True)
                restorable = []
            pages = self._sync_restorable_prefix(
                restorable, num_pages=len(candidate.tail_hashes), device_hit_pages=0
            )
            self.host_lookup_results[rid] = (candidate, pages)
            if pages:
                end = candidate.device_hit_len + pages * self.cache.page_size
                hit = candidate._replace(
                    tail_hashes=candidate.tail_hashes[:pages],
                    prefix_key=candidate.prefix_key[:end],
                )
                jobs.append(self._prepare_host_prefetch(rid, hit, bootstrap_room))
        return jobs

    def prepare_host_prefetch(self, req: Req) -> PreparedHostPrefetch:
        """Build a request-local snapshot without issuing any collectives."""
        return self._prepare_host_prefetch(req.rid, self.hit_markers.get(req.rid))

    def _prepare_host_prefetch(
        self,
        rid: str,
        hit: ExternalCacheHitMarker | None,
        bootstrap_room: int | None = None,
    ) -> PreparedHostPrefetch:
        transfers = []
        locally_eligible = hit is not None
        if hit is not None:
            try:
                for component in self.cache._components_tuple:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOOKUP, None, hit.tail_hashes
                    )
                    if transfer is None:
                        locally_eligible = False
                        break
                    # LOOKUP transfers are CPU metadata only. Copy their
                    # mutable key lists so the worker owns its snapshot.
                    transfers.append(
                        PoolTransfer(
                            name=transfer.name,
                            host_indices=transfer.host_indices,
                            device_indices=transfer.device_indices,
                            keys=(list(transfer.keys) if transfer.keys is not None else None),
                            hit_policy=transfer.hit_policy,
                            nodes_to_load=transfer.nodes_to_load,
                            indices_from_pool=transfer.indices_from_pool,
                        )
                    )
            except Exception:
                locally_eligible = False

        job = PreparedHostPrefetch(
            rid=rid,
            locally_eligible=locally_eligible,
            transfers=tuple(transfers),
            cache_linker=self.cache_linker,
            cancelled=threading.Event(),
            bootstrap_room=bootstrap_room,
        )
        if hit is not None:
            self.pending_host_prefetch_submissions[rid] = (job, hit)
        return job

    def complete_host_prefetch_submission(
        self, job: PreparedHostPrefetch, submitted: bool
    ) -> bool:
        """Commit a background result if this is still the live request."""
        pending = self.pending_host_prefetch_submissions.get(job.rid)
        if pending is None or pending[0] is not job:
            if submitted:
                job.cache_linker.cancel_host_prefetch(job.rid)
            return False

        del self.pending_host_prefetch_submissions[job.rid]
        hit = pending[1]
        if submitted and not job.cancelled.is_set():
            self.host_prefetch_hits[job.rid] = hit
            return True
        if submitted:
            job.cache_linker.cancel_host_prefetch(job.rid)
        return False

    def prefetch_to_host(self, req: Req) -> bool:
        if not self._waiting_queue_prefetch_enabled:
            return False
        hit = self.hit_markers.get(req.rid)
        transfers = []
        locally_eligible = hit is not None
        if hit is not None:
            try:
                for component in self.cache._components_tuple:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOOKUP, None, hit.tail_hashes
                    )
                    if transfer is None:
                        locally_eligible = False
                        break
                    transfers.append(transfer)
            except Exception:
                locally_eligible = False

        eligible = torch.tensor(int(locally_eligible), dtype=torch.int)
        self.cache._all_reduce_attn_groups(eligible, torch.distributed.ReduceOp.MIN)
        if int(eligible.item()) == 0:
            return False

        try:
            submitted = self.cache_linker.submit_host_prefetch(req.rid, transfers)
        except BaseException:
            submitted = False

        globally_submitted = torch.tensor(int(submitted), dtype=torch.int)
        self.cache._all_reduce_attn_groups(
            globally_submitted, torch.distributed.ReduceOp.MIN
        )
        if int(globally_submitted.item()) == 0:
            self.cache_linker.cancel_host_prefetch(req.rid)
            return False

        self.host_prefetch_hits[req.rid] = hit
        return True

    def has_pending_operations(self) -> bool:
        return bool(
            self.pending_loads
            or self.pending_offloads
            or (
                self.load_mode == "prefetch"
                and (self.device_prefetches or self.prefetch_holds)
            )
            or getattr(self, "pending_host_lookups", None)
        )

    # ---- match: probe the remote store and report host_hit_length ----

    def match(
        self,
        key: RadixKey,
        req: Req,
        result: MatchResult,
        *,
        defer_external_lookup: bool = False,
    ) -> MatchResult:
        if self.load_mode == "prefetch":
            return result
        cache = self.cache
        page = cache.page_size
        device_hit_len = int(result.device_indices.numel())
        self.hit_markers.pop(req.rid, None)
        prefetched_hit = (
            self.host_prefetch_hits.get(req.rid)
            if self._waiting_queue_prefetch_enabled
            else None
        )

        known_hit_len = req.external_cache_hit_length if cache.pp_size > 1 else None
        if known_hit_len is not None:
            # The absolute boundary also survives later local L1 rematches.
            key = key[:known_hit_len]
        elif cache.pp_size > 1:
            # Every PP stage must derive the same absolute boundary before it
            # builds its extend batch.  In particular, a downstream stage
            # cannot stop at its local L1 hit while PP0 extends that hit from
            # L3: the hidden states sent by PP0 would then have a different
            # token count from the downstream batch.  Direct-linker lookups
            # are metadata-only, and PP-aware backends (for example Mooncake)
            # validate every PP shard, so probing from each stage's local L1
            # frontier produces the common restorable boundary without an
            # additional scheduler-side PP control message.
            req.external_cache_hit_length = device_hit_len

        if device_hit_len >= len(key):
            if prefetched_hit is not None:
                self.cancel_waiting_queue_prefetch(req.rid)
            return result

        tail_hashes = self._tail_hashes(key, result, device_hit_len)
        if not tail_hashes:
            if prefetched_hit is not None:
                self.cancel_waiting_queue_prefetch(req.rid)
            return result

        lookup_transfers = []
        for component in cache._components_tuple:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            if transfer is None:
                if prefetched_hit is not None:
                    self.cancel_waiting_queue_prefetch(req.rid)
                return result
            lookup_transfers.append(transfer)
        by_pool = {transfer.name: transfer for transfer in lookup_transfers}

        if prefetched_hit is not None:
            expected_len = prefetched_hit.device_hit_len + len(
                prefetched_hit.tail_hashes
            ) * page
            current_prefix = key[:expected_len]
            same_prefix = (
                current_prefix.extra_key == prefetched_hit.prefix_key.extra_key
                and current_prefix.cache_salt == prefetched_hit.prefix_key.cache_salt
                and current_prefix.is_bigram == prefetched_hit.prefix_key.is_bigram
                and current_prefix.raw_token_ids()
                == prefetched_hit.prefix_key.raw_token_ids()
            )
            reusable = (
                device_hit_len == prefetched_hit.device_hit_len
                and list(tail_hashes[: len(prefetched_hit.tail_hashes)])
                == prefetched_hit.tail_hashes
                and same_prefix
            )
            if reusable:
                hit_pages = len(prefetched_hit.tail_hashes)
                hit_tokens = hit_pages * page
                swa_transfer = by_pool.get(PoolName.SWA)
                self.hit_markers[req.rid] = prefetched_hit
                return result._replace(
                    last_host_node=result.best_match_node,
                    host_hit_length=hit_tokens,
                    swa_host_hit_length=max(
                        result.swa_host_hit_length,
                        min(len(swa_transfer.keys), hit_pages) * page
                        if swa_transfer is not None
                        else 0,
                    ),
                    mamba_host_hit_length=max(
                        result.mamba_host_hit_length,
                        1 if PoolName.MAMBA in by_pool else 0,
                    ),
                )

            self.cancel_waiting_queue_prefetch(req.rid)

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        if known_hit_len is None:
            if defer_external_lookup:
                candidate = ExternalCacheHitMarker(
                    prefix_key=key[: device_hit_len + len(tail_hashes) * page],
                    tail_hashes=list(tail_hashes),
                    device_hit_len=device_hit_len,
                )
                self._submit_host_lookup(req, candidate, lookup_transfers)
                return result
            snapshots = getattr(self, "host_lookup_results", None)
            completed = snapshots.pop(req.rid, None) if snapshots else None
            if completed is not None and self._same_host_lookup(
                completed[0], key, device_hit_len, tail_hashes
            ):
                restorable = [completed[1]] if completed[1] else []
            else:
                restorable = self.cache_linker.lookup(req.rid, lookup_transfers)
            hit_pages = self._sync_restorable_prefix(
                restorable, num_pages=len(tail_hashes), device_hit_pages=0
            )
            if cache.pp_size > 1:
                req.external_cache_hit_length = device_hit_len + hit_pages * page
        else:
            hit_pages = len(tail_hashes)
        if hit_pages == 0:
            return result
        hit_tokens = hit_pages * page

        swa_transfer = by_pool.get(PoolName.SWA)
        swa_host_hit_length = (
            min(len(swa_transfer.keys), hit_pages) * page
            if swa_transfer is not None
            else 0
        )
        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            prefix_key=key[: device_hit_len + hit_tokens],
            tail_hashes=list(tail_hashes[:hit_pages]),
            device_hit_len=device_hit_len,
        )
        return result._replace(
            last_host_node=result.best_match_node,
            host_hit_length=hit_tokens,
            swa_host_hit_length=max(result.swa_host_hit_length, swa_host_hit_length),
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
        )

    def prefetch(self, req: Req) -> None:
        """Start external lookup for a waiting request in device prefetch mode."""
        request = req.cache_request_handle
        if (
            self.cache.disable
            or request in self.device_prefetches
            or request in self.prefetch_holds
        ):
            return
        for previous in self.device_prefetches:
            if previous.rid == request.rid:
                self.cancel_device_prefetch(previous)
        for previous in list(self.prefetch_holds):
            if previous.rid == request.rid:
                self._release_prefetch_hold(previous)

        cache = self.cache
        req.init_next_round_input(cache, cow_mamba=False)
        if isinstance(req.last_node, _VirtualNode) or req.positional_embed_overrides is not None:
            return
        page = cache.page_size
        limit = req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
        reprefill_tail = cache.swa_reprefill_tail_tokens()
        if reprefill_tail:
            limit = min(limit, max(0, len(req.full_untruncated_fill_ids) - reprefill_tail))
        key = RadixKey(
            req.full_untruncated_fill_ids,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            is_bigram=cache.tree_core.is_eagle,
            limit=limit,
        ).page_aligned(page)
        start = len(req.prefix_indices)
        last_hash = cache.get_last_hash_value(req.last_node)
        if start >= len(key) or (start and last_hash is None):
            return
        hashes = get_hash_str(key[start:], last_hash, page_size=page)
        if not hashes:
            return

        transfers = []
        for component in cache._components_tuple:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, hashes
            )
            if transfer is None:
                return
            transfers.append(transfer)
        anchor = req.last_node
        lock = cache.inc_lock_ref(anchor).to_dec_params()
        state = _DevicePrefetch(
            key,
            hashes,
            start,
            anchor,
            lock,
            req,
            cache.prefetch_timeout_base + len(hashes) * cache.prefetch_timeout_per_page,
        )
        self.device_prefetches[request] = state

        if self.prefetch_async_lookup:
            try:
                if self.request_prefetch:
                    context = self._prefetch_context(req, state)
                    state.lookup = self.cache_linker.submit_prefetch_lookup(
                        context, transfers
                    )
                    state.backend_owned = state.lookup is not None
                else:
                    state.lookup = self.cache_linker.submit_lookup(req.rid, transfers)
            except Exception:
                logger.warning(
                    "External linker lookup submission failed", exc_info=True
                )
            accepted = torch.tensor([state.lookup is not None], dtype=torch.int)
            cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
            if state.lookup is None:
                state.lookup = Future()
                state.lookup.set_result([])
            if not accepted.item():
                # Keep refused entries until peers have stopped active lookups.
                self.cancel_device_prefetch(request)
            return

        try:
            restorable = self.cache_linker.lookup(req.rid, transfers)
        except Exception:
            logger.warning("External linker lookup failed", exc_info=True)
            restorable = []
        self._start_device_prefetch_load(request, state, restorable)

    def _prefetch_context(self, req: Req, state: _DevicePrefetch) -> PrefetchContext:
        features = frozenset(
            name
            for name, present in (
                ("session", req.session is not None),
                ("multimodal_inputs", req.multimodal_inputs is not None),
                ("input_embeds", req.input_embeds is not None),
                ("dllm", req.is_dllm()),
                ("beam_group", getattr(req, "beam_group", None) is not None),
                ("return_logprob", req.return_logprob),
                ("holds_kv", req.kv is not None),
            )
            if present
        )
        page_size = self.cache.page_size
        return PrefetchContext(
            request=req.cache_request_handle,
            token_ids=req.full_untruncated_fill_ids.tobytes(),
            local_hit_tokens=state.start,
            max_restore_tokens=state.start + len(state.hashes) * page_size,
            page_size=page_size,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            is_bigram=self.cache.tree_core.is_eagle,
            features=features,
        )

    def _start_device_prefetch_load(
        self, request: CacheRequestHandle, state: _DevicePrefetch, restorable: list[int]
    ) -> None:
        pages = self._sync_restorable_prefix(
            restorable, num_pages=len(state.hashes), device_hit_pages=0
        )
        if not pages:
            self._finish_device_prefetch(request, publish=False)
            return
        page = self.cache.page_size
        state.key = state.key[: state.start + pages * page]
        state.transfers, ready, error = self._build_load_transfers(
            state.req, state.hashes[:pages]
        )
        built = torch.tensor([int(ready)], dtype=torch.int)
        self.cache._all_reduce_attn_groups(built, torch.distributed.ReduceOp.MIN)
        if not built.item():
            self._finish_device_prefetch(request, publish=False)
            if error is not None:
                logger.warning(
                    "Could not allocate external linker prefetch slots", exc_info=error
                )
            return
        try:
            transfers = [transfer for _, transfer in state.transfers]
            if self.request_prefetch:
                state.load = self.cache_linker.prefetch_request(request, transfers)
            else:
                state.load = self.cache_linker.prefetch(transfers)
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
        accepted = torch.tensor([state.load is not None], dtype=torch.int)
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        if not accepted.item():
            self.cancel_device_prefetch(request)

    def cancel_device_prefetch(self, request: CacheRequestHandle) -> None:
        state = self.device_prefetches.get(request)
        if state is not None and not state.discard:
            state.discard = True
            if state.backend_owned:
                self.cache_linker.cancel_prefetch_request(request)
            future = state.lookup if state.lookup is not None else state.load
            if future is not None:
                future.cancel()

    def release_device_prefetch(self, request: CacheRequestHandle) -> None:
        self.cancel_device_prefetch(request)
        self._release_prefetch_hold(request)

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        state = self.device_prefetches.get(request)
        if state is None or state.discard:
            return True
        policy = self.cache_linker.prefetch_policy
        if policy == "wait_complete":
            return False
        if policy == "timeout":
            now = time.monotonic()
            expired = torch.tensor(
                [
                    state.wait_started is not None
                    and now - state.wait_started >= state.timeout_s
                ],
                dtype=torch.int,
            )
            self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
            if not expired.item():
                if state.wait_started is None:
                    state.wait_started = now
                return False
        self.check_prefetch_events()
        self.cancel_device_prefetch(request)
        return True

    def check_prefetch_events(self) -> None:
        if self.request_prefetch:
            self.cache_linker.poll_prefetch()
        if not self.device_prefetches:
            return

        if self.prefetch_async_lookup:
            pending = [
                (request, state)
                for request, state in self.device_prefetches.items()
                if state.lookup is not None
            ]
            if pending:
                ready = torch.tensor(
                    [state.lookup.done() for _, state in pending],
                    dtype=torch.int,
                )
                self.cache._all_reduce_attn_groups(
                    ready, torch.distributed.ReduceOp.MIN
                )
                for (request, state), done in zip(pending, ready.tolist()):
                    if not done:
                        continue
                    restorable = []
                    if not state.discard and not state.lookup.cancelled():
                        try:
                            restorable = state.lookup.result()
                        except Exception:
                            logger.warning(
                                "External linker async lookup failed", exc_info=True
                            )
                    state.lookup = None
                    self._start_device_prefetch_load(request, state, restorable)

        pending = [
            (request, state)
            for request, state in self.device_prefetches.items()
            if state.transfers
        ]
        if not pending:
            return
        progress = []
        for _, state in pending:
            future = state.load
            done = future is None or future.done()
            landed = False
            if (
                done
                and future is not None
                and not state.discard
                and not future.cancelled()
            ):
                try:
                    landed = future.result() is True
                except Exception:
                    logger.warning(
                        "External linker device prefetch failed", exc_info=True
                    )
            progress.append([done, landed])
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        for (request, _), (done, landed) in zip(pending, verdicts.tolist()):
            if done:
                self._finish_device_prefetch(request, publish=bool(landed))

    def _finish_device_prefetch(
        self, request: CacheRequestHandle, *, publish: bool
    ) -> None:
        state = self.device_prefetches.pop(request)
        assert state.lookup is None or state.lookup.done()
        assert state.load is None or state.load.done()
        cache = self.cache
        end = len(state.key)
        try:
            if not publish:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, state.req, state.transfers, end
                )
                return

            by_pool = {transfer.name: transfer for _, transfer in state.transfers}
            full = by_pool[PoolName.KV].device_indices
            prefix = cache.tree_core.collect_full_device_indices(
                state.anchor, cache.root_node_handle(state.key.extra_key)
            )
            assert len(prefix) == state.start
            swa_evicted_seqlen = 0
            swa = cache.components.get(ComponentType.SWA)
            if swa is not None:
                transfer = by_pool.get(PoolName.SWA)
                if transfer is not None:
                    indices = transfer.device_indices
                    cache.token_to_kv_pool_allocator.set_full_to_swa_mapping(
                        full[-len(indices) :], indices
                    )
                page = cache.page_size
                window = (swa.sliding_window_size + page - 1) // page * page
                swa_evicted_seqlen = max(0, end - window)
            mamba = by_pool.get(PoolName.MAMBA)
            if mamba is not None:
                pool = cache.req_to_token_pool
                indices = mamba.device_indices
                for name in (
                    "replayssm_write_pos",
                    "replayssm_cache_base",
                    "replayssm_is_flush",
                ):
                    cursor = getattr(pool.mamba_pool, name, None)
                    if cursor is not None:
                        cursor[indices] = 0
            inserted = cache.insert(
                InsertParams(
                    key=state.key,
                    value=torch.cat([prefix, full]),
                    prev_prefix_len=state.start,
                    mamba_value=(
                        mamba.device_indices[:1] if mamba is not None else None
                    ),
                    swa_evicted_seqlen=swa_evicted_seqlen,
                    chunked=True,
                    priority=getattr(state.req, "priority", 0) or 0,
                )
            )
            if mamba is not None:
                unused = (
                    mamba.device_indices
                    if inserted.mamba_exist
                    else mamba.device_indices[1:]
                )
                if unused.numel():
                    pool.mamba_allocator.free(unused)
            if self.request_prefetch:
                node = inserted.last_device_node
                self.prefetch_holds[request] = (
                    node,
                    cache.inc_lock_ref(node).to_dec_params(),
                )
            cache.prefetch_loaded_tokens_by_reqid[request.rid] = len(full)
        finally:
            cache.dec_lock_ref(state.anchor, state.lock)
            if state.backend_owned:
                self.cache_linker.release_prefetch_request(request)

    def adopt_prefetch(self, req: Req) -> None:
        """Drop the publication hold once admission has locked the prefix."""
        request = req.cache_request_handle
        if request not in self.prefetch_holds:
            return
        self._release_prefetch_hold(request)

    def _release_prefetch_hold(self, request: CacheRequestHandle) -> None:
        hold = self.prefetch_holds.pop(request, None)
        if hold is not None:
            self.cache.dec_lock_ref(*hold)

    def device_prefetch_size(self, pool: PoolName) -> int:
        return sum(
            len(transfer.device_indices)
            for state in self.device_prefetches.values()
            for _, transfer in state.transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def _discard_device_prefetches(self) -> None:
        for request in self.device_prefetches:
            self.cancel_device_prefetch(request)

    def _release_device_prefetches(self) -> None:
        for request in list(self.device_prefetches):
            self._finish_device_prefetch(request, publish=False)
        for request in list(self.prefetch_holds):
            self._release_prefetch_hold(request)

    def _sync_restorable_prefix(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> int:
        """Intersect the per-rank sets of restorable prefix lengths and return the
        longest one, or 0 when the ranks share none beyond the device prefix.

        A rank's set is sparse, so reducing per-rank maxima could land on a
        length that only some ranks can restore. On a 0/1 mask MIN is AND, which
        makes the reduction an intersection.
        """
        mask = torch.zeros(num_pages + 1, dtype=torch.int)
        for pages in restorable:
            if device_hit_pages < pages <= num_pages:
                mask[pages] = 1
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        common = mask.nonzero()
        if common.numel() == 0:
            return 0
        return int(common[-1].item())

    def _tail_hashes(
        self, key: RadixKey, result: MatchResult, device_hit_len: int
    ) -> list[str]:
        """Per-page storage hashes for the device-uncached tail of the prefix."""
        last_hash = None
        if device_hit_len > 0:
            last_hash = self.cache.get_last_hash_value(result.last_device_node)
            if last_hash is None:
                # Without the anchor the tail would hash as if it started at the
                # sequence head, yielding keys that can never match.
                return []
        page = self.cache.page_size
        tail_len = (len(key) - device_hit_len) // page * page
        if tail_len == 0:
            return []
        return get_hash_str(
            key[device_hit_len : device_hit_len + tail_len],
            last_hash,
            page_size=page,
        )

    # ---- init_load_back: remote -> device, then insert ----

    def _build_load_transfers(
        self, req: Req, tail_hashes, *, prepare_session: bool = False
    ) -> tuple[list[tuple[TreeComponent, PoolTransfer]], bool, BaseException | None]:
        """Build LOAD transfers and optionally prepare their session locally.

        Building allocates device slots and can fail on one rank alone, so the
        caller must agree on the returned flag with the other ranks before any
        later collective, and on failure ABORT the transfers returned here (a
        component frees slots it could not hand over). A component returning
        None (not enough room) is an expected miss. An unexpected error may
        have left the tree or an allocator partly changed, so it is returned
        rather than raised: this rank still joins that agreement, and the
        caller re-raises it after cleanup instead of serving on.
        """

        component_transfers: list[tuple[TreeComponent, PoolTransfer]] = []
        try:
            for component in self.cache._components_tuple:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, tail_hashes
                )
                if transfer is None:
                    return component_transfers, False, None
                component_transfers.append((component, transfer))
        except BaseException as error:
            return component_transfers, False, error
        if prepare_session:
            try:
                prepared = self.cache_linker.prepare_load(
                    req.rid, [transfer for _, transfer in component_transfers]
                )
            except BaseException:
                logger.warning(
                    "External cache session preparation failed", exc_info=True
                )
                prepared = False
            if not prepared:
                logger.warning(
                    "External cache session preparation failed for rid=%s, "
                    "degrading request to cache miss",
                    req.rid,
                )
                return component_transfers, False, None
        return component_transfers, True, None

    def _abort_disagreed_load(
        self,
        req: Req,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
        *,
        cancel_prefetch: bool,
        pending: BaseException | None,
        release_session: bool = False,
    ) -> None:
        """Clean up after the ranks agreed a load cannot proceed.

        Frees this rank's transfers, then, on the prefetched path, cancels the
        prefetch (rolling a claimed session back) even if freeing raised.
        Raises the pending build or claim error, which stays the primary one;
        a cleanup error is logged then, and raised otherwise. Freeing stops at
        the first component that raises, so a failed cleanup does not promise
        that every slot was released.
        """
        cleanup_error: BaseException | None = None
        try:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
        except BaseException as error:
            cleanup_error = error
        if cancel_prefetch:
            try:
                self.cache_linker.cancel_host_prefetch(req.rid)
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
                else:
                    logger.error(
                        "Cancelling the prefetch of rid=%s also failed",
                        req.rid,
                        exc_info=error,
                    )
        if release_session:
            try:
                self.cache_linker.abort_prepared_load(req.rid)
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
                else:
                    logger.error(
                        "Releasing the failed load session also failed", exc_info=error
                    )
        if pending is not None:
            if cleanup_error is not None:
                logger.error(
                    "Cleaning up the failed load of rid=%s also failed",
                    req.rid,
                    exc_info=cleanup_error,
                )
            raise pending
        if cleanup_error is not None:
            raise cleanup_error

    def load_back(self, req: Req) -> tuple[torch.Tensor, NodeId]:
        cache = self.cache
        empty_indices = cache.tree_core.empty_match_result.device_indices
        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return empty_indices, req.last_node

        prepared_for_load = False
        prefetched = (
            self.host_prefetch_hits.pop(req.rid, None) is not None
            if self._waiting_queue_prefetch_enabled
            else False
        )
        if prefetched:
            status = self.cache_linker.get_host_prefetch_status(req.rid)
            locally_complete = status in {"dfs_prefetched", "no_prefetch_needed"}
            ready = torch.tensor(int(locally_complete), dtype=torch.int)
            cache._all_reduce_attn_groups(ready, torch.distributed.ReduceOp.MIN)
            if int(ready.item()) == 0:
                self.cache_linker.cancel_host_prefetch(req.rid)
                self.hit_markers[req.rid] = hit
                return self.load_back(req)

            # Every rank must reach the reduction below, so any local failure,
            # including an exception, becomes a local False.
            try:
                if status == "no_prefetch_needed":
                    # Its session was released while queued; re-check that
                    # the keys survived so eviction falls back to the normal
                    # path instead of failing the later load.
                    locally_valid = self.cache_linker.revalidate_no_prefetch_needed(
                        req.rid
                    )
                else:
                    locally_valid = (
                        status == "dfs_prefetched"
                        and self.cache_linker.revalidate_host_prefetch(req.rid)
                    )
            except BaseException:
                locally_valid = False
            valid = torch.tensor(int(locally_valid), dtype=torch.int)
            cache._all_reduce_attn_groups(valid, torch.distributed.ReduceOp.MIN)
            if int(valid.item()) == 0:
                self.cache_linker.cancel_host_prefetch(req.rid)
                self.hit_markers[req.rid] = hit
                return self.load_back(req)

        device_hit_len = hit.device_hit_len
        tail_hashes = hit.tail_hashes
        prefix_len = device_hit_len + len(tail_hashes) * cache.page_size

        if prefetched:
            # Build before claiming so that the claim reduction also carries
            # the construction verdict: one reduction instead of two.
            component_transfers, constructed, build_error = self._build_load_transfers(
                req, tail_hashes, prepare_session=status == "no_prefetch_needed"
            )
            prepared_locally = status == "no_prefetch_needed" and constructed
            claim_error: BaseException | None = None
            try:
                if status == "no_prefetch_needed":
                    self.cache_linker.cancel_host_prefetch(req.rid)
                    claimed = True
                else:
                    claimed = self.cache_linker.claim_ready_host_prefetch(req.rid)
            except BaseException as error:
                # Still join the reduction below, then re-raise after cleanup.
                # Reporting "not constructed" sends every rank to the miss exit
                # rather than to a normal-path retry this rank would not join.
                claimed, constructed, claim_error = False, False, error
            verdict = torch.tensor([int(claimed), int(constructed)], dtype=torch.int)
            cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
            claimed_all, constructed_all = (int(value) for value in verdict)
            if not (claimed_all and constructed_all):
                # Free the device slots, then cancel (which also rolls a
                # locally claimed session back); a build or claim error is
                # raised on its own rank only after both were attempted.
                if build_error is not None and claim_error is not None:
                    logger.error(
                        "Claiming the prefetch of rid=%s also failed",
                        req.rid,
                        exc_info=claim_error,
                    )
                self._abort_disagreed_load(
                    req,
                    component_transfers,
                    prefix_len,
                    cancel_prefetch=True,
                    pending=build_error if build_error is not None else claim_error,
                    release_session=prepared_locally,
                )
                if not constructed_all:
                    # Building failed somewhere: a miss, as on the normal path.
                    return empty_indices, req.last_node
                # Every rank built but a claim failed: retry the normal path,
                # which builds again and agrees on its own construction.
                self.hit_markers[req.rid] = hit
                return self.load_back(req)
            prepared_for_load = True
        else:
            # Ordinary LOAD construction must agree across ranks even when
            # waiting-queue prefetch is disabled.
            component_transfers, constructed, build_error = self._build_load_transfers(
                req, tail_hashes, prepare_session=self._waiting_queue_prefetch_enabled
            )
            all_constructed = torch.tensor(int(constructed), dtype=torch.int)
            cache._all_reduce_attn_groups(
                all_constructed, torch.distributed.ReduceOp.MIN
            )
            if int(all_constructed.item()) == 0:
                # Each rank frees what it built; a component frees its own
                # slots when it fails after allocating.
                self._abort_disagreed_load(
                    req,
                    component_transfers,
                    prefix_len,
                    cancel_prefetch=False,
                    pending=build_error,
                    release_session=constructed and self._waiting_queue_prefetch_enabled,
                )
                return empty_indices, req.last_node
            # With prefetch enabled, session start/refresh already checked
            # the master on every rank.
            prepared_for_load = self._waiting_queue_prefetch_enabled

        # Keys can be evicted remotely (master memory-watermark eviction)
        # between the match-time lookup and this load-back; a stale hit would
        # then fail the async layer-wise session fatally. Re-check existence
        # here so the request degrades to a plain cache miss instead.
        revalidate = getattr(self.cache_linker, "revalidate_load", None)
        if (
            not prepared_for_load
            and revalidate is not None
            and not revalidate([transfer for _, transfer in component_transfers])
        ):
            self._update_load(
                ExternalLinkerLoadPhase.ABORT,
                req,
                component_transfers,
                prefix_len,
            )
            return empty_indices, req.last_node

        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        try:
            prepared_transfers = self._update_load(
                ExternalLinkerLoadPhase.PREPARE,
                req,
                component_transfers,
                prefix_len,
            )
        except BaseException:
            self.cache_linker.abort_prepared_load(req.rid)
            raise

        if cache.pp_size > 1:
            # Load into request-owned slots. The existing PP result ring delays
            # normal insert/dedup until every stage has completed this prefill.
            # This branch publishes no chain, so the anchor is the endpoint
            # itself and a failed load's detach walk is a no-op.
            try:
                self._queue_load(
                    req.rid, req.last_node, prepared_transfers, anchor=req.last_node
                )
            except BaseException:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT,
                    req,
                    component_transfers,
                    prefix_len,
                )
                raise
            return full_transfer.device_indices, req.last_node

        # Insert the newly loaded tail into the tree.
        prefix_indices = torch.cat(
            [req.prefix_indices.to(torch.int64), full_transfer.device_indices]
        )
        mamba_transfer = next(
            (
                transfer
                for _, transfer in component_transfers
                if transfer.name == PoolName.MAMBA
            ),
            None,
        )
        insert_result = cache.insert(
            InsertParams(
                key=hit.prefix_key,
                value=prefix_indices,
                mamba_value=(
                    mamba_transfer.device_indices[:1]
                    if mamba_transfer is not None
                    else None
                ),
                prev_prefix_len=device_hit_len,
                swa_evicted_seqlen=(
                    req.kv.swa_evicted_seqlen if req.kv is not None else 0
                ),
                chunked=True,
                priority=getattr(req, "priority", 0) or 0,
                track_adopted_ranges=True,
            )
        )
        if mamba_transfer is not None and insert_result.mamba_exist:
            cache.req_to_token_pool.mamba_allocator.free(
                mamba_transfer.device_indices[:1]
            )

        canonical_tail = cache.tree_core.collect_full_device_indices(
            insert_result.last_device_node, req.last_node
        )
        assert canonical_tail.numel() == len(tail_hashes) * cache.page_size
        load_transfers = self._update_load(
            ExternalLinkerLoadPhase.COMMIT,
            req,
            component_transfers,
            prefix_len,
            insert_result=insert_result,
            canonical_full=canonical_tail,
        )

        anchor = req.last_node
        self._queue_load(
            req.rid, insert_result.last_device_node, load_transfers, anchor=anchor
        )

        node = cache.resolve_node_handle(insert_result.last_device_node)
        while node.id != anchor:
            node.external_cache_stored = True
            node = node.parent
        return canonical_tail, insert_result.last_device_node

    def _queue_load(
        self,
        rid: str,
        node_id: NodeId,
        transfers: list[PoolTransfer],
        anchor: NodeId,
    ) -> None:
        if not transfers:
            self.cache_linker.abort_prepared_load(rid)
            return
        assert rid not in self.pending_loads
        lock_params = self.cache.inc_lock_ref(node_id).to_dec_params()
        try:
            queued = self.cache_linker.load(rid, transfers)
        except BaseException:
            self.cache_linker.abort_prepared_load(rid)
            self.cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            self.cache_linker.abort_prepared_load(rid)
            self.cache.dec_lock_ref(node_id, lock_params)
            raise RuntimeError(f"Failed to queue the linker load for rid={rid!r}.")
        self.pending_loads[rid] = (node_id, lock_params, anchor)

    def _update_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
        *,
        insert_result=None,
        canonical_full: torch.Tensor | None = None,
    ) -> list[PoolTransfer]:
        if not component_transfers:
            return []
        full = component_transfers[0][1]
        result = []
        transfers = (
            reversed(component_transfers)
            if phase == ExternalLinkerLoadPhase.ABORT
            else component_transfers
        )
        for component, transfer in transfers:
            component_canonical = canonical_full
            if (
                phase == ExternalLinkerLoadPhase.COMMIT
                and transfer.name != PoolName.MAMBA
            ):
                assert insert_result.adopted_ranges is not None
                coverage_start = prefix_len - len(transfer.device_indices)
                ranges = [
                    (max(start, coverage_start), min(end, prefix_len))
                    for start, end in insert_result.adopted_ranges.get(
                        component.component_type, ()
                    )
                    if max(start, coverage_start) < min(end, prefix_len)
                ]
                indices, keys = self._select_adopted_pages(
                    transfer.device_indices,
                    ranges,
                    prefix_len,
                    transfer.keys,
                )
                if not keys:
                    continue
                transfer.device_indices = indices
                transfer.keys = keys
                component_canonical, _ = self._select_adopted_pages(
                    canonical_full, ranges, prefix_len
                )
            transfer = component.update_external_linker_load(
                phase,
                req,
                full,
                transfer,
                prefix_len,
                insert_result=insert_result,
                canonical_full=component_canonical,
            )
            if transfer is not None:
                result.append(transfer)
        return result

    def _select_adopted_pages(
        self,
        indices: torch.Tensor,
        ranges: Sequence[tuple[int, int]],
        prefix_len: int,
        keys: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        page = self.cache.page_size
        coverage_start = prefix_len - len(indices)
        pages = indices.reshape(-1, page)
        if keys is not None:
            assert len(keys) == len(pages)

        chunks = []
        selected_keys = []
        for start, end in ranges:
            start = max(start, coverage_start)
            end = min(end, prefix_len)
            if start >= end:
                continue
            assert (start - coverage_start) % page == 0
            assert (end - coverage_start) % page == 0
            first = (start - coverage_start) // page
            last = (end - coverage_start) // page
            chunks.append(pages[first:last].reshape(-1))
            if keys is not None:
                selected_keys.extend(keys[first:last])

        if not chunks:
            return indices[:0], selected_keys
        selected = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        return selected, selected_keys

    # ---- offload: device -> remote, driven by the write-through chain ----

    def offload_nodes(self, node_ids: Sequence[NodeId]) -> None:
        """Persist a write-through chain.

        Skips nodes the store already has. A detached node holds no KV and
        writing it would put corruption in the store under the legitimate
        content hash for that token sequence -- but it is also off the tree,
        so the insert walk that named these ids cannot have reached one.
        Assert rather than skip: one turning up here means the tree is
        corrupt.
        """
        for node_id in node_ids:
            node = self.cache.resolve_node_handle(node_id)
            assert not node.detached, f"write-through named detached node {node_id}"
            if not node.external_cache_stored:
                self._offload_node(node_id)

    def _offload_node(self, node_id: NodeId) -> None:
        cache = self.cache
        node = cache.resolve_node_handle(node_id)
        transfers = []
        for component in cache._components_tuple:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.OFFLOAD, node, None
            )
            if transfer is not None:
                transfers.append(transfer)

        lock_params = cache.inc_lock_ref(node_id).to_dec_params()
        try:
            queued = self.cache_linker.offload(transfers)
        except BaseException:
            cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node_id, lock_params)
            return

        cache.tree_core.mark_write_through_pending(node_id)
        node.external_cache_stored = True
        self.pending_offloads.append(_PendingOffload(node_id, lock_params, [node_id]))

    def replace_pending_offload_node(
        self, ack_id: NodeId, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    def num_completed_offloads(self) -> int:
        return min(
            self.cache_linker.num_completed_offloads(), len(self.pending_offloads)
        )

    def num_completed_loads(self) -> int:
        return self.cache_linker.num_completed_loads()

    def take_completed_loads(self, finish_count: int) -> list[bool]:
        """Pop finished load batches, reporting the local verdict only.

        Split from the commit half so the caller can MIN-reduce the verdict
        across the attention group first. A load failure is rank-local -- one
        rank's batch_get can miss a key the others read fine -- so a rank that
        poisons and aborts on its own verdict diverges from the ranks that do
        not: the request is aborted on some ranks and served on the rest, and
        the rank owning the output stream emits KV that never arrived.

        This mirrors take_completed_offloads / commit_completed_offloads, which
        already reduce their verdict for the same reason.
        """
        taken = [self.cache_linker.pop_completed_load() for _ in range(finish_count)]
        self.taken_loads.extend(taken)
        return [success for _rids, success in taken]

    def commit_completed_loads(self, successes: Sequence[bool]) -> list[str]:
        """Apply the reduced verdict; return the rids of the failed batches.

        A failed chain is cut out of the tree and filed under its rid, which
        keeps its unfilled pages out of the store and out of every walk. The
        nodes themselves go when that request runs its own cache_finished_req.
        """
        assert len(successes) <= len(self.taken_loads)
        failed: list[str] = []
        for success in successes:
            rids, _local_success = self.taken_loads.pop(0)
            for rid in rids:
                entry = self.pending_loads.pop(rid, None)
                if entry is None:
                    # Released early by release_request while queued.
                    continue
                node_id, lock_params, anchor = entry
                if not success:
                    self._detach_failed_chain(rid, node_id, anchor)
                    failed.append(rid)
                self.cache.dec_lock_ref(node_id, lock_params)
        return failed

    def _detach_failed_chain(self, rid: str, node_id: NodeId, anchor: NodeId) -> None:
        """Cut the chain this load published out of the tree, endpoint first.

        ``external_cache_stored`` is left alone: the chain really did come from
        the store, and clearing it is what makes the unfilled pages eligible
        for write-through -- the opposite of what is wanted.

        Detaching, rather than only flagging, is what keeps the chain from
        being served: match_prefix reads no such flag, so a merely flagged
        chain stayed matchable until the purge managed to drop it, and the
        first request that matched it gave it a device child and blocked the
        reclaim for good.

        The whole chain is filed, not just its endpoint. Deleting the endpoint
        does not cascade: ``_iteratively_delete_tombstone_leaf`` stops at the
        first ancestor still holding a device value, and every node this load
        just filled has one. Endpoint-first order matters too -- a parent only
        becomes a device leaf once its child is gone.

        Filed under the rid because that request's ``cache_finished_req`` is
        the one point where the whole chain becomes reclaimable: Full is a
        path-unlock, so its single ``dec_lock_ref`` drops ``lock_ref`` on every
        node of the chain at once.
        """
        self.failed_chains.setdefault(rid, []).extend(
            self.cache.tree_core.detach_external_load_chain(node_id, anchor)
        )

    def take_failed_chain(self, rid: str) -> list[NodeId]:
        """Pop the chain filed for this rid, if a load failed for it."""
        return self.failed_chains.pop(rid, [])

    def take_completed_offloads(self, finish_count: int) -> list[bool]:
        assert finish_count <= len(self.pending_offloads)
        return [self.cache_linker.pop_completed_offload() for _ in range(finish_count)]

    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        for success in successes:
            pending = self.pending_offloads.pop(0)
            for node_id in pending.publish_node_ids:
                node = self.cache.resolve_node_handle(node_id)
                if node.write_through_pending_id == pending.lock_node_id:
                    node.write_through_pending_id = None
                node.external_cache_stored = success
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

    def start_layer_wise_loading(self) -> int:
        return self.cache_linker.start_layer_wise_loading()

    def wait_for_pending_loads(self) -> None:
        self.cache_linker.wait_for_pending_loads()

    # ---- lifecycle ----

    def reset(self) -> None:
        if self.load_mode == "prefetch":
            self._discard_device_prefetches()
        if getattr(self, "prefetch_async_lookup", False):
            self._clear_host_lookups()
        if getattr(self, "pending_host_prefetch_submissions", None) is not None:
            for job, _hit in self.pending_host_prefetch_submissions.values():
                job.cancelled.set()
            self.pending_host_prefetch_submissions.clear()
        self.cache_linker.reset()
        if self.load_mode == "prefetch":
            self._release_device_prefetches()
        self.hit_markers.clear()
        if getattr(self, "host_prefetch_hits", None) is not None:
            self.host_prefetch_hits.clear()
        self._release_pending_locks()

    def _release_pending_locks(self) -> None:
        for node_id, lock_params, _anchor in self.pending_loads.values():
            self.cache.dec_lock_ref(node_id, lock_params)
        self.pending_loads.clear()
        for pending in self.pending_offloads:
            for node_id in pending.publish_node_ids:
                node = self.cache.resolve_node_handle(node_id)
                if node.write_through_pending_id == pending.lock_node_id:
                    node.write_through_pending_id = None
                node.external_cache_stored = False
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()
        self.failed_chains.clear()
        self.taken_loads.clear()

    def release_request(self, rid: str) -> None:
        if self.load_mode == "prefetch":
            for request in self.device_prefetches.keys() | self.prefetch_holds.keys():
                if request.rid == rid:
                    self.release_device_prefetch(request)
        self.release_host_lookup_result(rid)
        # failed_chains is deliberately untouched: the chain outlives the
        # request's linker state, and cache_finished_req is what frees it.
        if self._waiting_queue_prefetch_enabled:
            self.cancel_waiting_queue_prefetch(rid)
        else:
            self.hit_markers.pop(rid, None)
        # Only a load that has not started can be cancelled here. One already
        # in flight keeps its pending_loads entry and its lock until
        # commit_completed_loads retires the batch, which the linkers guarantee
        # happens even when the transfer fails.
        if self.cache_linker.cancel_queued_load(rid):
            node_id, lock_params, _anchor = self.pending_loads.pop(rid)
            self.cache.dec_lock_ref(node_id, lock_params)

    def close(self) -> None:
        if self.load_mode == "prefetch":
            self._discard_device_prefetches()
        if getattr(self, "prefetch_async_lookup", False):
            self._clear_host_lookups()
        self.cache_linker.close()
        if self.load_mode == "prefetch":
            self._release_device_prefetches()
        self._release_pending_locks()
