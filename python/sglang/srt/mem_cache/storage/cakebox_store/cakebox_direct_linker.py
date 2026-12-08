"""SGLang integration for a fixed CakeBox SDK backend."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import NAMESPACE_OID, uuid5

import torch

from cakebox_sdk.context import RequestContext
from cakebox_sdk.integrations.sglang.cakebox_linker import CakeBoxStore
from sglang.srt.mem_cache.unified_cache_linker import UnifiedCacheLinker


if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class CakeBoxDirectLinker(UnifiedCacheLinker):
    def __init__(self, server_args, params, components):
        if params.pp_size != 1:
            raise ValueError("CakeBox direct linker requires pp_size=1")
        model = server_args.served_model_name
        if not isinstance(model, str) or not model:
            raise ValueError("CakeBox requires an explicit served model name")
        metrics = None
        if server_args.enable_metrics:
            from sglang.srt.observability.cakebox_client_metrics import (
                get_cakebox_client_metrics,
            )

            metrics = get_cakebox_client_metrics()
        self.model = model
        self._load_revalidation_groups = ()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # Match UnifiedRadixCache._all_reduce_attn_groups, including TP fallback.
            self._load_revalidation_groups = tuple(
                group
                for group in (params.attn_cp_cache_group, params.attn_tp_cache_group)
                if group is not None
                and torch.distributed.get_world_size(group=group) > 1
            )
            if (
                not self._load_revalidation_groups
                and params.tp_cache_group is not None
                and torch.distributed.get_world_size(group=params.tp_cache_group) > 1
            ):
                self._load_revalidation_groups = (params.tp_cache_group,)
        self.store = CakeBoxStore(
            server_args, params, components=components, metrics=metrics
        )
        if metrics is not None:
            metrics.record_runtime(
                model=model, role=getattr(server_args, "disaggregation_mode", "null")
            )

    def _request_context(self, req: Req) -> RequestContext:
        rid = req.rid
        request_id = (
            rid
            if 1 <= len(rid.encode("utf-8")) <= 128
            else uuid5(NAMESPACE_OID, rid).hex
        )
        return RequestContext(
            model=self.model,
            business_params=req.business_params,
            request_id=request_id,
        )

    @property
    def layer_done_counter(self):
        return self.store.layer_done_counter

    def lookup(self, req: Req, transfers):
        return self.store.lookup(req.rid, transfers, context=self._request_context(req))

    def prepare_load(self, req: Req, transfers):
        return self.store.prepare_load(req.rid, transfers, context=self._request_context(req))

    def load(self, req: Req, transfers):
        return self.store.load(req.rid, transfers, context=self._request_context(req))

    def revalidate_load(self, transfers, req: Req | None = None):
        # A local miss must stop all ranks before tree insertion. Unexpected
        # SDK errors (including undrained transfers) must not become misses.
        error = None
        try:
            valid = req is not None and self.store.revalidate_load(
                transfers, rid=req.rid, context=self._request_context(req)
            )
        except BaseException as exc:
            error = exc
            valid = False
        accepted = False
        try:
            if self._load_revalidation_groups:
                verdict = torch.tensor(
                    [-1 if error is not None else int(valid)], dtype=torch.int, device="cpu"
                )
                for group in self._load_revalidation_groups:
                    torch.distributed.all_reduce(
                        verdict, op=torch.distributed.ReduceOp.MIN, group=group
                    )
                status = verdict.item()
                if status < 0 and error is None:
                    raise RuntimeError("CakeBox load revalidation failed on another rank")
                valid = status > 0
            if error is not None:
                raise error
            accepted = valid
            return accepted
        finally:
            if req is not None and not accepted:
                self.store.abort_prepared_load(req.rid)

    def offload(self, transfers, req: Req | None = None):
        if req is None:
            return False
        return self.store.offload(transfers, context=self._request_context(req))

    def cancel_queued_load(self, rid):
        return self.store.cancel_queued_load(rid)

    def abort_prepared_load(self, rid):
        return self.store.abort_prepared_load(rid)

    def start_layer_wise_loading(self):
        return self.store.start_layer_wise_loading()

    def wait_for_pending_loads(self):
        return self.store.wait_for_pending_loads()

    def num_completed_loads(self):
        return self.store.num_completed_loads()

    def pop_completed_load(self):
        return self.store.pop_completed_load()

    def num_completed_offloads(self):
        return self.store.num_completed_offloads()

    def pop_completed_offload(self):
        return self.store.pop_completed_offload()

    def reset(self):
        return self.store.reset()

    def close(self):
        return self.store.close()
