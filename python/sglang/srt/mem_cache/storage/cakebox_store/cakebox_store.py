"""Request-scoped CakeBox policy on the shared Mooncake storage layout."""

from __future__ import annotations

import logging
from threading import RLock

from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
)

logger = logging.getLogger(__name__)


class CakeBoxMooncakeStore(MooncakeStore):
    def __init__(self, native, config, enable_group_semantics, layout):
        # Native creation and setup are owned by the SDK's backend factory.
        self.store = native
        self.config = config
        self._dfs_health_manager = None
        self._client_metrics_reporter = None
        self.object_session_lock = RLock()
        self._replicate_config_cls, self._supports_group_ids = (
            self._import_mooncake_group_semantics()
        )
        self.enable_group_semantics = bool(enable_group_semantics)
        self._use_group_semantics = (
            self.enable_group_semantics
            and self._supports_group_ids
            and self._replicate_config_cls is not None
        )
        if self.enable_group_semantics and not self._supports_group_ids:
            logger.warning("Mooncake package lacks group_ids; using ordinary writes")
        self.registered_pools = layout.group.entry_map
        for name in ("is_mla_backend", "config_prefix", "mla_suffix", "mha_suffix"):
            setattr(self, name, getattr(layout.encoder, name))

    def finish_setup(self, dfs_health_settings, server_args, coordinate_health_policy):
        self._register_service_metrics(server_args)
        logger.info("Mooncake store setup successfully.")
        self._init_dfs_health_manager(
            dfs_health_settings,
            coordinate_health_policy=coordinate_health_policy,
        )
        self.warmup()
        if self._dfs_health_manager is not None:
            self._dfs_health_manager.start()

    def close_native(self):
        try:
            self.close()
        finally:
            self.store.close()

    def warmup(self):
        if self.store.health_check() != 0:
            raise RuntimeError("Mooncake Client health check failed")
