"""Common load options for direct cache linkers."""

from typing import Any


def parse_linker_load_options(
    config: dict[str, Any] | None,
) -> tuple[str, str, bool, dict[str, Any]]:
    """Separate common load options from the transport configuration."""
    if config is not None and not isinstance(config, dict):
        raise ValueError(
            "--unified-cache-external-linker-config must be a JSON object."
        )
    backend_config = dict(config or {})
    load_mode = backend_config.pop("load_mode", "layer_wise")
    policy = backend_config.pop("prefetch_policy", "timeout")
    async_lookup = backend_config.pop("prefetch_async_lookup", False)
    if load_mode not in ("layer_wise", "prefetch"):
        raise ValueError(f"Invalid linker load_mode: {load_mode!r}.")
    if policy not in ("best_effort", "wait_complete", "timeout"):
        raise ValueError(f"Invalid linker prefetch_policy: {policy!r}.")
    if not isinstance(async_lookup, bool):
        raise ValueError("Linker prefetch_async_lookup must be a boolean.")
    return load_mode, policy, async_lookup, backend_config
