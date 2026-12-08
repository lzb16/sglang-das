"""Validate CakeBox's public configuration without importing the optional SDK."""

import json
import re
from urllib.parse import urlsplit

_DISCOVERY_FIELDS = {"server_id", "etcd_endpoints"}
_FIELDS = {"endpoint", "timeout_ms", "protocol_version"} | _DISCOVERY_FIELDS
_SERVER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_ETCD_URL = re.compile(
    r"https?://(?:[A-Za-z0-9_.-]+|\[[0-9A-Fa-f:.]+\]):[0-9]+/?", re.IGNORECASE
)


def _validate_etcd_config(config):
    if "endpoint" in config:
        raise ValueError(
            "endpoint is mutually exclusive with server_id and etcd_endpoints"
        )
    server_id = config.get("server_id")
    if not isinstance(server_id, str) or not _SERVER_ID.fullmatch(server_id):
        raise ValueError("server_id must be a valid CakeBox cluster identifier")
    endpoints = config.get("etcd_endpoints")
    if not isinstance(endpoints, str):
        raise ValueError("etcd_endpoints must be a comma-separated string")
    try:
        for entry in endpoints.split(","):
            endpoint = entry.strip()
            if not _ETCD_URL.fullmatch(endpoint) or not urlsplit(endpoint).port:
                raise ValueError("invalid etcd endpoint")
    except ValueError as error:
        raise ValueError(
            "etcd_endpoints must contain HTTP(S) host:port URLs"
        ) from error


def validate_cakebox_config(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate configuration field: {key}")
            result[key] = value
        return result

    try:
        config = json.loads(text, object_pairs_hook=unique)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid CakeBox JSON configuration") from error
    if not isinstance(config, dict):
        raise ValueError("CakeBox configuration must be a JSON object")
    if config.keys() & {"mode", "control_file"}:
        raise ValueError("CakeBox direct linker does not accept mode or control_file")
    if config.keys() - _FIELDS:
        raise ValueError("unknown CakeBox configuration fields")
    timeout = config.get("timeout_ms", 1000)
    if type(timeout) is not int or not 1 <= timeout <= 30000:
        raise ValueError("timeout_ms must be an integer in 1..30000")
    version = config.get("protocol_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("only protocol_version=1 is supported")
    if config.keys() & _DISCOVERY_FIELDS:
        _validate_etcd_config(config)
        return config
    endpoint = config.get("endpoint")
    try:
        if not isinstance(endpoint, str) or any(c.isspace() for c in endpoint):
            raise ValueError("invalid endpoint")
        url = urlsplit("//" + endpoint)
        if (
            not url.hostname
            or not url.port
            or url.username is not None
            or url.password is not None
            or url.path
            or url.query
            or url.fragment
        ):
            raise ValueError("invalid endpoint")
    except ValueError as error:
        raise ValueError("endpoint must be host:port or [IPv6]:port") from error
    return config


def validate_cakebox_args(enabled, backend, config):
    if backend == "cakebox":
        if not enabled:
            raise ValueError("CakeBox requires --enable-unified-cache-external-linker")
        if config is None:
            raise ValueError("CakeBox requires --cakebox-config")
        return validate_cakebox_config(config)
    if config is not None:
        raise ValueError("--cakebox-config requires the cakebox linker backend")
    return None
