"""Run session lifecycle and ctypes byte-transfer regressions without Torch.

Run: python test/manual/mooncake/test_session_logic_cpu.py

Loads production definitions and the registered session tests from source,
bypassing accelerator imports. Three tensor-backed ReadLayout tests require
the regular SGLang test environment and are reported as skipped here.
This does not exercise a native Mooncake wheel, GPU, or distributed collectives.
"""

import ast
import ctypes
import dataclasses
import enum
import logging
import sys
import threading
import time
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Queue
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[3]
MODULE_NAME = "_mooncake_session_logic_test"
LINKER_MODULE = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker"


def load_definitions(path, names, namespace):
    source = (ROOT / path).read_text(encoding="utf-8")
    source = source.replace(
        f"{LINKER_MODULE}.arm_load_failure_injection",
        f"{MODULE_NAME}.arm_load_failure_injection",
    )
    nodes = [
        node for node in ast.parse(source).body if getattr(node, "name", None) in names
    ]
    for node in nodes:
        if node.name == "MooncakeDirectLinker":
            node.bases = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *nodes,
        ],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace
    )


def suite():
    module = types.ModuleType(MODULE_NAME)
    module.__dict__.update(
        ctypes=ctypes,
        threading=threading,
        time=time,
        types=types,
        unittest=unittest,
        Future=Future,
        Queue=Queue,
        Empty=Empty,
        Mock=Mock,
        call=call,
        patch=patch,
        dataclass=dataclasses.dataclass,
        Enum=enum.Enum,
        CustomTestCase=unittest.TestCase,
        torch=None,
        logger=logging.getLogger(LINKER_MODULE),
        arm_load_failure_injection=lambda rank: lambda *args: None,
        DFS_BATCH_GET_TIMEOUT=-1607,
    )
    sys.modules[MODULE_NAME] = module
    namespace = module.__dict__
    load_definitions(
        "python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py",
        {"DevicePoolEntry"},
        namespace,
    )
    load_definitions(
        "python/sglang/srt/mem_cache/hicache_storage.py",
        {"PoolName", "PoolTransfer", "PoolHitPolicy"},
        namespace,
    )
    load_definitions(
        "python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py",
        {"LayerWiseLoadCounter", "MooncakeDirectLinker"},
        namespace,
    )
    load_definitions(
        "test/registered/unit/mem_cache/test_mooncake_direct_linker_sessions.py",
        {"TestMooncakeDirectLinkerSessions"},
        namespace,
    )
    case = namespace["TestMooncakeDirectLinkerSessions"]
    for name in unittest.defaultTestLoader.getTestCaseNames(case):
        if name.startswith("test_read_layout_"):
            setattr(
                case,
                name,
                unittest.skip("Requires Torch tensor fixtures")(getattr(case, name)),
            )
    return unittest.defaultTestLoader.loadTestsFromTestCase(case)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(suite())
    raise SystemExit(not result.wasSuccessful())
