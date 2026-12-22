"""With --enable-http-worker-reuseport every uvicorn worker must own a private
SO_REUSEPORT listener on the configured address, a replaced worker must get a
fresh one, and a second server on the same fixed host:port must still fail to
start instead of silently joining the first server's reuseport group.
"""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import copy
import inspect
import os
import signal
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
import uvicorn
from uvicorn.supervisors import multiprocess
from uvicorn.supervisors.multiprocess import SIGNALS

from sglang.srt.entrypoints import http_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REQUIRES_LINUX = pytest.mark.skipif(
    sys.platform != "linux",
    reason="--enable-http-worker-reuseport relies on Linux SO_REUSEPORT and abstract Unix sockets",
)
_REQUIRES_UVICORN_051 = pytest.mark.skipif(
    "target" in inspect.signature(http_server.Multiprocess.__init__).parameters,
    reason="_ReusePortMultiprocess requires uvicorn >= 0.51",
)


@pytest.fixture
def free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    # Multiprocess.__init__ replaces process-wide signal handlers.
    handlers = {sig: signal.getsignal(sig) for sig in SIGNALS}
    yield
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


@pytest.fixture
def config(free_tcp_port):
    return uvicorn.Config(
        "starlette.applications:Starlette",
        host="127.0.0.1",
        port=free_tcp_port,
        workers=4,
        factory=True,
        lifespan="off",
        log_level="error",
    )


def _start(config, monkeypatch):
    children = []

    class FakeProcess:
        # The uvicorn supervisor spawns through the module-level Process name.
        def __init__(self, _config, sockets):
            self.sockets = sockets
            self.alive = True
            self.exitcode = None
            self.pid = len(children) + 1

        def start(self):
            self.listener = self.sockets[0].dup()
            children.append(self.listener)

        def is_alive(self, timeout):
            return self.alive

        def wait_until_ready(self, timeout, should_exit=None):
            return True

        def kill(self):
            self.alive = False
            self.listener.close()

        terminate = kill

        def join(self):
            return None

    monkeypatch.setattr(multiprocess, "Process", FakeProcess)
    supervisor = http_server._ReusePortMultiprocess(config)
    supervisor.init_processes()
    return supervisor, children


@_REQUIRES_LINUX
@_REQUIRES_UVICORN_051
def test_worker_listener_lifecycle(monkeypatch, config):
    resolve = Mock(wraps=socket.getaddrinfo)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    supervisor, children = _start(config, monkeypatch)
    try:
        assert resolve.call_count == 1
        assert all(p.sockets[0].fileno() == -1 for p in supervisor.processes)
        assert len({sock.fileno() for sock in children}) == config.workers
        assert (
            len({os.fstat(sock.fileno()).st_ino for sock in children}) == config.workers
        )
        assert all(
            sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT) for sock in children
        )

        old = supervisor.processes[0]
        old.alive = False
        supervisor.keep_subprocess_alive()
        new = supervisor.processes[0]
        assert new is not old and old.listener.fileno() == -1
        assert new.sockets[0].fileno() == -1 and new.listener.fileno() != -1

        before_restart = list(supervisor.processes)
        supervisor.restart_all()
        assert all(process.listener.fileno() == -1 for process in before_restart)
        assert all(p.sockets[0].fileno() == -1 for p in supervisor.processes)

        supervisor.handle_ttin()
        assert len(supervisor.processes) == config.workers + 1
        assert supervisor.processes[-1].sockets[0].fileno() == -1
    finally:
        for sock in children:
            sock.close()


@_REQUIRES_LINUX
@_REQUIRES_UVICORN_051
def test_partial_spawn_failure_cleans_up_workers(monkeypatch, config):
    config.workers = 3
    workers = [Mock(), Mock()]
    monkeypatch.setattr(
        multiprocess, "Process", Mock(side_effect=[*workers, RuntimeError("failed")])
    )
    supervisor = http_server._ReusePortMultiprocess(config)
    with pytest.raises(RuntimeError):
        supervisor.init_processes()
    for worker in workers:
        worker.terminate.assert_called_once()
        worker.join.assert_called_once()
    assert supervisor._reserved_socket is None and not supervisor._handed_out


@_REQUIRES_LINUX
@_REQUIRES_UVICORN_051
def test_unresolvable_host_exits_cleanly(monkeypatch, caplog, config):
    resolve = Mock(side_effect=socket.gaierror("bad host"))
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    with pytest.raises(SystemExit):
        http_server._ReusePortMultiprocess(config)
    assert "bad host" in caplog.text


def test_reuseport_rejects_pre_051_uvicorn(monkeypatch, config):
    def legacy_init(self, config, target, sockets):
        return None

    reserve = Mock()
    monkeypatch.setattr(http_server.Multiprocess, "__init__", legacy_init)
    monkeypatch.setattr(http_server, "_reserve_reuseport_socket", reserve)
    with pytest.raises(RuntimeError, match="uvicorn >= 0.51"):
        http_server._ReusePortMultiprocess(config)
    reserve.assert_not_called()


def test_reserve_reuseport_rejects_non_linux(monkeypatch, config):
    monkeypatch.setattr(http_server.sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="only supported on Linux"):
        http_server._reserve_reuseport_socket(config)


@_REQUIRES_LINUX
def test_reserve_reuseport_lock_timeout_exits(monkeypatch, caplog, config):
    monkeypatch.setattr(http_server, "_REUSEPORT_RESERVATION_LOCK_TIMEOUT_SEC", 0.05)
    lock_name = f"\0sglang-reuseport-{os.geteuid()}-{config.port}"
    with socket.socket(socket.AF_UNIX) as holder:
        holder.bind(lock_name)
        with pytest.raises(SystemExit) as exited:
            http_server._reserve_reuseport_socket(config)
    assert exited.value.code == 1
    assert "Timed out waiting for SO_REUSEPORT reservation lock" in caplog.text


@_REQUIRES_LINUX
@pytest.mark.parametrize(
    ("hosts", "ephemeral", "expected_winners"),
    [
        (("127.0.0.1",) * 2, False, 1),
        (("127.0.0.1",) * 2, True, 2),
        (("127.0.0.1", "127.0.0.2"), False, 2),
    ],
)
def test_concurrent_supervisor_reservation(
    monkeypatch, config, hosts, ephemeral, expected_winners
):
    barrier = threading.Barrier(2)

    def create_supervisor(index):
        worker_config = copy.copy(config)
        worker_config.host = hosts[index]
        worker_config.port = 0 if ephemeral else config.port
        barrier.wait(timeout=5)
        try:
            return http_server._ReusePortMultiprocess(worker_config)
        except SystemExit:
            return None

    monkeypatch.setattr(http_server.Multiprocess, "__init__", Mock(return_value=None))
    with ThreadPoolExecutor(max_workers=2) as pool:
        supervisors = list(pool.map(create_supervisor, range(2)))

    winners = [supervisor for supervisor in supervisors if supervisor is not None]
    for supervisor in winners:
        supervisor._reserved_socket.close()
    assert len(winners) == expected_winners


@_REQUIRES_LINUX
@_REQUIRES_UVICORN_051
def test_real_uvicorn_worker_accepts_on_private_listener(config):
    config.workers = 1
    supervisor = http_server._ReusePortMultiprocess(config)
    supervisor.init_processes()
    try:
        assert supervisor._reserved_socket is None and not supervisor._handed_out
        # The listener accepts at once; the reply waits for the spawned worker,
        # which re-imports this module and its server imports before serving.
        with socket.create_connection(
            (config.host, config.port), timeout=120
        ) as connection:
            connection.sendall(b"GET /openapi.json HTTP/1.0\r\n\r\n")
            assert b"404 Not Found" in connection.recv(1024)
    finally:
        supervisor.terminate_all()
        supervisor.join_all()


def _make_sigquit_supervisor(config):
    if "target" in inspect.signature(http_server.Multiprocess.__init__).parameters:
        return http_server._SigquitForwardingMultiprocess(
            config, target=uvicorn.Server(config=config).run, sockets=[]
        )
    return http_server._SigquitForwardingMultiprocess(config, sockets=[])


def test_supervisor_forwards_sigquit_to_handler_installed_before_it(config):
    """uvicorn's supervisor must not swallow a failed child's SIGQUIT, or the
    server keeps serving after its schedulers die."""
    received = []
    signal.signal(signal.SIGQUIT, lambda signum, frame: received.append(signum))
    supervisor = _make_sigquit_supervisor(config)

    signal.raise_signal(signal.SIGQUIT)
    assert received == []  # uvicorn's own handler only queues it
    supervisor.handle_signals()

    assert received == [signal.SIGQUIT]
    assert issubclass(
        http_server._ReusePortMultiprocess, http_server._SigquitForwardingMultiprocess
    )


def test_supervisor_sigquit_respects_sig_ign(monkeypatch, config):
    killed = []
    monkeypatch.setattr(http_server, "kill_process_tree", killed.append)
    signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    supervisor = _make_sigquit_supervisor(config)

    signal.raise_signal(signal.SIGQUIT)
    supervisor.handle_signals()

    assert killed == []


def test_supervisor_sigquit_falls_back_to_kill_process_tree(monkeypatch, config):
    killed = []
    monkeypatch.setattr(http_server, "kill_process_tree", killed.append)
    signal.signal(signal.SIGQUIT, signal.SIG_DFL)
    supervisor = _make_sigquit_supervisor(config)

    signal.raise_signal(signal.SIGQUIT)
    supervisor.handle_signals()

    assert killed == [http_server.os.getpid()]


@pytest.mark.parametrize("legacy_signature", [False, True])
def test_run_uvicorn_workers_dispatches_and_closes_socket(
    monkeypatch, legacy_signature
):
    bound_sock = Mock()
    fake_config = Mock()
    fake_config.bind_socket.return_value = bound_sock
    fake_server = Mock()
    captured = {}

    if legacy_signature:

        def fake_mp_init(self, config, target, sockets):
            return None

    else:

        def fake_mp_init(self, config, sockets):
            return None

    class DummySupervisor:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

        def run(self):
            captured["ran"] = True
            raise RuntimeError("stop")

    monkeypatch.setattr(http_server.uvicorn, "Config", Mock(return_value=fake_config))
    monkeypatch.setattr(http_server.uvicorn, "Server", Mock(return_value=fake_server))
    monkeypatch.setattr(http_server.Multiprocess, "__init__", fake_mp_init)
    monkeypatch.setattr(http_server, "_SigquitForwardingMultiprocess", DummySupervisor)

    with pytest.raises(RuntimeError, match="stop"):
        http_server._run_uvicorn_workers(
            "sglang.srt.entrypoints.http_server:app", host="127.0.0.1", port=30000
        )

    assert captured["ran"] is True
    assert captured["args"] == (fake_config,)
    assert captured["kwargs"]["sockets"] == [bound_sock]
    if legacy_signature:
        assert captured["kwargs"]["target"] is fake_server.run
    else:
        assert "target" not in captured["kwargs"]
    bound_sock.close.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
