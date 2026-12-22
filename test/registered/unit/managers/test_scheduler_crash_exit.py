"""Unit tests verifying run_scheduler_process exits non-zero on crash."""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import signal
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerCrashExit(unittest.TestCase):
    def _invoke(self, scheduler_patch_kwargs, parent, *, expect_exit_code=None):
        obs = MagicMock(enable_trace=False)
        with (
            patch.object(scheduler_module, "load_plugins"),
            patch.object(scheduler_module, "publish"),
            patch.object(
                scheduler_module, "configure_scheduler_process", return_value=None
            ),
            patch.object(scheduler_module, "get_observability", return_value=obs),
            patch.object(scheduler_module, "Scheduler", **scheduler_patch_kwargs),
            patch.object(scheduler_module.psutil, "Process") as mock_process,
            envs.SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION.override(False),
        ):
            mock_process.return_value.parent.return_value = parent
            call = lambda: scheduler_module.run_scheduler_process(
                server_args=MagicMock(),
                port_args=MagicMock(),
                gpu_id=0,
                tp_rank=0,
                attn_cp_rank=0,
                moe_dp_rank=0,
                moe_ep_rank=0,
                pp_rank=0,
                dp_rank=None,
                pipe_writer=MagicMock(),
            )
            if expect_exit_code is None:
                call()
            else:
                with self.assertRaises(SystemExit) as exited:
                    call()
                self.assertEqual(exited.exception.code, expect_exit_code)

    def test_scheduler_exception_sends_sigquit_and_exits_nonzero(self):
        events = []
        fake_scheduler = MagicMock()
        fake_scheduler.gracefully_exit = False
        fake_scheduler.get_init_info.return_value = {}
        fake_scheduler.run_event_loop.side_effect = RuntimeError("boom")
        fake_scheduler.metrics_reporter._shutdown_fpm.side_effect = (
            lambda: events.append("shutdown_fpm")
        )

        parent = MagicMock()
        parent.send_signal.side_effect = lambda sig: events.append(sig)

        # SubprocessWatchdog treats exit code 0 as clean shutdown.
        self._invoke({"return_value": fake_scheduler}, parent, expect_exit_code=1)

        self.assertEqual(events, [signal.SIGQUIT, "shutdown_fpm"])
        fake_scheduler.release_host_resources.assert_not_called()

    def test_scheduler_init_exception_sends_sigquit_and_exits_nonzero(self):
        parent = MagicMock()
        self._invoke(
            {"side_effect": RuntimeError("init boom")}, parent, expect_exit_code=1
        )
        parent.send_signal.assert_called_once_with(signal.SIGQUIT)

    def test_scheduler_graceful_exit_returns_cleanly(self):
        fake_scheduler = MagicMock()
        fake_scheduler.gracefully_exit = True
        fake_scheduler.get_init_info.return_value = {}

        parent = MagicMock()
        self._invoke({"return_value": fake_scheduler}, parent)

        parent.send_signal.assert_not_called()
        fake_scheduler.metrics_reporter._shutdown_fpm.assert_called_once()
        fake_scheduler.release_host_resources.assert_called_once()


if __name__ == "__main__":
    unittest.main()
