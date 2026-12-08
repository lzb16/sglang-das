"""CakeBox parameter checks do not require the optional SDK."""

import unittest

from sglang.srt.cakebox_config import validate_cakebox_args, validate_cakebox_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCakeBoxConfig(CustomTestCase):
    def test_valid_configs(self):
        for text in (
            '{"endpoint":"host:1"}',
            '{"endpoint":"[::1]:65535","timeout_ms":30000}',
            '{"server_id":"cakebox-x26","etcd_endpoints":"http://etcd-0:2379"}',
            '{"server_id":"cakebox-x26","etcd_endpoints":"http://etcd-0:2379, https://[::1]:2379/"}',
        ):
            self.assertIsInstance(validate_cakebox_args(True, "cakebox", text), dict)
        self.assertIsNone(validate_cakebox_args(False, "mooncake", None))

    def test_invalid_configs(self):
        for text in (
            "{}",
            "[]",
            "{",
            '{"endpoint":"a:1","endpoint":"b:2"}',
            '{"endpoint":"a:1","unknown":1}',
            '{"endpoint":"a:1","timeout_ms":true}',
            '{"endpoint":"a:1","timeout_ms":0}',
            '{"endpoint":"a:1","protocol_version":true}',
            '{"endpoint":"a:1","mode":"auto"}',
            '{"endpoint":"a:1","mode":"mooncake"}',
            '{"endpoint":"a:1","mode":"control_only"}',
            '{"endpoint":"http://a:1"}',
            '{"endpoint":"user@a:1"}',
            '{"endpoint":"a:70000"}',
            '{"endpoint":"a:1","control_file":"/tmp/mode.json"}',
            '{"endpoint":"a:1","server_id":"c","etcd_endpoints":"http://e:2379"}',
            '{"endpoint":null,"server_id":"c","etcd_endpoints":"http://e:2379"}',
            '{"endpoint":"a:1","server_id":null}',
            '{"etcd_endpoints":"http://e:2379"}',
            '{"server_id":"c"}',
            '{"server_id":"a/b","etcd_endpoints":"http://e:2379"}',
            '{"server_id":"c","etcd_endpoints":["http://e:2379"]}',
            '{"server_id":"c","etcd_endpoints":"http://e:2379,"}',
            '{"server_id":"c","etcd_endpoints":"http://e:2379;http://f:2379"}',
            '{"server_id":"c","etcd_endpoints":"etcd://e:2379"}',
            '{"server_id":"c","etcd_endpoints":"http://e:70000"}',
            '{"server_id":"c","etcd_endpoints":"http://u@e:2379"}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_cakebox_config(text)

    def test_invalid_combinations(self):
        for enabled, backend, config in (
            (False, "cakebox", '{"endpoint":"a:1"}'),
            (True, "cakebox", None),
            (True, "mooncake", '{"endpoint":"a:1"}'),
        ):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                validate_cakebox_args(enabled, backend, config)


if __name__ == "__main__":
    unittest.main()
