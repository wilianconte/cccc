from __future__ import annotations

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cccc.cli import actor_cmds


class TestCliMain(unittest.TestCase):
    def test_runtime_web_model_conversation_commands(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")
        parser = cli_main.build_parser()
        status = parser.parse_args(["runtime", "web-model", "status", "--group", "g_test", "--actor", "worker"])
        self.assertEqual(status.web_model_action, "status")
        self.assertEqual(status.group, "g_test")
        self.assertEqual(status.actor_id, "worker")
        new_chat = parser.parse_args([
            "runtime", "web-model", "new-chat", "--actor", "worker",
            "--project-url", "https://chatgpt.com/g/g-p-test/project",
        ])
        self.assertEqual(new_chat.web_model_action, "new-chat")
        self.assertEqual(new_chat.project_url, "https://chatgpt.com/g/g-p-test/project")
        reload_page = parser.parse_args([
            "runtime", "web-model", "reload", "--group", "g_test", "--actor", "worker",
        ])
        self.assertEqual(reload_page.web_model_action, "reload")
        self.assertEqual(reload_page.group, "g_test")
        self.assertEqual(reload_page.actor_id, "worker")

    def test_runtime_web_model_reload_maps_to_browser_reload_operation(self) -> None:
        args = SimpleNamespace(web_model_action="reload", group="g_test", actor_id="worker")
        with (
            patch.object(actor_cmds, "_resolve_group_id", return_value="g_test"),
            patch.object(actor_cmds, "_print_json"),
            patch.object(actor_cmds, "call_daemon", return_value={"ok": True, "result": {}}) as call_daemon,
        ):
            self.assertEqual(actor_cmds.cmd_runtime_web_model(args), 0)

        call_daemon.assert_called_once_with({
            "op": "web_model_browser_reload",
            "args": {"group_id": "g_test", "actor_id": "worker"},
        })

    def test_parser_accepts_copilot_runtime_for_primary_runtime_commands(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        parser = cli_main.build_parser()
        self.assertEqual(parser.parse_args(["actor", "add", "peer", "--runtime", "copilot"]).runtime, "copilot")
        self.assertEqual(parser.parse_args(["actor", "update", "peer", "--runtime", "copilot"]).runtime, "copilot")
        self.assertEqual(parser.parse_args(["setup", "--runtime", "copilot"]).runtime, "copilot")

    def test_parser_accepts_web_model_runtime_for_actor_commands(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        parser = cli_main.build_parser()
        self.assertEqual(parser.parse_args(["actor", "add", "peer", "--runtime", "web_model"]).runtime, "web_model")
        self.assertEqual(parser.parse_args(["actor", "update", "peer", "--runtime", "web_model"]).runtime, "web_model")

    def test_parser_still_accepts_devin_kiro_kilo_antigravity_and_cursor_runtime_choices(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        parser = cli_main.build_parser()
        for runtime in ("devin", "kiro", "kilo", "antigravity", "cursor"):
            self.assertEqual(parser.parse_args(["actor", "add", "peer", "--runtime", runtime]).runtime, runtime)
            self.assertEqual(parser.parse_args(["actor", "update", "peer", "--runtime", runtime]).runtime, runtime)
            self.assertEqual(parser.parse_args(["setup", "--runtime", runtime]).runtime, runtime)

    def test_main_uses_default_entry_when_no_subcommand(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        with patch.object(cli_main, "_default_entry", return_value=7) as mock_default:
            rc = cli_main.main([])

        self.assertEqual(rc, 7)
        mock_default.assert_called_once_with(web_host_override="", web_port_override=None)

    def test_main_applies_top_level_port_override_to_default_entry_only_for_invocation(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        old_port = os.environ.get("CCCC_WEB_PORT")

        def _assert_port_and_return(*, web_host_override: str, web_port_override: int | None) -> int:
            self.assertEqual(os.environ.get("CCCC_WEB_PORT"), "9000")
            self.assertEqual(web_host_override, "")
            self.assertEqual(web_port_override, 9000)
            return 0

        try:
            with patch.object(cli_main, "_default_entry", side_effect=_assert_port_and_return) as mock_default:
                rc = cli_main.main(["--port", "9000"])
        finally:
            if old_port is None:
                os.environ.pop("CCCC_WEB_PORT", None)
            else:
                os.environ["CCCC_WEB_PORT"] = old_port

        self.assertEqual(rc, 0)
        mock_default.assert_called_once_with(web_host_override="", web_port_override=9000)
        self.assertEqual(os.environ.get("CCCC_WEB_PORT"), old_port)

    def test_main_accepts_top_level_port_override_before_subcommand(self) -> None:
        cli_main = importlib.import_module("cccc.cli.main")

        old_port = os.environ.get("CCCC_WEB_PORT")

        def _assert_port_and_return(_args) -> int:
            self.assertEqual(os.environ.get("CCCC_WEB_PORT"), "9000")
            return 0

        try:
            with patch.object(cli_main, "cmd_daemon", side_effect=_assert_port_and_return):
                rc = cli_main.main(["--port", "9000", "daemon", "status"])
        finally:
            if old_port is None:
                os.environ.pop("CCCC_WEB_PORT", None)
            else:
                os.environ["CCCC_WEB_PORT"] = old_port

        self.assertEqual(rc, 0)
        self.assertEqual(os.environ.get("CCCC_WEB_PORT"), old_port)


if __name__ == "__main__":
    unittest.main()
