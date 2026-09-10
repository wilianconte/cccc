from __future__ import annotations

import unittest
from unittest.mock import patch

from cccc.daemon.actors import web_model_browser_ops, web_model_browser_session


class WebModelConversationOpsTests(unittest.TestCase):
    def test_prepare_new_conversation_clears_old_binding_and_arms_delivery(self) -> None:
        captured: dict[str, object] = {
            "last_delivery_at": "2026-08-20T02:00:21Z",
            "last_delivery_started_at": "2026-08-20T01:59:52Z",
            "last_delivery_id": "delivery-old",
            "last_delivery_status": "pending",
            "last_submission_evidence": "message_echo",
            "last_submission_evidence_raw": {"submission_evidence": "message_echo"},
            "last_send_selector": "#composer-submit-button",
            "last_turn_id": "turn-old",
            "last_event_ids": ["event-old"],
            "auto_reload_active": True,
        }

        def record(_group_id: str, _actor_id: str, update: dict[str, object]) -> None:
            captured.update(update)

        with (
            patch.object(web_model_browser_session, "record_chatgpt_browser_state", side_effect=record),
            patch.object(web_model_browser_session, "read_chatgpt_browser_state", side_effect=lambda *_: captured),
        ):
            state = web_model_browser_session.prepare_web_model_chatgpt_new_conversation(
                group_id="g_test",
                actor_id="worker",
                project_url="https://chatgpt.com/g/g-p-test/project",
            )

        self.assertEqual(captured["conversation_url"], "")
        self.assertEqual(captured["pending_new_chat_bind"], True)
        self.assertEqual(captured["pending_new_chat_url"], "https://chatgpt.com/g/g-p-test/project")
        self.assertEqual(captured["project_url"], "https://chatgpt.com/g/g-p-test/project")
        self.assertTrue(captured["pending_new_chat_bind_started_at"])
        self.assertEqual(captured["last_delivery_status"], "")
        self.assertEqual(captured["last_delivery_id"], "")
        self.assertEqual(captured["last_event_ids"], [])
        self.assertEqual(captured["auto_reload_active"], False)
        self.assertEqual(captured["auto_reload_completed_reason"], "new_chat_rearmed")
        self.assertEqual(state["has_bound_conversation"], False)
        self.assertEqual(state["pending_new_chat_bind"], True)

    def test_prepare_accepts_slugged_url_for_same_stable_project(self) -> None:
        captured: dict[str, object] = {
            "project_url": "https://chatgpt.com/g/g-p-6a8f0083ff308191b6d737d574285d5c/project",
        }

        def record(_group_id: str, _actor_id: str, update: dict[str, object]) -> None:
            captured.update(update)

        with (
            patch.object(web_model_browser_session, "record_chatgpt_browser_state", side_effect=record),
            patch.object(web_model_browser_session, "read_chatgpt_browser_state", side_effect=lambda *_: captured),
        ):
            web_model_browser_session.prepare_web_model_chatgpt_new_conversation(
                group_id="g_test",
                actor_id="worker",
                project_url=(
                    "https://chatgpt.com/g/"
                    "g-p-6a8f0083ff308191b6d737d574285d5c-new-mcp-dev/project"
                ),
            )

        self.assertEqual(
            captured["project_url"],
            "https://chatgpt.com/g/"
            "g-p-6a8f0083ff308191b6d737d574285d5c-new-mcp-dev/project",
        )


    def test_prepare_rotation_preserves_old_binding_until_new_chat_is_bound(self) -> None:
        old_url = "https://chatgpt.com/g/g-p-test/c/old-chat"
        project_url = "https://chatgpt.com/g/g-p-test/project"
        captured: dict[str, object] = {
            "conversation_url": old_url,
            "project_url": project_url,
        }

        def record(_group_id: str, _actor_id: str, update: dict[str, object]) -> None:
            captured.update(update)

        with (
            patch.object(web_model_browser_session, "record_chatgpt_browser_state", side_effect=record),
            patch.object(web_model_browser_session, "read_chatgpt_browser_state", side_effect=lambda *_: captured),
        ):
            state = web_model_browser_session.prepare_web_model_chatgpt_rotation(
                group_id="g_test",
                actor_id="worker",
                project_url=project_url,
            )

        self.assertEqual(captured["conversation_url"], old_url)
        self.assertEqual(captured["rotation_previous_conversation_url"], old_url)
        self.assertEqual(captured["rotation_pending"], True)
        self.assertEqual(captured["pending_new_chat_bind"], True)
        self.assertEqual(captured["pending_new_chat_url"], project_url)
        self.assertTrue(captured["rotation_started_at"])
        self.assertEqual(state["has_bound_conversation"], True)
        self.assertEqual(state["pending_new_chat_bind"], True)
        self.assertEqual(state["rotation_pending"], True)

    def test_rotation_requires_existing_bound_conversation(self) -> None:
        with patch.object(web_model_browser_session, "read_chatgpt_browser_state", return_value={
            "project_url": "https://chatgpt.com/g/g-p-test/project"
        }):
            with self.assertRaisesRegex(RuntimeError, "chatgpt_rotation_requires_bound_conversation"):
                web_model_browser_session.prepare_web_model_chatgpt_rotation(
                    group_id="g_test",
                    actor_id="worker",
                    project_url="https://chatgpt.com/g/g-p-test/project",
                )

    def test_rotation_is_staged_by_daemon_operation(self) -> None:
        expected = {
            "has_bound_conversation": True,
            "pending_new_chat_bind": True,
            "rotation_pending": True,
            "last_error": "",
        }
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "prepare_web_model_chatgpt_rotation",
                return_value=expected,
            ) as prepare,
        ):
            response = web_model_browser_ops.try_handle_web_model_browser_op(
                "web_model_conversation_rotate",
                {
                    "group_id": "g_test",
                    "actor_id": "worker",
                    "project_url": "https://chatgpt.com/g/g-p-test/project",
                },
            )
        self.assertIsNotNone(response)
        self.assertTrue(response.ok)
        self.assertEqual(response.result["conversation"], expected)
        prepare.assert_called_once_with(
            group_id="g_test",
            actor_id="worker",
            project_url="https://chatgpt.com/g/g-p-test/project",
        )

    def test_conversation_info_returns_durable_binding_state(self) -> None:
        expected = {
            "has_bound_conversation": True,
            "pending_new_chat_bind": False,
            "last_error": "",
        }
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "get_web_model_chatgpt_conversation_state",
                return_value=expected,
            ),
        ):
            response = web_model_browser_ops.handle_web_model_conversation_info(
                {"group_id": "g_test", "actor_id": "worker"}
            )
        self.assertTrue(response.ok)
        self.assertEqual(response.result["conversation"], expected)

    def test_conversation_info_forwards_live_inspection(self) -> None:
        expected = {
            "has_bound_conversation": True,
            "pending_new_chat_bind": False,
            "browser_ready": False,
            "generating": False,
            "rate_limited": True,
            "rate_limit_reason": "ChatGPT conversation history rate limit is active",
            "last_error": "",
        }
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "get_web_model_chatgpt_conversation_state",
                return_value=expected,
            ) as inspect_state,
        ):
            response = web_model_browser_ops.handle_web_model_conversation_info(
                {"group_id": "g_test", "actor_id": "worker", "inspect": True}
            )

        self.assertTrue(response.ok)
        self.assertEqual(response.result["conversation"], expected)
        inspect_state.assert_called_once_with(
            group_id="g_test",
            actor_id="worker",
            inspect_page=True,
        )

    def test_new_conversation_is_armed_by_daemon_operation(self) -> None:
        expected = {
            "has_bound_conversation": False,
            "pending_new_chat_bind": True,
            "last_error": "",
        }
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "prepare_web_model_chatgpt_new_conversation",
                return_value=expected,
            ) as prepare,
        ):
            response = web_model_browser_ops.try_handle_web_model_browser_op(
                "web_model_conversation_new",
                {
                    "group_id": "g_test",
                    "actor_id": "worker",
                    "project_url": "https://chatgpt.com/g/g-p-test/project",
                },
            )
        self.assertIsNotNone(response)
        self.assertTrue(response.ok)
        self.assertEqual(response.result["conversation"], expected)
        prepare.assert_called_once_with(
            group_id="g_test",
            actor_id="worker",
            project_url="https://chatgpt.com/g/g-p-test/project",
        )

    def test_browser_reload_uses_existing_locked_session_operation(self) -> None:
        expected = {"ok": True, "action": "reload", "before_url": "https://chatgpt.com/c/old"}
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "reload_web_model_chatgpt_browser_session",
                return_value=expected,
            ) as reload_session,
        ):
            response = web_model_browser_ops.try_handle_web_model_browser_op(
                "web_model_browser_reload",
                {"group_id": "g_test", "actor_id": "worker"},
            )

        self.assertIsNotNone(response)
        self.assertTrue(response.ok)
        self.assertEqual(response.result["reload"], expected)
        reload_session.assert_called_once_with(group_id="g_test", actor_id="worker")

    def test_browser_reload_preserves_busy_delivery_error(self) -> None:
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=("g_test", "worker")),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "reload_web_model_chatgpt_browser_session",
                return_value={"ok": False, "error": "browser_delivery_in_progress"},
            ),
        ):
            response = web_model_browser_ops.try_handle_web_model_browser_op(
                "web_model_browser_reload",
                {"group_id": "g_test", "actor_id": "worker"},
            )

        self.assertIsNotNone(response)
        self.assertFalse(response.ok)
        self.assertEqual(response.error.code, "browser_delivery_in_progress")

    def test_browser_reload_does_not_run_for_invalid_actor(self) -> None:
        invalid = web_model_browser_ops._error("invalid_actor_runtime", "invalid runtime")
        with (
            patch.object(web_model_browser_ops, "_validate_web_model_actor", return_value=invalid),
            patch.object(
                web_model_browser_ops.web_model_browser_session,
                "reload_web_model_chatgpt_browser_session",
            ) as reload_session,
        ):
            response = web_model_browser_ops.try_handle_web_model_browser_op(
                "web_model_browser_reload",
                {"group_id": "g_test", "actor_id": "worker"},
            )

        self.assertIsNotNone(response)
        self.assertFalse(response.ok)
        self.assertEqual(response.error.code, "invalid_actor_runtime")
        reload_session.assert_not_called()

    def test_new_conversation_refuses_root_fallback_without_project(self) -> None:
        with (
            patch.object(web_model_browser_session, "read_chatgpt_browser_state", return_value={}),
        ):
            with self.assertRaisesRegex(RuntimeError, "chatgpt_project_required"):
                web_model_browser_session.prepare_web_model_chatgpt_new_conversation(
                    group_id="g_test",
                    actor_id="worker",
                )


if __name__ == "__main__":
    unittest.main()
