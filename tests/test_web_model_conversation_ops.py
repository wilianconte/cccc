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
