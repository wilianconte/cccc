import unittest


def _message(event_id: str, text: str) -> dict:
    return {
        "id": event_id,
        "ts": "2026-01-01T00:00:00Z",
        "kind": "chat.message",
        "by": "user",
        "scope_key": "",
        "data": {"text": text, "to": ["peer1"]},
    }


class TestWebModelDeliveryBatchLimits(unittest.TestCase):
    def test_pull_runtime_defers_whole_events_instead_of_truncating_text(self) -> None:
        from cccc.daemon.actors.web_model_runtime_ops import _bounded_message_batch

        first = _message("event-1", "a" * 13_000)
        second = _message("event-2", "b" * 13_000)
        selected, rendered, deferred = _bounded_message_batch(
            [first, second], actor_id="peer1"
        )

        self.assertEqual([item["id"] for item in selected], ["event-1"])
        self.assertEqual(deferred, 1)
        self.assertIn("a" * 1_000, rendered)
        self.assertNotIn("b" * 1_000, rendered)
        self.assertNotIn("truncated", rendered)

    def test_browser_delivery_defers_whole_events_instead_of_acknowledging_omissions(self) -> None:
        from cccc.daemon.actors.web_model_browser_delivery import (
            _bounded_browser_messages,
        )

        first = _message("event-1", "a" * 13_000)
        second = _message("event-2", "b" * 13_000)
        selected, rendered, deferred = _bounded_browser_messages(
            [first, second], actor_id="peer1"
        )

        self.assertEqual([item["id"] for item in selected], ["event-1"])
        self.assertEqual(deferred, 1)
        self.assertNotIn("b" * 1_000, rendered)
        self.assertNotIn("truncated", rendered)

    def test_single_oversized_event_is_preserved_intact(self) -> None:
        from cccc.daemon.actors.web_model_browser_delivery import (
            _bounded_browser_messages,
        )

        text = "z" * 30_000
        selected, rendered, deferred = _bounded_browser_messages(
            [_message("event-large", text)], actor_id="peer1"
        )

        self.assertEqual([item["id"] for item in selected], ["event-large"])
        self.assertEqual(deferred, 0)
        self.assertIn(text, rendered)

    def test_opaque_browser_prompt_exposes_only_preamble_and_payload(self) -> None:
        from cccc.daemon.actors.web_model_browser_delivery import (
            _bounded_browser_messages,
            _prompt_mode,
            build_web_model_browser_turn_prompt,
        )

        prompt_mode = _prompt_mode({"env": {"CCCC_WEB_MODEL_PROMPT_MODE": "opaque"}})
        selected, rendered, deferred = _bounded_browser_messages(
            [_message("event-work", "Nova atribuicao no Kanban Criaelo.")],
            actor_id="peer1",
            prompt_mode=prompt_mode,
        )
        prompt = build_web_model_browser_turn_prompt(
            {
                "actor_id": "peer1",
                "delivery_id": "webdelivery:peer1:opaque",
                "event_ids": [item["id"] for item in selected],
                "coalesced_text": rendered,
                "delivery": {"prompt_mode": prompt_mode, "web_model_mode": "standard"},
            },
            bootstrap_seed_text="Protocolo do worker Criaelo.",
        )

        self.assertEqual(deferred, 0)
        self.assertEqual(
            prompt,
            "Protocolo do worker Criaelo.\n\nNova atribuicao no Kanban Criaelo.",
        )
        self.assertNotIn("CCCC", prompt.upper())
        self.assertNotIn("Browser batch", prompt)
        self.assertNotIn("message_reply", prompt)


if __name__ == "__main__":
    unittest.main()
