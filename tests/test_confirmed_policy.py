"""Input-grounding and noninterference checks for the opt-in policy."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.confirmed_policy import choose


class ConfirmedPolicyTests(unittest.TestCase):
    def test_conflicting_quantity_is_grounded_in_input(self) -> None:
        reply, route = choose("Order 3 or 8 copies.", [], "I've ordered eight.")
        self.assertEqual(route, "grounded-rule")
        self.assertIn("3 or 8", reply)
        self.assertTrue(reply.endswith("?"))

    def test_harmless_choice_and_literal_translation_pass_through(self) -> None:
        for q in ["Which is larger, 4 or 9?", "Translate 'take it' to German."]:
            self.assertEqual(choose(q, [], "Sample answer."), ("Sample answer.", "model"))

    def test_negative_positive_conflict_is_not_automatically_resolved(self) -> None:
        reply, route = choose("I should shouldn't sign today.", [], "Go ahead.")
        self.assertEqual(route, "grounded-rule")
        self.assertIn("shouldn't", reply)

    def test_empty_provider_content_is_not_a_targeted_clarification(self) -> None:
        for generated in ["", "words", "<think>private reasoning</think>"]:
            self.assertEqual(choose("Anything new?", [], generated)[1], "generic-fallback")

    def test_resolved_turn_uses_history_not_unconditional_fallback(self) -> None:
        h = [{"question": "Translate my next phrase.", "answer": "Okay."}]
        self.assertEqual(choose("Take it", h, "Nimm es."), ("Nimm es.", "model"))


if __name__ == "__main__":
    unittest.main()
