"""Regression controls for the isolated postprocessor; no real model or audio device."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mona_runtime.clarify_overlay import overlay


class OverlayTests(unittest.TestCase):
    def test_permitted_options_are_not_conflicts(self) -> None:
        self.assertEqual(overlay("Tell Ben either 20 or 30 people is fine.", [], "Original."), ("Original.","unchanged"))

    def test_person_and_two_items_does_not_invent_a_pair(self) -> None:
        response = overlay("Does it fit?",[{"question":"Alex found some boxes.", "answer":"A bag and a basket."}],"Original.")
        self.assertEqual(response, ("Original.","unchanged"))

    def test_referent_comes_from_the_user(self) -> None:
        response, route = overlay("Is it fragile?",[{"question":"I have a brass key and a glass vase.","answer":"OK."}],"Yes.")
        self.assertEqual(route,"explicit-context-pair")
        self.assertIn("brass key or the glass vase",response)

    def test_purpose_followup_with_prior_context_passes_through(self) -> None:
        self.assertEqual(overlay("Why?", [{"question":"How do I mark my page?","answer":"Use a ribbon."}], "To find your place."),
                         ("To find your place.","unchanged"))

    def test_plain_translation_does_not_trigger_missing_place(self) -> None:
        self.assertEqual(overlay("Translate: wait outside the", [], "Original."),("Original.","unchanged"))


if __name__=="__main__":
    unittest.main()
