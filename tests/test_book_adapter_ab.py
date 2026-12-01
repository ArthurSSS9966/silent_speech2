import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from book_adapter_ab import visible


class AdapterDisplayTest(unittest.TestCase):
    def test_content_and_schema_are_separate(self) -> None:
        self.assertEqual(visible('{"reply":"By midnight."}', "eos"), ("By midnight.", True))
        self.assertEqual(visible("By midnight.", "eos"), ("By midnight.", False))
        self.assertEqual(visible('```json\n{"reply":"By midnight."}\n```', "word"), ("By midnight.", False))

    def test_malformed_internal_and_unfinished_output_never_reaches_grader(self) -> None:
        for value, end in [('{"reply":null}', "eos"), ('{"text":"bad"}', "eos"),
                           ("<think>private</think> By noon.", "eos"), ("By midnight.", "limit")]:
            self.assertEqual(visible(value,end), ("", False))
