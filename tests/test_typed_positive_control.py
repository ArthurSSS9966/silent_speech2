"""Offline tests for the controlled request deltas and the display-only grader."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from typed_positive_control import assess, request_body


class TypedProbeTest(unittest.TestCase):
    def test_one_layer_at_a_time(self) -> None:
        def make(stage):
            return request_body(stage,"noon","local",{"num_gpu":0},"S")
        bare,sysmsg,schema,history,split=map(make,["bare","system","system+schema","system+schema+history","fact-in-history"])
        self.assertEqual(bare["messages"],sysmsg["messages"][1:])
        self.assertEqual(sysmsg,{k:v for k,v in schema.items() if k!="format"})
        self.assertEqual(schema["messages"],[history["messages"][0],history["messages"][-1]])
        self.assertEqual(split["messages"][-1]["content"],"When will I return the book?")
        self.assertEqual(split["messages"][-3]["content"],"I will return the book by noon.")

    def test_parser_does_not_credit_hidden_or_truncated_text(self) -> None:
        def run(content, reason="stop", schema=False):
            return assess({"done":True,"done_reason":reason,"message":{"content":content,"thinking":"midnight"}},
                          "midnight",schema)
        self.assertTrue(run('{"reply":"By midnight."}',schema=True)["pass_final"])
        self.assertTrue(run("By midnight.")["pass_final"])
        self.assertFalse(run("By midnight.",schema=True)["pass_final"])
        self.assertFalse(run("By midnight.","length")["pass_final"])
        self.assertFalse(run("Midnight or noon?")["pass_final"])
        self.assertFalse(run("Not midnight.")["pass_final"])
        self.assertFalse(run("")["pass_final"])


if __name__=="__main__":
    unittest.main()
