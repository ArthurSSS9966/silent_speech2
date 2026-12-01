"""Causality and confirmation checks independent of model quality."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from book_prefix_pair import ledger, prefix


class PrefixTest(unittest.TestCase):
    def test_cutoff_and_lane_isolation(self) -> None:
        left={296:"ALPHA",297:"BETA",298:"NEVER SUPPLY FUTURE"}
        right={296:"MY OWN PAST",297:"MY OWN PRESENT"}
        self.assertEqual(prefix(left,297,"QUESTION"),([296,297],"Conversation so far:\n1. ALPHA\n2. BETA\n\nTask: QUESTION"))
        self.assertNotIn("ALPHA",prefix(right,297,"QUESTION")[1])

    def test_abstention_is_not_replaced_with_reference(self) -> None:
        lane={1:"one",2:None,3:"three"}
        self.assertEqual(prefix(lane,2,"question"),([],""))
        self.assertEqual(prefix(lane,3,"question")[0],[1,3])

    def test_real_controller_keeps_only_confirmed_finals(self) -> None:
        event=dict(schema=1,session="unit",phrase_id=1,revision=1,type="final",text="WHAT FOR",
                   speakable=True,abstained=False)
        self.assertEqual(ledger([event,dict(event,phrase_id=2,text="",abstained=True,speakable=False)]),
                         ["WHAT FOR",None])


if __name__=="__main__":
    unittest.main()
