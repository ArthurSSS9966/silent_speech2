"""Selection safety for non-optimizing frozen training probes."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_paper_generalization import select_rows


class TrainingProbeSelectionTests(unittest.TestCase):
    def test_balanced_sessions_and_no_dev_or_overlength_input(self):
        rows = [dict(id=f"{family}-{session}-{i}", family=family, session=session,
                     role="train", shape=[1000, 8])
                for family in ("silent_parallel_data", "nonparallel_data")
                for session in ("one", "two") for i in range(3)]
        allowed = {r["id"] for r in rows}
        result = select_rows(rows, allowed, 8, 2, 2)
        self.assertEqual(len(result), 4)
        self.assertEqual(result, select_rows(rows, allowed, 8, 2, 2))
        self.assertEqual({r["session"] for r in result[:2]}, {"one", "two"})
        self.assertEqual({r["family"] for r in result[2:]}, {"nonparallel_data"})
        with self.assertRaises(ValueError):
            select_rows([dict(r, role="dev") for r in rows], allowed, 8, 2, 2)
        with self.assertRaises(ValueError):
            select_rows([dict(r, shape=[100000, 8]) for r in rows], allowed, 8, 2, 2)
        with self.assertRaises(ValueError):
            select_rows(rows, set(), 8, 2, 2)


if __name__ == "__main__":
    unittest.main()
