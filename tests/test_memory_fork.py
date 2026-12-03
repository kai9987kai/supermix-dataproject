import unittest
from memory_fork import generate, validate, solve, baseline

class MemoryForkTests(unittest.TestCase):
    def test_cue_swap_and_decoys(self):
        self.assertEqual(solve(["cue_left","decoy_left","swap","wait","fork"]),"right")
        self.assertEqual(solve(["cue_right","swap","decoy_right","swap","fork"]),"right")
        with self.assertRaises(ValueError):
            solve(["swap","cue_left","fork"])

    def test_pairs_hold_out_length_and_truncated_inputs(self):
        rows=generate(42,{"train":4,"validation":4,"test":4})
        self.assertEqual(validate(rows)["test"]["long"],4)
        metrics=baseline(rows)
        self.assertEqual(metrics["test"]["long"]["last_16_row_accuracy"],0.5)
        self.assertEqual(metrics["test"]["long"]["last_16_both_correct"],0)
        self.assertEqual(metrics["test"]["long"]["full_history_accuracy"],1)
