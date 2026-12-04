import unittest
from importlib.util import find_spec


class UnitChainTests(unittest.TestCase):
    def test_mode_exists(self):
        self.assertIsNotNone(find_spec("unit_chains"))

    @unittest.skipUnless(find_spec("unit_chains"), "not implemented")
    def test_reverse_ratio_and_distractor(self):
        from unit_chains import solve
        rules = [["B", "C", 7, 2], ["A", "X", 11, 2], ["A", "B", 3, 4]]
        q = {"from":"C", "to":"A", "amount":3}
        self.assertEqual(solve({"rules":rules, "query":q}),
                         {"numerator":8, "denominator":7, "path":["C","B","A"]})

    @unittest.skipUnless(find_spec("unit_chains"), "not implemented")
    def test_splits_and_shortcuts(self):
        import unit_chains as u
        data = u.generate()
        self.assertEqual(u.validate(data), {"train":6000,"validation":1000,"test":1000})
        self.assertEqual(u.controls(data["test"])["two_hop_coverage"], .5)
        self.assertEqual(u.controls(data["test"])["frozen_rate_pair_accuracy"], 0)
        data["test"][0]["target"]["numerator"] += 1
        with self.assertRaises(ValueError):
            u.validate(data)
