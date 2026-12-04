import unittest
from importlib.util import find_spec


class RestoreTests(unittest.TestCase):
    def test_mode_exists(self):
        self.assertIsNotNone(find_spec("ledger_restore"))

    @unittest.skipUnless(find_spec("ledger_restore"), "not implemented")
    def test_counterfactual_and_holdout(self):
        import ledger_restore as r
        data = r.generate()
        self.assertEqual(r.validate(data), {"train":7200, "validation":1200, "test":1200})
        for split in data:
            self.assertEqual(r.scores(data[split])["ignore_restores_verdict_accuracy"], .5)
            self.assertEqual(r.scores(data[split])["ignore_restores_pair_accuracy"], 0)
        data["test"][0]["target"]["balance"] += 1
        with self.assertRaises(ValueError):
            r.validate(data)
