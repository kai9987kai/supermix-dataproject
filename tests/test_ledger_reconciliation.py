import unittest
from importlib.util import find_spec


class LedgerReconciliationTests(unittest.TestCase):
    def test_mode_exists(self):
        self.assertIsNotNone(find_spec("ledger_reconciliation"))

    @unittest.skipUnless(find_spec("ledger_reconciliation"), "not implemented")
    def test_as_of_cutoff_respects_latest_status_and_posting_date(self):
        from ledger_reconciliation import solve
        x = {
            "entries": [
                {"id":"e1","account":"amber","points":14,"at":1},
                {"id":"e2","account":"amber","points":7,"at":2},
                {"id":"e3","account":"amber","points":999,"at":10},
                {"id":"e4","account":"teal","points":91,"at":1},
            ],
            "revisions": [
                {"entry":"e1","status":"void","at":12},
                {"entry":"e1","status":"restore","at":5},
                {"entry":"e2","status":"void","at":4},
                {"entry":"e1","status":"void","at":3},
            ],
            "query":{"account":"amber","cutoff":5,"minimum":14},
        }
        self.assertEqual(solve(x), {"balance":14,"meets_minimum":True})

    @unittest.skipUnless(find_spec("ledger_reconciliation"), "not implemented")
    def test_splits_and_controls(self):
        import ledger_reconciliation as l
        data = l.generate()
        self.assertEqual(l.validate(data), {"train":6000,"validation":1000,"test":1000})
        for rows in data.values():
            for field in ("ledger", "query", "ledger_and_threshold"):
                self.assertEqual(l.ceiling(rows, field), 0.5)
        data["test"][0]["target"]["balance"] += 1
        with self.assertRaises(ValueError):
            l.validate(data)
