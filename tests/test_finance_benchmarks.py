import unittest
from finance_benchmarks import MODES, generate, solve_cash, solve_quotes, validate
from hf_export import ROOT, map_row, read_rows


class FinanceBenchmarksTests(unittest.TestCase):
    def test_cash_nets_same_day_and_sorts_days(self):
        x=dict(opening=50,days=5,events=[[3,70],[1,-100],[1,60],[2,-30]])
        self.assertEqual(solve_cash(x),dict(closing=50,minimum=-20,first_shortfall=2))

    def test_final_fee_tie_and_inclusive_cap(self):
        offer=dict(id="A",months=3,deposit=30,setup=10,installment=50,service=5,closing_fee=5)
        x=dict(offers=[{**offer,"id":"B"},offer],upfront_cap=40,monthly_cap=60)
        self.assertEqual(solve_quotes(x),dict(offer="A",upfront=40,peak_monthly=60,total=210))
        x["monthly_cap"]=59
        self.assertIsNone(solve_quotes(x)["offer"])

    def test_snapshot_replay(self):
        for name in MODES:
            ds={s:list(read_rows(ROOT/"data"/name/f"{s}.jsonl.gz"))
                for s in ("train","validation","test")}
            self.assertEqual(ds,generate(name))
            m=validate(name,ds)
            self.assertEqual([m[s]["rows"] for s in ds],[4800,800,800])
            self.assertEqual(m["test"]["held_out"],400)
            self.assertEqual(map_row(name,ds["test"][0])["license"],"CC0-1.0")
            ds["test"][0]["target"]={}
            with self.assertRaises(ValueError):
                validate(name,ds)
