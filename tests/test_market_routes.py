import unittest
from hf_export import ROOT, read_rows, map_row
from market_routes import generate, solve, validate


class MarketRoutesTests(unittest.TestCase):
    def test_route_detour_coupon_and_inclusive_budget(self):
        x=dict(map=[[2,0,3],[1,1,1],[0,4,0]],
               prices=[dict(stall="A",unit=15,fee=2,coupon=4,minimum=2),
                       dict(stall="B",unit=50,fee=0,coupon=0,minimum=3)],
               quantity=2,step_fee=2,budget=44)
        self.assertEqual(solve(x),dict(stall="A",steps=4,goods=28,total=44,within_budget=True))
        self.assertEqual(solve(x,True)["steps"],2)
        x["map"][1][1]=0
        self.assertIsNone(solve(x)["stall"])

    def test_pinned_rows(self):
        ds={s:list(read_rows(ROOT/"data"/"market_routes"/f"{s}.jsonl.gz"))
            for s in ("train","validation","test")}
        self.assertEqual(ds,generate())
        m=validate(ds)
        self.assertEqual([m[s]["rows"] for s in ds],[4800,800,800])
        self.assertEqual(m["test"]["wide_rows"],400)
        self.assertEqual(m["test"]["obstacle_blind_exact_accuracy"],.5)
        self.assertEqual(map_row("market_routes",ds["test"][0])["license"],"CC0-1.0")
        ds["test"][0]["target"]["total"]+=1
        with self.assertRaises(ValueError):
            validate(ds)
