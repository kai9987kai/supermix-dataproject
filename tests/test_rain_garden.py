import unittest
from hf_export import ROOT, map_row, read_rows
from rain_garden import generate, solve, validate


class RainGardenTests(unittest.TestCase):
    def test_treatment_after_weather_clipping(self):
        x = dict(query=dict(plot=[0,0],initial=9,goal=7,treatment_tick=0),
                 map=[[2]],weather=[2,-1])
        self.assertEqual(solve(x),dict(control=9,treated=7,error_change=-2,verdict="improved"))
        x["weather"]=[2,-1,4]
        self.assertEqual(solve(x),dict(control=10,treated=10,error_change=0,verdict="unchanged"))

    def test_snapshots_and_holdout(self):
        d={s:list(read_rows(ROOT/"data"/"rain_garden"/f"{s}.jsonl.gz"))
           for s in ("train","validation","test")}
        self.assertEqual(d,generate())
        m=validate(d)
        self.assertEqual([m[s]["rows"] for s in d],[4800,800,800])
        self.assertEqual(m["test"]["first_nine_exact_accuracy"],.5)
        self.assertEqual(map_row("rain_garden",d["test"][0])["license"],"CC0-1.0")
        d["test"][0]["target"]["treated"]+=1
        with self.assertRaises(ValueError):
            validate(d)
