import unittest
from hf_export import ROOT, map_row, read_rows
from pond_drift import generate, solve, validate


class PondDriftTests(unittest.TestCase):
    def test_history_wrap_and_hidden_frame(self):
        x = dict(grid_size=19,track=[[17,3],None,[0,3]],
                 currents=[[0,0],[0,0],[0,1],[1,0]])
        self.assertEqual(solve(x),{"next":[1,4],"final":[3,4]})
        x["track"][-1] = [18,3]
        with self.assertRaises(ValueError):
            solve(x)

    def test_snapshots_and_holdout(self):
        d = {s:list(read_rows(ROOT/"data"/"pond_drift"/f"{s}.jsonl.gz"))
             for s in ("train","validation","test")}
        self.assertEqual(d,generate())
        m = validate(d)
        self.assertEqual([m[s]["rows"] for s in d],[4800,800,800])
        self.assertEqual(m["test"]["long_horizon_rows"],400)
        self.assertEqual(map_row("pond_drift",d["test"][0])["license"],"CC0-1.0")
        d["test"][0]["target"]["final"][0]+=1
        with self.assertRaises(ValueError):
            validate(d)
