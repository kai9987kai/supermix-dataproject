import unittest
from hf_export import ROOT, map_row, read_rows
from soundscape_sync import generate, locate, solve, validate


class SoundscapeSyncTests(unittest.TestCase):
    def test_clock_interpolation(self):
        self.assertEqual(locate([[20,15],[10,5]],13),8)
        self.assertEqual(locate([[10,2],[15,12]],13),8)
        with self.assertRaises(ValueError):
            locate([[10,2],[14,7]],11)

    def test_peak_and_tie(self):
        x = dict(anchors=[[1,0],[3,2]],event_tick=2,raster=[[0,7],[9,2]])
        self.assertEqual(solve(x),dict(band=0,energy=7))
        x["raster"][1][1]=7
        with self.assertRaises(ValueError):
            solve(x)

    def test_snapshots_and_holdout(self):
        splits = {s:list(read_rows(ROOT/"data"/"soundscape_sync"/f"{s}.jsonl.gz"))
                  for s in ("train","validation","test")}
        self.assertEqual(splits,generate())
        m = validate(splits)
        self.assertEqual([m[s]["rows"] for s in splits],[4800,800,800])
        self.assertEqual(m["test"]["shifted_rate_rows"],400)
        self.assertLess(m["test"]["assume_unit_rate_exact_accuracy"],.75)
        self.assertEqual(map_row("soundscape_sync",splits["test"][0])["license"],"CC0-1.0")
        splits["test"][0]["target"]["energy"]+=1
        with self.assertRaises(ValueError):
            validate(splits)
