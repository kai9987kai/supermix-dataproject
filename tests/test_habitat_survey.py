import unittest
from hf_export import ROOT, map_row, read_rows
from habitat_survey import generate, solve, validate


class HabitatSurveyTests(unittest.TestCase):
    def test_negative_glance_never_proves_absence(self):
        x = {"raster":[[2,2]],"frame":[0,0,1,0],
             "visits":[[0,0,"glance",0],[1,0,"census",0]]}
        self.assertEqual(solve(x),{"lower":0,"upper":1,"verdict":"undetermined"})
        x["visits"].append([0,0,"glance",1])
        self.assertEqual(solve(x),{"lower":1,"upper":1,"verdict":"occupied"})
        x["visits"].append([0,0,"census",0])
        with self.assertRaises(ValueError):
            solve(x)

    def test_data_and_late_evidence(self):
        data = {s:list(read_rows(ROOT/"data"/"habitat_survey"/f"{s}.jsonl.gz"))
                for s in ("train","validation","test")}
        self.assertEqual(data, generate())
        m = validate(data)
        self.assertEqual([m[s]["rows"] for s in data], [4800,800,800])
        self.assertEqual(m["test"]["first_eight_exact_accuracy"], .75)
        self.assertEqual(map_row("habitat_survey",data["test"][0])["license"], "CC0-1.0")
        data["test"][0]["target"]["upper"] += 1
        with self.assertRaises(ValueError):
            validate(data)
