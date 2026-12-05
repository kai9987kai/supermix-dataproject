import unittest
from random import Random
from hf_export import ROOT, map_row, read_rows
from multimodal_pairs import MODES, audio_cases, generate, mesh_cases, solve_audio, solve_mesh, validate


class MultimodalPairsTests(unittest.TestCase):
    def test_shifted_tone_legend(self):
        for x,y in audio_cases(Random(4),True):
            self.assertEqual(solve_audio(x),y)
            with self.assertRaises(ValueError):
                solve_audio(x,False)

    def test_two_components_not_one(self):
        cases = mesh_cases(Random(7),True)
        for x,y in cases:
            self.assertEqual(solve_mesh(x),y)
            self.assertIsNotNone(solve_mesh(x,False)["first_contact"])
        self.assertEqual(sum(y["first_contact"] is None for _,y in cases),2)

    def test_snapshots_ablation_and_holdouts(self):
        for name in MODES:
            d = {s:list(read_rows(ROOT/"data"/name/f"{s}.jsonl.gz"))
                 for s in ("train","validation","test")}
            self.assertEqual(d,generate(name))
            m = validate(name,d)
            self.assertEqual([m[s]["rows"] for s in d],[4800,800,800])
            self.assertEqual(m["test"]["held_out"],400)
            self.assertEqual(m["test"]["shortcut_exact_accuracy"],.5)
            self.assertEqual(map_row(name,d["test"][0])["license"],"CC0-1.0")
            d["test"][0]["target"] = {}
            with self.assertRaises(ValueError):
                validate(name,d)
